"""`forge` command line: data generation, training, sweeps, evaluation, promotion and the API server."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from forge.core.container import Container, build_container
from forge.core.errors import ConfigError, ForgeError
from forge.core.logging import get_logger

log = get_logger("forge.cli")


def _data(args: argparse.Namespace, _: Container) -> None:
    root = Path(args.root)
    if args.task == "ledger":
        from forge.data.ledger import dataset

        spec = dataset.DatasetSpec(
            version=args.version,
            seed=args.seed,
            n_train=args.n_train or 2000,
            n_val=args.n_val or 200,
            n_test=args.n_test or 300,
        )
        path = dataset.write(dataset.build(spec), root)
    else:
        from forge.data import store

        sizes = {k: v for k, v in {"n_train": args.n_train, "n_val": args.n_val, "n_test": args.n_test}.items() if v}
        if args.task == "promql":
            from forge.data.promql import catalog
            from forge.data.promql.dataset import build as build_promql

            info, splits = build_promql(seed=args.seed, **sizes)
            n = catalog.write_openmetrics(root / "promql" / "seed" / "seed.om")
            log.info("promql_seed_written", samples=n, next="scripts/promql_seed.sh")
        elif args.task == "jenkins-pipeline":
            from forge.data.jenkins.dataset import build as build_jenkins

            info, splits = build_jenkins(seed=args.seed, **sizes)
        elif args.task == "rca":
            from forge.data.rca.dataset import build as build_rca

            info, splits = build_rca(seed=args.seed, **sizes)
        elif args.task == "k8s-fix":
            from forge.data.k8s_fix.dataset import build as build_k8s

            info, splits = build_k8s(seed=args.seed, **sizes)
        else:
            raise ConfigError(f"no generator for {args.task}")
        path = store.write(root, args.task, args.version, info, splits)
    log.info("dataset_written", path=str(path))


def _train(args: argparse.Namespace, c: Container) -> None:
    from forge.tasks.registry import build_task
    from forge.train.config import load_config
    from forge.train.device import TorchCapabilities
    from forge.train.sft import SftTrainer
    from forge.train.tracking import MlflowTracker

    cfg = load_config(Path(args.config))
    tracker = MlflowTracker(c.settings.mlflow_tracking_uri, c.settings.mlflow_experiment)
    task = build_task(cfg.data.adapter, c.settings)
    result = SftTrainer(cfg, c.settings, tracker, TorchCapabilities(), task).run()
    print(
        json.dumps(
            {
                "run_id": result.run_id,
                "adapter_dir": str(result.adapter_dir),
                "device": result.device,
                "quant": result.quant.effective,
                "model_version": result.model_version,
                **result.metrics,
            }
        )
    )


def _sweep(args: argparse.Namespace, c: Container) -> None:
    from forge.tasks.registry import build_task
    from forge.train.config import load_config
    from forge.train.device import TorchCapabilities
    from forge.train.sweep import SweepRunner, load_sweep
    from forge.train.tracking import MlflowTracker

    sw = load_sweep(Path(args.config))
    task = build_task(load_config(sw.base_config).data.adapter, c.settings)
    tracker = MlflowTracker(c.settings.mlflow_tracking_uri, c.settings.mlflow_experiment)
    print(json.dumps(SweepRunner(sw, c.settings, tracker, TorchCapabilities(), task).run(), indent=2))


def _generator(args: argparse.Namespace, c: Container, max_new_tokens: int):  # type: ignore[no-untyped-def]
    from forge.evals.generation import HfGenerator, OpenAICompatGenerator
    from forge.train.device import TorchCapabilities, select_device

    s = c.settings
    if args.frontier:
        if not s.frontier_enabled or s.frontier_api_key is None:
            raise ConfigError("frontier baseline not run: FRONTIER_API_KEY is not set")
        return OpenAICompatGenerator(
            s.frontier_base_url,
            s.frontier_model,
            api_key=s.frontier_api_key.get_secret_value(),
            max_new_tokens=max_new_tokens,
            concurrency=args.concurrency,
        )
    if args.reference:
        return OpenAICompatGenerator(
            s.ollama_base_url,
            args.model or s.reference_model,
            max_new_tokens=max_new_tokens,
            concurrency=args.concurrency,
        )
    if args.endpoint:
        extra = json.loads(args.extra_body) if args.extra_body else None
        return OpenAICompatGenerator(
            args.endpoint, args.model, extra_body=extra, max_new_tokens=max_new_tokens, concurrency=args.concurrency
        )
    if not args.model:
        raise ConfigError("--model is required for a local model")
    device = select_device(args.device, TorchCapabilities())
    return HfGenerator.load(
        args.model,
        device,
        Path(args.adapter) if args.adapter else None,
        args.batch_size,
        max_new_tokens,
        quant=args.quant,
    )


def _eval(args: argparse.Namespace, c: Container) -> None:
    from forge.evals.runner import EvalRunner
    from forge.tasks.registry import build_task
    from forge.train.tracking import MlflowTracker, Tracker

    task = build_task(args.task, c.settings)
    examples = task.load(Path(args.root), args.version, args.split)[: args.limit]
    gen = _generator(args, c, task.max_new_tokens)
    tracker: Tracker | None = None
    if not args.no_track:
        tracker = MlflowTracker(c.settings.mlflow_tracking_uri, c.settings.mlflow_experiment)
    report = EvalRunner(task, gen, tracker, Path(args.out_dir)).run(examples, args.split, args.label)
    print(json.dumps({**report.summary(), "predictions": str(report.predictions_path)}))


def _promote(args: argparse.Namespace, c: Container) -> None:
    from forge.evals.generation import HfGenerator
    from forge.tasks.base import Example
    from forge.tasks.registry import build_task
    from forge.train.device import TorchCapabilities, select_device
    from forge.train.promotion import PromotionService
    from forge.train.tracking import MlflowAdapterRegistry

    task = build_task(args.task, c.settings)
    gate_examples = task.load(Path(args.root), args.version, args.split)[: args.limit]
    device = select_device("auto", TorchCapabilities())

    def scorer(adapter_dir: Path, examples: list[Example]) -> dict[str, float]:
        gen = HfGenerator.load(args.base_model, device, adapter_dir, max_new_tokens=task.max_new_tokens)
        return task.score(gen.generate([e.messages for e in examples]).texts, examples).metrics

    service = PromotionService(
        MlflowAdapterRegistry(c.settings.mlflow_tracking_uri), task, scorer, Path("outputs/registry-cache")
    )
    gate = f"{args.version}-{args.split}-{len(gate_examples)}"
    r = service.promote(args.name, gate_examples, gate, args.min_delta, args.floor, args.dry_run)
    print(
        json.dumps(
            {
                "name": r.name,
                "candidate": r.candidate_version,
                "champion": r.champion_version,
                "candidate_score": r.candidate_score,
                "champion_score": r.champion_score,
                "promoted": r.decision.promote and not args.dry_run,
                "reason": r.decision.reason,
                "gate": gate,
            }
        )
    )


def _analyze(args: argparse.Namespace, _: Container) -> None:
    from forge.evals.analysis import breakdown, load_rows, markdown

    print(markdown(breakdown(load_rows(Path(args.predictions)))))


def _serve(args: argparse.Namespace, c: Container) -> None:
    import uvicorn

    from forge.serve.app import create_app

    uvicorn.run(create_app(c), host=args.host, port=args.port)


def build_parser() -> argparse.ArgumentParser:
    from forge.tasks.registry import TASK_NAMES

    p = argparse.ArgumentParser(prog="forge")
    sub = p.add_subparsers(required=True)

    d = sub.add_parser("data", help="generate a dataset")
    d.add_argument("task", choices=TASK_NAMES)
    d.add_argument("--version", required=True)
    d.add_argument("--root", default="data")
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--n-train", type=int)
    d.add_argument("--n-val", type=int)
    d.add_argument("--n-test", type=int)
    d.set_defaults(fn=_data)

    t = sub.add_parser("train", help="train an adapter from a YAML config")
    t.add_argument("--config", required=True)
    t.set_defaults(fn=_train)

    sw = sub.add_parser("sweep", help="Optuna hyperparameter search on the validation split")
    sw.add_argument("--config", required=True)
    sw.set_defaults(fn=_sweep)

    e = sub.add_parser("eval", help="score a model on a task split")
    e.add_argument("task", choices=TASK_NAMES)
    e.add_argument("--model", help="HF model id, served model name with --endpoint, or Ollama model")
    e.add_argument("--adapter", help="local PEFT adapter dir")
    e.add_argument("--quant", default="none", choices=["none", "4bit"], help="load the local base in 4-bit")
    e.add_argument("--endpoint", help="OpenAI-compatible base URL instead of a local model")
    e.add_argument("--reference", action="store_true", help="local reference model via Ollama")
    e.add_argument("--frontier", action="store_true", help="frontier model (needs FRONTIER_API_KEY)")
    e.add_argument("--extra-body", help="JSON merged into each request")
    e.add_argument("--concurrency", type=int, default=1)
    e.add_argument("--version", required=True)
    e.add_argument("--root", default="data")
    e.add_argument("--split", default="test", choices=["train", "val", "test"])
    e.add_argument("--limit", type=int)
    e.add_argument("--batch-size", type=int, default=8)
    e.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    e.add_argument("--label", help="name for the predictions file and MLflow run")
    e.add_argument("--out-dir", default="outputs/evals")
    e.add_argument("--no-track", action="store_true")
    e.set_defaults(fn=_eval)

    pr = sub.add_parser("promote", help="eval-gated candidate → champion promotion")
    pr.add_argument("name", help="registered model name")
    pr.add_argument("--task", required=True, choices=TASK_NAMES)
    pr.add_argument("--base-model", default="Qwen/Qwen3-1.7B")
    pr.add_argument("--version", required=True)
    pr.add_argument("--root", default="data")
    pr.add_argument("--split", default="val", choices=["val", "test"])
    pr.add_argument("--limit", type=int, default=100)
    pr.add_argument("--min-delta", type=float, default=0.0)
    pr.add_argument("--floor", type=float, default=0.0)
    pr.add_argument("--dry-run", action="store_true")
    pr.set_defaults(fn=_promote)

    a = sub.add_parser("analyze", help="per-group error breakdown of a predictions file")
    a.add_argument("--predictions", required=True)
    a.set_defaults(fn=_analyze)

    s = sub.add_parser("serve", help="run the API in front of the inference backend")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8102)
    s.set_defaults(fn=_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    container = build_container()
    try:
        args.fn(args, container)
    except ForgeError as e:
        log.error("failed", error=type(e).__name__, detail=str(e))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
