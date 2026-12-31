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
    if args.reference:
        # a general model through the LLM gateway; same prompts and checkers, extra room for hidden reasoning
        return OpenAICompatGenerator(
            s.llm_base_url,
            args.model or s.reference_model,
            api_key=s.llm_key,
            extra_body=s.reference_extra_body,
            max_new_tokens=max_new_tokens + s.reference_reasoning_tokens,
            concurrency=args.concurrency,
            retries=5,
        )
    if args.endpoint:
        extra = json.loads(args.extra_body) if args.extra_body else None
        return OpenAICompatGenerator(
            args.endpoint,
            args.model,
            api_key=args.api_key or s.llm_key,
            extra_body=extra,
            max_new_tokens=max_new_tokens,
            concurrency=args.concurrency,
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


def _tools_eval(args: argparse.Namespace, c: Container) -> None:
    import random

    from forge.sandbox.world import healthy_cluster
    from forge.tasks.registry import build_task
    from forge.tools.cluster import SimulatedBackend
    from forge.tools.selection import OllamaEmbedder, ToolSelector, tool_defs
    from forge.tools.selection_eval import cases, first_tool_accuracy, recall_at_k, schema_tokens, write_report
    from forge.tools.servers import jenkins_server, kubernetes_server, prometheus_server
    from forge.train.modeling import load_tokenizer

    tools = tool_defs(
        [
            kubernetes_server(SimulatedBackend(healthy_cluster())),
            prometheus_server(c.settings.prometheus_url),
            jenkins_server("http://127.0.0.1:1"),
        ]
    )
    tcs = []
    for task in ("k8s-fix", "rca", "promql", "jenkins-pipeline"):
        tcs += cases(task, build_task(task, c.settings).load(Path(args.root), args.version, args.split)[: args.limit])
    emb = OllamaEmbedder(c.settings.embed_base_url)
    ks = (3, 5, 8, 12)
    report: dict[str, object] = {"n_tools": len(tools), "split": args.split, "n_cases": len(tcs), "recall": {}}
    for label, hints, cond, per_server in (
        ("raw", False, False, 0),
        ("cards+condense", True, True, 0),
        ("cards+condense+per-server", True, True, 1),
    ):
        report["recall"][label] = recall_at_k(ToolSelector(tools, emb, hints, cond), tcs, ks, per_server)  # type: ignore[index]
    tok = load_tokenizer(args.base_model)
    report["schema_tokens"] = {
        "all": schema_tokens(tok, tools),
        **{f"top{k}": schema_tokens(tok, tools[:k]) for k in ks},
    }
    if args.first_call:
        from forge.train.device import TorchCapabilities, select_device
        from forge.train.modeling import load_base_model

        device = select_device("auto", TorchCapabilities())
        model = load_base_model(args.base_model, device, "none").eval()
        tok.padding_side = "left"
        sel = ToolSelector(tools, emb)
        sample = random.Random(0).sample(tcs, min(args.first_call, len(tcs)))
        by_name = {t.name: t for t in tools}
        conditions = {
            "all": lambda case: tools,
            f"top{args.k}": lambda case: sel.select(case.query, args.k, per_server=0),
            "oracle": lambda case: [by_name[n] for n in sorted(case.reference)],
        }
        first: dict[str, object] = {}
        report["first_call"] = first
        for name, fn in conditions.items():
            acc, mean_tokens = first_tool_accuracy(model, tok, device, sample, fn)
            first[name] = {"relevant_rate": acc, "mean_prompt_tokens": mean_tokens, "n": len(sample)}
    write_report(Path(args.out), report)
    print(json.dumps(report, indent=2))


def _router_train(args: argparse.Namespace, c: Container) -> None:
    from forge.router import data
    from forge.router.embedding import EmbeddingRouter, choose_threshold, evaluate, train
    from forge.tools.selection import OllamaEmbedder
    from forge.train.tracking import MlflowTracker

    samples = data.build(
        Path(args.root), args.version, c.settings, {"train": args.n_train, "val": args.n_val, "test": args.n_test}
    )
    emb = OllamaEmbedder(c.settings.embed_base_url)
    clf, classes = train(emb, [s.text for s in samples["train"]], [s.label for s in samples["train"]])
    router = EmbeddingRouter(emb, clf, classes, 0.0)
    val_p = router.probabilities([s.text for s in samples["val"]])
    threshold = choose_threshold(val_p, classes, [s.label for s in samples["val"]], args.max_wrong)
    router = EmbeddingRouter(emb, clf, classes, threshold)
    test_p = router.probabilities([s.text for s in samples["test"]])
    m = evaluate(test_p, classes, [s.label for s in samples["test"]], threshold)
    router.save(Path(args.out))
    summary = {"threshold": threshold, "n": {k: len(v) for k, v in samples.items()}, "test": m.__dict__}
    if not args.no_track:
        tracker = MlflowTracker(c.settings.mlflow_tracking_uri, c.settings.mlflow_experiment)
        with tracker.run("router-train", tags={"kind": "router"}):
            tracker.log_params(
                {
                    "embedder": "nomic-embed-text",
                    "classifier": "logreg",
                    "threshold": threshold,
                    "max_wrong": args.max_wrong,
                }
            )
            tracker.log_metrics({f"test_{k}": v for k, v in m.__dict__.items() if isinstance(v, float)})
            tracker.log_dict(summary, "router/report.json")
            tracker.log_artifacts(Path(args.out), "router")
    Path(args.out, "report.json").write_text(json.dumps(summary, indent=2), "utf-8")
    print(json.dumps(summary, indent=2))


def _serve_plan(args: argparse.Namespace, c: Container) -> None:
    import shlex

    from forge.serve.repositories.registry import resolve_champions, vllm_command
    from forge.train.tracking import MlflowAdapterRegistry

    adapters = resolve_champions(
        MlflowAdapterRegistry(c.settings.mlflow_tracking_uri), args.adapters, Path(args.cache), args.alias
    )
    cmd = vllm_command(args.base_model, adapters, args.port, args.max_lora_rank)
    print(
        json.dumps(
            {
                "adapters": [{"name": a.name, "version": a.version, "path": str(a.path)} for a in adapters],
                "command": shlex.join(cmd),
            },
            indent=2,
        )
    )


def _sre_eval(args: argparse.Namespace, c: Container) -> None:
    from forge.orchestrator.evaluate import run_kind, run_simulated, scenarios, summarize
    from forge.orchestrator.llm import OpenAICompatChat
    from forge.orchestrator.models import Budget
    from forge.orchestrator.schemas import structured

    s = c.settings
    model = OpenAICompatChat(
        args.endpoint or s.inference_base_url,
        s.inference_extra_body,
        structured() if args.structured else None,
        api_key=s.inference_key,
        model_prefix=s.inference_model_prefix if args.model_prefix is None else args.model_prefix,
    )
    tracer = c.tracer_provider.get_tracer("forge.orchestrator")
    scs = scenarios(args.per_fault)
    budget = Budget(max_seconds=args.max_seconds)
    runner = run_kind if args.backend == "kind" else run_simulated
    rows = runner(model, tracer, scs, budget)
    summary = summarize(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"backend": args.backend, "structured": args.structured, "summary": summary, "runs": rows},
            indent=2,
            default=str,
        )
    )
    print(json.dumps(summary, indent=2))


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
    e.add_argument("--endpoint", help="OpenAI-compatible base URL (gateway or vLLM) instead of a local model")
    e.add_argument("--api-key", help="bearer key for --endpoint (default LLM_API_KEY)")
    e.add_argument(
        "--reference", action="store_true", help="general model through the LLM gateway (--model, default gpt-oss-120b)"
    )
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

    te = sub.add_parser("tools-eval", help="tool selection: recall@k, schema tokens, first-call accuracy")
    te.add_argument("--version", default="v1")
    te.add_argument("--root", default="data")
    te.add_argument("--split", default="test", choices=["val", "test"])
    te.add_argument("--limit", type=int, default=60, help="cases per task")
    te.add_argument("--base-model", default="Qwen/Qwen3-1.7B")
    te.add_argument("--first-call", type=int, default=0, help="cases for the first-tool-call check (needs model)")
    te.add_argument("--k", type=int, default=8)
    te.add_argument("--out", default="outputs/evals/tools-eval.json")
    te.set_defaults(fn=_tools_eval)

    rt = sub.add_parser("router-train", help="train the embedding router and pick its threshold on validation")
    rt.add_argument("--version", default="v1")
    rt.add_argument("--root", default="data")
    rt.add_argument("--n-train", type=int, default=120, help="prompts per adapter")
    rt.add_argument("--n-val", type=int, default=40)
    rt.add_argument("--n-test", type=int, default=60)
    rt.add_argument("--max-wrong", type=float, default=0.01, help="wrong-adapter budget on validation")
    rt.add_argument("--out", default="outputs/router")
    rt.add_argument("--no-track", action="store_true")
    rt.set_defaults(fn=_router_train)

    sp = sub.add_parser("serve-plan", help="vLLM command serving each adapter's registry champion")
    sp.add_argument("--adapters", nargs="+", default=["ledger", "promql", "jenkins-pipeline", "rca", "k8s-fix"])
    sp.add_argument("--alias", default="champion")
    sp.add_argument("--base-model", default="Qwen/Qwen3-1.7B")
    sp.add_argument("--port", type=int, default=8101)
    sp.add_argument("--max-lora-rank", type=int, default=32)
    sp.add_argument("--cache", default="outputs/serve")
    sp.set_defaults(fn=_serve_plan)

    se = sub.add_parser("sre-eval", help="end-to-end orchestrator eval on injected faults")
    se.add_argument("--backend", default="sim", choices=["sim", "kind"])
    se.add_argument("--endpoint", help="OpenAI-compatible base URL (default INFERENCE_BASE_URL, the gateway)")
    se.add_argument("--model-prefix", help="adapter model name prefix (default INFERENCE_MODEL_PREFIX; '' for vLLM)")
    se.add_argument("--per-fault", type=int, default=2)
    se.add_argument("--max-seconds", type=float, default=180.0)
    se.add_argument("--out", default="outputs/evals/sre-eval.json")
    se.add_argument("--structured", action="store_true", help="JSON-schema constrained decoding for rca / k8s-fix")
    se.set_defaults(fn=_sre_eval)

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
