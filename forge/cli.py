"""`forge` command line: data generation, training, evaluation and the API server."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from forge.core.container import Container, build_container
from forge.core.errors import ForgeError
from forge.core.logging import get_logger

log = get_logger("forge.cli")


def _data_ledger(args: argparse.Namespace, _: Container) -> None:
    from forge.data.ledger import dataset

    spec = dataset.DatasetSpec(
        version=args.version, seed=args.seed, n_train=args.n_train, n_val=args.n_val, n_test=args.n_test
    )
    path = dataset.write(dataset.build(spec), Path(args.root))
    log.info("dataset_written", path=str(path))


def _train(args: argparse.Namespace, c: Container) -> None:
    from forge.train.config import load_config
    from forge.train.device import TorchCapabilities
    from forge.train.sft import SftTrainer
    from forge.train.tracking import MlflowTracker

    cfg = load_config(Path(args.config))
    tracker = MlflowTracker(c.settings.mlflow_tracking_uri, c.settings.mlflow_experiment)
    result = SftTrainer(cfg, c.settings, tracker, TorchCapabilities()).run()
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


def _eval_ledger(args: argparse.Namespace, c: Container) -> None:
    from forge.data.ledger import dataset
    from forge.evals.generation import Generator, HfGenerator, OpenAICompatGenerator
    from forge.evals.runner import LedgerEvalRunner
    from forge.train.device import TorchCapabilities, select_device
    from forge.train.tracking import MlflowTracker, Tracker

    samples = dataset.read(Path(args.root), args.version).splits[args.split][: args.limit]
    gen: Generator
    if args.endpoint:
        extra = json.loads(args.extra_body) if args.extra_body else None
        gen = OpenAICompatGenerator(args.endpoint, args.model, extra_body=extra)
    else:
        device = select_device(args.device, TorchCapabilities())
        adapter = Path(args.adapter) if args.adapter else None
        gen = HfGenerator(args.model, device, adapter, batch_size=args.batch_size)
    tracker: Tracker | None = None
    if not args.no_track:
        tracker = MlflowTracker(c.settings.mlflow_tracking_uri, c.settings.mlflow_experiment)
    report = LedgerEvalRunner(gen, tracker).run(samples, args.split)
    print(
        json.dumps(
            {
                "generator": report.generator,
                "split": report.split,
                "n": report.score.n,
                "gen_tokens_per_s": report.tokens_per_s,
                "seconds": report.seconds,
                **report.score.as_metrics(),
            }
        )
    )


def _serve(args: argparse.Namespace, c: Container) -> None:
    import uvicorn

    from forge.serve.app import create_app

    uvicorn.run(create_app(c), host=args.host, port=args.port)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="forge")
    sub = p.add_subparsers(required=True)

    d = sub.add_parser("data", help="generate datasets").add_subparsers(required=True)
    dl = d.add_parser("ledger")
    dl.add_argument("--version", required=True)
    dl.add_argument("--root", default="data")
    dl.add_argument("--seed", type=int, default=7)
    dl.add_argument("--n-train", type=int, default=2000)
    dl.add_argument("--n-val", type=int, default=200)
    dl.add_argument("--n-test", type=int, default=300)
    dl.set_defaults(fn=_data_ledger)

    t = sub.add_parser("train", help="train an adapter from a YAML config")
    t.add_argument("--config", required=True)
    t.set_defaults(fn=_train)

    e = sub.add_parser("eval", help="score a model").add_subparsers(required=True)
    el = e.add_parser("ledger")
    el.add_argument("--model", required=True, help="HF model id, or served model name with --endpoint")
    el.add_argument("--adapter", help="local PEFT adapter dir")
    el.add_argument("--endpoint", help="OpenAI-compatible base URL instead of a local model")
    el.add_argument("--extra-body", help="JSON merged into each request (e.g. llama-server lora scales)")
    el.add_argument("--version", required=True)
    el.add_argument("--root", default="data")
    el.add_argument("--split", default="test", choices=["train", "val", "test"])
    el.add_argument("--limit", type=int)
    el.add_argument("--batch-size", type=int, default=8)
    el.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    el.add_argument("--no-track", action="store_true")
    el.set_defaults(fn=_eval_ledger)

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
