"""Spike: one server, base + several LoRA adapters, adapter chosen per request.

Scores each target on the ledger test split through the OpenAI-compatible API and reports how often the served
outputs differ between targets (they must, or per-request selection is not happening).

  vLLM:        python serve_check.py --endpoint http://127.0.0.1:8101/v1 --backend vllm --base base \
                 --adapters ledger ledger-small
  llama-server: same with --backend llama-cpp (adapters addressed by load order)
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from forge.data.ledger import dataset
from forge.data.ledger.prompt import prompt_messages
from forge.evals.generation import OpenAICompatGenerator
from forge.evals.ledger_checker import score


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", required=True)
    p.add_argument("--backend", choices=["vllm", "llama-cpp"], required=True)
    p.add_argument("--base", required=True, help="served base model name")
    p.add_argument("--adapters", nargs="+", required=True)
    p.add_argument("--version", default="v1")
    p.add_argument("--limit", type=int, default=40)
    p.add_argument("--out", type=Path)
    p.add_argument("--extra-body", default="{}", help="JSON merged into every request")
    args = p.parse_args()

    samples = dataset.read(Path("data"), args.version).splits["test"][: args.limit]
    prompts = [prompt_messages(s.sms) for s in samples]
    extra = json.loads(args.extra_body)
    targets = ["none", *args.adapters]
    outputs: dict[str, list[str]] = {}
    report: dict[str, dict[str, float]] = {}
    for target in targets:
        if args.backend == "vllm":
            gen = OpenAICompatGenerator(args.endpoint, args.base if target == "none" else target, extra_body=extra)
        else:
            scales = [{"id": i, "scale": 1.0 if a == target else 0.0} for i, a in enumerate(args.adapters)]
            gen = OpenAICompatGenerator(args.endpoint, args.base, extra_body={**extra, "lora": scales})
        result = gen.generate(prompts)
        outputs[target] = result.texts
        sc = score(result.texts, [s.label for s in samples])
        report[target] = {**sc.as_metrics(), "tokens_per_s_sequential": result.new_tokens / result.seconds}
    differ = {
        f"{a} vs {b}": sum(x != y for x, y in zip(outputs[a], outputs[b], strict=True)) / len(samples)
        for a, b in itertools.combinations(targets, 2)
    }
    result_doc = {
        "n": len(samples),
        "scores": report,
        "share_of_outputs_that_differ": differ,
        "example": {t: outputs[t][0] for t in targets},
        "sms": samples[0].sms,
    }
    print(json.dumps(result_doc, indent=2, ensure_ascii=False))
    if args.out:
        args.out.write_text(json.dumps(result_doc, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
