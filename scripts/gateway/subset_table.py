"""Scores every column of the README results table on the same examples as each gateway reference run: the first n
test examples (n = what that reference run covered), read from the saved per-example predictions. Writes
evals/results/gateway-reference.json and prints a markdown table. Usage: python scripts/gateway/subset_table.py"""

import json
from collections import Counter
from pathlib import Path

E = Path("outputs/evals")
# task → (per-example field of the primary metric, {column: predictions file label})
M1 = {"base": "base", "gemma3:4b": "ref-gemma3-4b", "lora": "m1-lora"}
# ledger's README column is the spike adapter with prompt v2
LEDGER = {"base": "base-promptv2", "gemma3:4b": "ref-gemma3-4b-promptv2", "lora": "spike-lora-promptv2"}
TASKS = {
    "ledger": ("exact", LEDGER),
    "promql": ("match", M1),
    "jenkins-pipeline": ("passed", M1),
    "rca": ("correct", M1),
    "k8s-fix": ("fixed", M1),
}
REFS = ["gpt-oss-120b", "llama-3.3-70b"]


def rows(task: str, label: str) -> list[dict]:
    p = E / f"{task}-test-{label}.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []


out: dict[str, dict] = {}
for model in REFS:
    for task, (field, cols) in TASKS.items():
        ref = rows(task, f"ref-{model}")
        if not ref:
            continue
        n, ids = len(ref), [r["id"] for r in ref]
        scores = {}
        for col, label in {**cols, model: f"ref-{model}"}.items():
            rs = rows(task, label)[:n]
            assert [r["id"] for r in rs] == ids, f"{task}/{label}: examples differ"
            scores[col] = round(sum(bool(r[field]) for r in rs) / n, 3)
        served = dict(Counter(r.get("served_by", "") for r in ref))
        out.setdefault(model, {})[task] = {"n": n, "metric": field, "scores": scores, "served_by": served}

Path("evals/results/gateway-reference.json").write_text(json.dumps(out, indent=2) + "\n")
for model, tasks in out.items():
    print(f"\n{model}\n| task | n | base | gemma3:4b | {model} | lora | served by |")
    for task, e in tasks.items():
        sc = e["scores"]
        print(
            f"| {task} | {e['n']} | {sc['base']:.2f} | {sc['gemma3:4b']:.2f} | {sc[model]:.2f} | {sc['lora']:.2f} "
            f"| {e['served_by']} |"
        )
