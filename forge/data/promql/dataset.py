"""Builds the promql dataset: template-disjoint splits of (question → reference query)."""

from __future__ import annotations

import random
from typing import Any

from forge.data.promql.catalog import EVAL_TIME, catalog_text
from forge.data.promql.questions import FAMILIES, render
from forge.tasks.base import Example

SYSTEM_PROMPT = (
    "You write PromQL for a Prometheus server with these metrics:\n"
    + catalog_text()
    + "\nAnswer the question with a single PromQL expression and nothing else: no explanation, no code fence."
)


def prompt_messages(question: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]


def templates() -> list[str]:
    return [f"{f.id}.{i}" for f in FAMILIES for i in range(len(f.phrasings))]


def split_templates(seed: int, val_frac: float = 0.15, test_frac: float = 0.2) -> dict[str, list[str]]:
    ids = sorted(templates())
    random.Random(seed).shuffle(ids)
    n_test, n_val = round(len(ids) * test_frac), round(len(ids) * val_frac)
    return {"test": ids[:n_test], "val": ids[n_test : n_test + n_val], "train": ids[n_test + n_val :]}


def build(
    seed: int = 7, n_train: int = 600, n_val: int = 100, n_test: int = 150
) -> tuple[dict[str, Any], dict[str, list[Example]]]:
    spec = {"seed": seed, "n_train": n_train, "n_val": n_val, "n_test": n_test, "eval_time": EVAL_TIME}
    split = split_templates(seed)
    fam = {f.id: f for f in FAMILIES}
    rng = random.Random(seed + 1)
    sizes = {"train": n_train, "val": n_val, "test": n_test}
    out: dict[str, list[Example]] = {}
    for name, ids in split.items():
        rows = []
        for i in range(sizes[name]):
            tid = rng.choice(ids)
            fid, k = tid.rsplit(".", 1)
            question, query = render(fam[fid], int(k), rng)
            rows.append(
                Example(
                    id=f"{name}-{i:05d}",
                    group=tid,
                    messages=prompt_messages(question),
                    target=query,
                    meta={"family": fid, "time": EVAL_TIME},
                )
            )
        out[name] = rows
    return spec, out
