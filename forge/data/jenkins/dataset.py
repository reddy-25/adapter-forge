"""Builds the jenkins-pipeline dataset: phrasing-disjoint splits of (request → reference Jenkinsfile)."""

from __future__ import annotations

import random
from typing import Any

from forge.data.jenkins.spec import PHRASINGS, render, request_text, sample_spec
from forge.tasks.base import Example

SYSTEM_PROMPT = (
    "You write Jenkins declarative pipelines. Reply with only the Jenkinsfile, no explanation. Use a Kubernetes pod "
    "agent (`agent { kubernetes { yaml ... } }`) with one container per tool, run steps inside `container(...)`, put "
    "the build timeout in `options`, use `retry(n)` around the step to retry, wrap risky deploy steps in "
    "`script { try { ... } catch (err) { ... } }`, and send email with `mail` inside `post`."
)


def prompt_messages(request: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": request}]


def split_phrasings(seed: int) -> dict[str, list[int]]:
    ids = list(range(len(PHRASINGS)))
    random.Random(seed).shuffle(ids)
    return {"test": ids[:2], "val": ids[2:3], "train": ids[3:]}


def build(
    seed: int = 7, n_train: int = 400, n_val: int = 60, n_test: int = 100
) -> tuple[dict[str, Any], dict[str, list[Example]]]:
    spec_info = {"seed": seed, "n_train": n_train, "n_val": n_val, "n_test": n_test}
    split = split_phrasings(seed)
    rng = random.Random(seed + 1)
    sizes = {"train": n_train, "val": n_val, "test": n_test}
    out: dict[str, list[Example]] = {}
    for name, ids in split.items():
        rows = []
        for i in range(sizes[name]):
            phr = rng.choice(ids)
            spec = sample_spec(rng)
            rows.append(
                Example(
                    id=f"{name}-{i:05d}",
                    group=f"phrasing-{phr}",
                    messages=prompt_messages(request_text(spec, phr)),
                    target=render(spec),
                    meta={"spec": spec.model_dump(mode="json")},
                )
            )
        out[name] = rows
    return spec_info, out
