"""Builds the rca dataset. Groups are (fault, root service); each fault keeps one root for test where it has two or
more, so test incidents are unseen combinations while every fault type appears in training.

Training targets are written from the injected ground truth (fault, root, the lines that show it). The design's
plan was frontier-written reports given the answer as a hint; no frontier key exists, so the reference report is
rendered from the label instead (see docs/PROGRESS.md)."""

from __future__ import annotations

import json
import random
from typing import Any

from forge.data.rca.incidents import FAULT_TYPES, Incident, build_incident, roots_for
from forge.tasks.base import Example

SYSTEM_PROMPT = (
    "You are an SRE doing root-cause analysis for the shop app (services: frontend, checkout, payment, cart, catalog; "
    "dependencies: redis, postgres). Read the incident bundle and reply with only a JSON object: "
    '{"root_cause_service": "<service>", "fault_type": "<one of: ' + ", ".join(FAULT_TYPES) + '>", '
    '"suspects": ["<most likely>", "<second>", "<third>"], "evidence": ["<lines copied verbatim from the bundle>"], '
    '"summary": "<one sentence>"}. Evidence lines must be exact copies of bundle lines.'
)


def prompt_messages(bundle: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": bundle}]


def split_groups(seed: int) -> dict[str, list[str]]:
    rng = random.Random(seed)
    out: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for fault in FAULT_TYPES:
        roots = sorted(roots_for(fault))
        rng.shuffle(roots)
        if len(roots) >= 2:
            out["test"].append(f"{fault}:{roots[0]}")
            roots = roots[1:]
        if len(roots) >= 3:
            out["val"].append(f"{fault}:{roots[0]}")
            roots = roots[1:]
        out["train"] += [f"{fault}:{r}" for r in roots]
    return out


def target(inc: Incident) -> str:
    return json.dumps(
        {
            "root_cause_service": inc.root,
            "fault_type": inc.fault,
            "suspects": inc.suspects,
            "evidence": inc.evidence,
            "summary": inc.summary,
        }
    )


def build(
    seed: int = 7, n_train: int = 500, n_val: int = 60, n_test: int = 120
) -> tuple[dict[str, Any], dict[str, list[Example]]]:
    info = {"seed": seed, "n_train": n_train, "n_val": n_val, "n_test": n_test}
    groups = split_groups(seed)
    rng = random.Random(seed + 1)
    out: dict[str, list[Example]] = {}
    for name, size in (("train", n_train), ("val", n_val), ("test", n_test)):
        gs = groups[name]
        rows = []
        for i in range(size):
            fault, root = gs[i % len(gs)].split(":")
            inc = build_incident(fault, root, rng)
            rows.append(
                Example(
                    id=f"{name}-{i:05d}",
                    group=f"{fault}:{root}",
                    messages=prompt_messages(inc.bundle),
                    target=target(inc),
                    meta={"fault": fault, "root": root},
                )
            )
        out[name] = rows
    return info, out
