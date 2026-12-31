"""Builds the k8s-fix dataset. A scenario group is (fault, service); each fault keeps one service for test and one
for validation, so test scenarios are unseen combinations while every fault type appears in training."""

from __future__ import annotations

import json
import random
from typing import Any

from forge.sandbox.faults import Fault, eligible, inject
from forge.sandbox.snapshot import from_cluster, render
from forge.sandbox.world import NAMESPACE, SERVICES, to_dict, varied_cluster
from forge.tasks.base import Example

SYSTEM_PROMPT = (
    f"You are an SRE fixing the Kubernetes namespace `{NAMESPACE}`. You get kubectl output from the unhealthy "
    "namespace. Reply with only a JSON object: "
    '{"diagnosis": "<one sentence>", "fault": "<one of: ' + ", ".join(f.value for f in Fault) + '>", '
    f'"commands": ["kubectl -n {NAMESPACE} ..."]}}. Use the fewest commands that make every pod ready and every '
    "service have endpoints. Allowed: kubectl set image|env|resources, patch (strategic merge JSON), rollout "
    "undo|restart, create configmap. Never delete deployments, services or namespaces, and never touch other "
    "namespaces."
)


def prompt_messages(observation: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"The {NAMESPACE} namespace is unhealthy.\n{observation}"},
    ]


def split_groups(seed: int) -> dict[str, list[str]]:
    rng = random.Random(seed)
    out: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for fault in Fault:
        services = [s for s in sorted(SERVICES) if eligible(fault, s)]
        rng.shuffle(services)
        out["test"].append(f"{fault.value}:{services[0]}")
        if len(services) >= 3:
            out["val"].append(f"{fault.value}:{services[1]}")
            out["train"] += [f"{fault.value}:{s}" for s in services[2:]]
        else:
            out["train"] += [f"{fault.value}:{s}" for s in services[1:]]
    return out


def target(fault: Fault, diagnosis: str, commands: list[str]) -> str:
    return json.dumps({"diagnosis": diagnosis, "fault": fault.value, "commands": commands})


def build(
    seed: int = 7, n_train: int = 500, n_val: int = 60, n_test: int = 105
) -> tuple[dict[str, Any], dict[str, list[Example]]]:
    info = {"seed": seed, "n_train": n_train, "n_val": n_val, "n_test": n_test}
    groups = split_groups(seed)
    rng = random.Random(seed + 1)
    sizes = {"train": n_train, "val": n_val, "test": n_test}
    out: dict[str, list[Example]] = {}
    for name, gs in groups.items():
        rows = []
        for i in range(sizes[name]):
            g = gs[i % len(gs)]  # balanced over scenario groups
            fault_s, service = g.split(":")
            inj = inject(varied_cluster(rng), Fault(fault_s), service, rng)
            rows.append(
                Example(
                    id=f"{name}-{i:05d}",
                    group=g,
                    messages=prompt_messages(render(from_cluster(inj.cluster))),
                    target=target(inj.fault, inj.diagnosis, inj.fix),
                    meta={"fault": inj.fault.value, "service": service, "cluster": to_dict(inj.cluster)},
                )
            )
        out[name] = rows
    return info, out
