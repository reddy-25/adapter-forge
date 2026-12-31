"""A normalized view of the namespace and its kubectl-style rendering.

The simulator and the live kind collector both produce a `Snapshot`, and both render it with `render`, so a model
trained on simulated observations sees the same format on a real cluster.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import yaml

from forge.sandbox.simulator import Health, evaluate
from forge.sandbox.world import NAMESPACE, Cluster, Manifest, container


@dataclass(frozen=True)
class PodView:
    name: str
    deployment: str
    ready: bool
    status: str
    restarts: int
    message: str
    logs: tuple[str, ...]


@dataclass(frozen=True)
class Snapshot:
    pods: list[PodView]
    services: dict[str, Manifest]
    endpoints: dict[str, list[str]]  # service → pod names
    deployments: dict[str, Manifest]
    configmaps: dict[str, Manifest]
    history: dict[str, list[str]]  # deployment → images per revision, oldest first
    events: list[str] = field(default_factory=list)


def pod_name(deployment: str) -> str:
    h = hashlib.sha1(deployment.encode()).hexdigest()
    return f"{deployment}-{h[:9]}-{h[9:14]}"


_STATUS = {"Ready": "Running", "NotReady": "Running", "OOMKilled": "CrashLoopBackOff"}


def from_cluster(cluster: Cluster, health: Health | None = None) -> Snapshot:
    health = health or evaluate(cluster)
    pods, events = [], []
    for name, st in health.pods.items():
        pod = pod_name(name)
        restarts = 6 if st.reason in ("CrashLoopBackOff", "OOMKilled") else 0
        pods.append(PodView(pod, name, st.ready, _STATUS.get(st.reason, st.reason), restarts, st.message, st.logs))
        if st.reason == "ImagePullBackOff":
            image = container(cluster.deployments[name])["image"]
            events += [
                f'Warning  Failed   pod/{pod}  Failed to pull image "{image}": not found',
                f"Warning  Failed   pod/{pod}  Error: ImagePullBackOff",
            ]
        elif st.reason == "CreateContainerConfigError":
            events.append(f"Warning  Failed   pod/{pod}  Error: {st.message}")
        elif st.reason == "CrashLoopBackOff":
            events.append(f"Warning  BackOff  pod/{pod}  Back-off restarting failed container {name}")
        elif st.reason == "OOMKilled":
            limit = container(cluster.deployments[name]).get("resources", {}).get("limits", {}).get("memory")
            events += [
                f"Warning  BackOff  pod/{pod}  Back-off restarting failed container {name}",
                f"Normal   Killing  pod/{pod}  Container {name} terminated: OOMKilled (limit {limit})",
            ]
        elif st.reason == "NotReady":
            events.append(f"Warning  Unhealthy  pod/{pod}  {st.message}")
    endpoints = {svc: [pod_name(d) for d in deps] for svc, deps in health.endpoints.items()}
    history = {
        n: [container(m)["image"] for m in cluster.history.get(n, [])] + [container(d)["image"]]
        for n, d in cluster.deployments.items()
    }
    return Snapshot(
        pods, dict(cluster.services), endpoints, dict(cluster.deployments), dict(cluster.configmaps), history, events
    )


def _table(rows: list[list[str]]) -> str:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("   ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip() for r in rows)


def _trim_deployment(dep: Manifest) -> dict[str, Any]:
    c = dict(container(dep))
    c.pop("command", None)  # the busybox start script is sandbox plumbing, not something to fix
    return {
        "metadata": {"name": dep["metadata"]["name"]},
        "spec": {
            "selector": dep["spec"]["selector"],
            "template": {"metadata": dep["spec"]["template"]["metadata"], "spec": {"containers": [c]}},
        },
    }


def render(snap: Snapshot, focus: list[str] | None = None) -> str:
    """kubectl-style text. `focus` limits the YAML dumps to the named deployments/services (all broken ones by
    default) to keep the prompt short."""
    ns = NAMESPACE
    broken = {p.deployment for p in snap.pods if not p.ready}
    empty = {s for s, eps in snap.endpoints.items() if not eps}
    focus_set = set(focus) if focus is not None else broken | empty
    out = [
        f"$ kubectl -n {ns} get pods",
        _table(
            [["NAME", "READY", "STATUS", "RESTARTS"]]
            + [[p.name, "1/1" if p.ready else "0/1", p.status, str(p.restarts)] for p in snap.pods]
        ),
    ]
    out += [
        f"$ kubectl -n {ns} get endpoints",
        _table(
            [["NAME", "ENDPOINTS"]]
            + [[s, ",".join(f"{e}:8080" for e in eps) or "<none>"] for s, eps in snap.endpoints.items()]
        ),
    ]
    if snap.events:
        out += [f"$ kubectl -n {ns} get events --field-selector type!=Normal", *snap.events]
    for p in snap.pods:
        if p.logs and not p.ready:
            out += [f"$ kubectl -n {ns} logs {p.name} --previous", *p.logs]
    out += [
        f"$ kubectl -n {ns} get configmaps",
        _table([["NAME", "DATA"]] + [[n, str(len(cm.get("data") or {}))] for n, cm in snap.configmaps.items()]),
    ]
    for name in sorted(focus_set):
        if name in snap.deployments:
            out += [
                f"$ kubectl -n {ns} get deployment {name} -o yaml",
                yaml.safe_dump(_trim_deployment(snap.deployments[name]), sort_keys=False).rstrip(),
            ]
            cm_names = [
                s.get("configMapRef", {}).get("name") for s in container(snap.deployments[name]).get("envFrom") or []
            ]
            for cm in cm_names:
                shown = cm if cm in snap.configmaps else next(iter(sorted(snap.configmaps)), None)
                if shown is not None:
                    out += [
                        f"$ kubectl -n {ns} get configmap {shown} -o yaml",
                        yaml.safe_dump({"data": snap.configmaps[shown].get("data") or {}}).rstrip(),
                    ]
            if len(snap.history.get(name, [])) > 1:
                out += [f"$ kubectl -n {ns} rollout history deployment/{name}"] + [
                    f"REVISION {i}  image={img}" for i, img in enumerate(snap.history[name], 1)
                ]
        if name in snap.services:
            svc = snap.services[name]
            out += [
                f"$ kubectl -n {ns} get service {name} -o yaml",
                yaml.safe_dump({"metadata": {"name": name}, "spec": svc["spec"]}, sort_keys=False).rstrip(),
            ]
    return "\n".join(out)
