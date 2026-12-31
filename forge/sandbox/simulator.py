"""Offline health simulator: derives each pod's status from the desired state, mirroring what the busybox
workloads do in a real cluster (image pull, ConfigMap lookup, startup checks, memory limit, readiness probe,
Service selection). Validated against kind on a sample of scenarios (see docs/PROGRESS.md)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from forge.sandbox.world import AVAILABLE_IMAGES, SERVICES, Cluster, container

_MEM = re.compile(r"^(\d+(?:\.\d+)?)(Ki|Mi|Gi|K|M|G)?$")


def mem_mb(value: str | int | None) -> float | None:
    if value is None:
        return None
    m = _MEM.match(str(value).strip())
    if not m:
        return None
    n, unit = float(m.group(1)), m.group(2) or ""
    factor = {
        "Ki": 1 / 1024,
        "Mi": 1,
        "Gi": 1024,
        "K": 1e3 / 1024**2,
        "M": 1e6 / 1024**2,
        "G": 1e9 / 1024**2,
        "": 1 / 1024**2,
    }[unit]
    return n * factor


@dataclass(frozen=True)
class PodStatus:
    deployment: str
    phase: str  # Running | Pending | Waiting
    reason: str  # Ready | NotReady | ImagePullBackOff | CreateContainerConfigError | CrashLoopBackOff | OOMKilled
    message: str = ""
    ready: bool = False
    logs: tuple[str, ...] = ()


@dataclass(frozen=True)
class Health:
    pods: dict[str, PodStatus]
    endpoints: dict[str, list[str]]  # service → ready deployments behind it
    problems: list[str] = field(default_factory=list)

    @property
    def healthy(self) -> bool:
        return not self.problems


def pod_status(cluster: Cluster, name: str) -> PodStatus:
    dep = cluster.deployments[name]
    app = SERVICES.get(name)
    c = container(dep)
    image = str(c.get("image", ""))
    if image not in AVAILABLE_IMAGES:
        return PodStatus(
            name, "Waiting", "ImagePullBackOff", f'Back-off pulling image "{image}": manifest for {image} not found'
        )
    env: dict[str, str] = {}
    for src in c.get("envFrom") or []:
        ref = (src.get("configMapRef") or {}).get("name")
        if ref is None:
            continue
        cm = cluster.configmaps.get(ref)
        if cm is None:
            if (src.get("configMapRef") or {}).get("optional"):
                continue
            return PodStatus(name, "Waiting", "CreateContainerConfigError", f'configmap "{ref}" not found')
        env.update({k: str(v) for k, v in (cm.get("data") or {}).items()})
    for item in c.get("env") or []:
        if "value" in item:
            env[item["name"]] = str(item["value"])
        elif (ref := ((item.get("valueFrom") or {}).get("configMapKeyRef") or {})).get("name"):
            cm = cluster.configmaps.get(ref["name"])
            if cm is None or ref.get("key") not in (cm.get("data") or {}):
                return PodStatus(
                    name,
                    "Waiting",
                    "CreateContainerConfigError",
                    f"couldn't find key {ref.get('key')} in ConfigMap {ref['name']}",
                )
            env[item["name"]] = str(cm["data"][ref["key"]])
    if app is None:
        return PodStatus(name, "Running", "Ready", ready=True)
    for key in (*app.config_keys, *app.required_env):
        if not env.get(key):
            return PodStatus(
                name,
                "Waiting",
                "CrashLoopBackOff",
                "back-off restarting failed container",
                logs=(f"FATAL: {key} is not set",),
            )
    limit = mem_mb(((c.get("resources") or {}).get("limits") or {}).get("memory"))
    if limit is not None and limit < app.mem_need_mb:
        return PodStatus(name, "Waiting", "OOMKilled", f"container exceeded its {limit:g}Mi memory limit", logs=())
    probe = c.get("readinessProbe")
    if probe:
        http = probe.get("httpGet")
        tcp = probe.get("tcpSocket")
        port = (http or tcp or {}).get("port")
        if _port(port, c) != app.port:
            return PodStatus(
                name,
                "Running",
                "NotReady",
                f"Readiness probe failed: dial tcp 10.244.0.12:{port}: connect: connection refused",
                logs=(f"{name} listening on :{app.port}",),
            )
        if http and http.get("path", "/") not in ("/", "/index.html"):
            return PodStatus(
                name,
                "Running",
                "NotReady",
                "Readiness probe failed: HTTP probe failed with statuscode: 404",
                logs=(f"{name} listening on :{app.port}",),
            )
    return PodStatus(name, "Running", "Ready", ready=True, logs=(f"{name} listening on :{app.port}",))


def _port(port: object, c: dict[str, object]) -> int | None:
    if isinstance(port, int):
        return port
    if isinstance(port, str):
        if port.isdigit():
            return int(port)
        for p in c.get("ports") or []:  # type: ignore[attr-defined]
            if p.get("name") == port:
                return int(p["containerPort"])
    return None


def evaluate(cluster: Cluster) -> Health:
    pods = {name: pod_status(cluster, name) for name in cluster.deployments}
    endpoints: dict[str, list[str]] = {}
    problems = [f"deployment/{n}: {p.reason}" for n, p in pods.items() if not p.ready]
    for name, svc in cluster.services.items():
        selector = (svc.get("spec") or {}).get("selector") or {}
        ready = []
        for dname, dep in cluster.deployments.items():
            labels = dep["spec"]["template"]["metadata"].get("labels") or {}
            if selector and all(labels.get(k) == v for k, v in selector.items()) and pods[dname].ready:
                ready.append(dname)
        endpoints[name] = ready
        if not ready:
            problems.append(f"service/{name}: no ready endpoints")
    return Health(pods, endpoints, problems)
