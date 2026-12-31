"""Live sandbox on kind: create the cluster, deploy the shop app, inject a fault, collect a Snapshot from the real
API (rendered exactly like the simulator's) and wait for health. Same command language as the simulator."""

from __future__ import annotations

import copy
import json
import subprocess
import time
from typing import Any

from forge.core.errors import ForgeError
from forge.core.logging import get_logger
from forge.sandbox.snapshot import PodView, Snapshot
from forge.sandbox.world import IMAGE, NAMESPACE, Cluster

log = get_logger(__name__)

CLUSTER = "af-sandbox"
CONTEXT = f"kind-{CLUSTER}"
NODE_IMAGE = "kindest/node:v1.33.1"


class SandboxError(ForgeError):
    """The kind sandbox could not be created or reached."""


def _run(argv: list[str], stdin: str | None = None, timeout: float = 300, check: bool = True) -> str:
    p = subprocess.run(argv, input=stdin, capture_output=True, text=True, timeout=timeout, check=False)
    if check and p.returncode != 0:
        raise SandboxError(f"{' '.join(argv[:4])}… failed: {p.stderr.strip()[:500]}")
    return p.stdout


def kubectl(*args: str, stdin: str | None = None, check: bool = True, context: str = CONTEXT) -> str:
    return _run(["kubectl", "--context", context, *args], stdin=stdin, check=check, timeout=120)


def create(images: tuple[str, ...] = (IMAGE,)) -> None:
    if CLUSTER not in _run(["kind", "get", "clusters"], check=False).split():
        _run(["kind", "create", "cluster", "--name", CLUSTER, "--image", NODE_IMAGE, "--wait", "180s"], timeout=900)
    for image in images:
        _run(["docker", "pull", "-q", image], timeout=600)
        _run(["kind", "load", "docker-image", image, "--name", CLUSTER], timeout=600)
    kubectl("create", "namespace", NAMESPACE, check=False)


def delete() -> None:
    _run(["kind", "delete", "cluster", "--name", CLUSTER], check=False, timeout=300)


def reset_namespace() -> None:
    kubectl("delete", "deployment,service,configmap", "--all", "-n", NAMESPACE, "--wait=true", check=False)
    # Events outlive the objects they describe (~1 h); stale ones from the previous scenario would be read as evidence
    kubectl("delete", "events", "--all", "-n", NAMESPACE, check=False)
    for _ in range(60):
        if not kubectl("get", "pods", "-n", NAMESPACE, "-o", "name", check=False).strip():
            return
        time.sleep(1)


# busybox as PID 1 ignores SIGTERM, so pods would take the default 30 s to stop; with the Recreate strategy the new
# ReplicaSet (and its rollout history) would not exist until then. Live-only deploy detail, not part of the data.
GRACE_S = 1


def apply(cluster: Cluster) -> None:
    items = copy.deepcopy(cluster.manifests())
    for m in items:
        if m.get("kind") == "Deployment":
            m["spec"]["template"]["spec"]["terminationGracePeriodSeconds"] = GRACE_S
            for ctr in m["spec"]["template"]["spec"]["containers"]:
                _clamp_memory_request(ctr.get("resources", {}))
    doc = {"apiVersion": "v1", "kind": "List", "items": items}
    kubectl("apply", "-f", "-", stdin=json.dumps(doc))


def _mi(v: str) -> float | None:
    units = {"Ki": 1 / 1024, "Mi": 1.0, "Gi": 1024.0}
    for u, f in units.items():
        if v.endswith(u):
            return float(v[: -len(u)]) * f
    return None


def _clamp_memory_request(res: dict[str, Any]) -> None:
    """The API server rejects a memory request above the limit; the simulator does not check it. A fault that lowers
    the limit below the request is applied with the request lowered too (as an operator would have to)."""
    req, lim = res.get("requests", {}).get("memory"), res.get("limits", {}).get("memory")
    if req and lim and (r := _mi(req)) is not None and (lv := _mi(lim)) is not None and r > lv:
        res["requests"]["memory"] = lim


def configmap_refs(obj: Any) -> set[str]:
    """ConfigMap names a manifest references (envFrom, env valueFrom, volumes)."""
    found: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("configMapRef", "configMapKeyRef", "configMap") and isinstance(v, dict) and "name" in v:
                found.add(str(v["name"]))
            found |= configmap_refs(v)
    elif isinstance(obj, list):
        for v in obj:
            found |= configmap_refs(v)
    return found


def deploy_broken(healthy: Cluster, broken: Cluster, timeout_s: float = 90) -> None:
    """Deploys the healthy app, waits for it, then applies the fault as a change (so rollout history exists)."""
    reset_namespace()
    apply(healthy)
    wait_healthy(timeout_s)
    for name in set(healthy.configmaps) - set(broken.configmaps):
        kubectl("delete", "configmap", name, "-n", NAMESPACE)
    apply(broken)
    # A changed or deleted ConfigMap does not restart running pods; the fault shows at the next restart, so restart
    # the deployments that read one (their template is unchanged, so no other revision is added).
    changed = {n for n in healthy.configmaps if healthy.configmaps[n] != broken.configmaps.get(n)}
    for name, dep in broken.deployments.items():
        if dep == healthy.deployments.get(name) and configmap_refs(dep) & changed:
            kubectl("rollout", "restart", f"deployment/{name}", "-n", NAMESPACE)
    time.sleep(5)


def _get(kind: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = json.loads(kubectl("get", kind, "-n", NAMESPACE, "-o", "json"))["items"]
    return items


def _pod_view(pod: dict[str, Any]) -> PodView:
    name = pod["metadata"]["name"]
    dep = pod["metadata"].get("labels", {}).get("app", name)
    statuses = pod.get("status", {}).get("containerStatuses") or []
    cs = statuses[0] if statuses else {}
    ready = bool(cs.get("ready"))
    waiting = (cs.get("state") or {}).get("waiting") or {}
    last = (cs.get("lastState") or {}).get("terminated") or {}
    status = waiting.get("reason") or ("Running" if cs.get("state", {}).get("running") else pod["status"]["phase"])
    if status == "ErrImagePull":
        status = "ImagePullBackOff"
    message = waiting.get("message", "")
    logs: tuple[str, ...] = ()
    if not ready and (cs.get("restartCount", 0) or last):
        out = kubectl("logs", name, "-n", NAMESPACE, "--previous", "--tail=5", check=False).strip()
        logs = tuple(out.splitlines()[-3:]) if out else ()
    return PodView(name, dep, ready, status, int(cs.get("restartCount", 0)), message, logs)


def collect_snapshot(context: str = CONTEXT, namespace: str = NAMESPACE) -> Snapshot:
    pods = [p for p in _get("pods") if not p["metadata"].get("deletionTimestamp")]
    views = [_pod_view(p) for p in pods]
    deployments = {d["metadata"]["name"]: d for d in _get("deployments")}
    services = {s["metadata"]["name"]: s for s in _get("services")}
    configmaps = {c["metadata"]["name"]: c for c in _get("configmaps") if c["metadata"]["name"] != "kube-root-ca.crt"}
    endpoints: dict[str, list[str]] = {}
    for ep in _get("endpoints"):
        names = [
            a.get("targetRef", {}).get("name", a.get("ip"))
            for sub in ep.get("subsets") or []
            for a in sub.get("addresses") or []
        ]
        endpoints[ep["metadata"]["name"]] = names
    history: dict[str, list[str]] = {}
    for rs in sorted(
        _get("replicasets"),
        key=lambda r: int(r["metadata"].get("annotations", {}).get("deployment.kubernetes.io/revision", "0")),
    ):
        owner = (rs["metadata"].get("ownerReferences") or [{}])[0].get("name")
        if owner:
            history.setdefault(owner, []).append(rs["spec"]["template"]["spec"]["containers"][0]["image"])
    current = {p["metadata"]["name"] for p in pods} | set(deployments) | set(services)
    events = []
    for ev in _get("events"):
        if ev["involvedObject"].get("name") not in current:  # objects that no longer exist
            continue
        if ev.get("type") == "Warning" or (ev.get("reason") == "Killing" and "OOM" in ev.get("message", "")):
            obj = ev["involvedObject"]
            events.append(f"{ev['type']}  {ev['reason']}  {obj['kind'].lower()}/{obj['name']}  {ev['message']}")
    for v in views:
        if v.status == "OOMKilled" or "OOMKilled" in json.dumps(
            next((p for p in pods if p["metadata"]["name"] == v.name), {})
        ):
            events.append(f"Normal   Killing  pod/{v.name}  Container {v.deployment} terminated: OOMKilled")
    return Snapshot(views, services, endpoints, deployments, configmaps, history, events[-12:])


def healthy_now() -> tuple[bool, list[str]]:
    snap = collect_snapshot()
    problems = [f"pod/{p.name}: {p.status}" for p in snap.pods if not p.ready]
    problems += [f"service/{s}: no endpoints" for s, eps in snap.endpoints.items() if not eps]
    return not problems and bool(snap.pods), problems


def wait_healthy(timeout_s: float = 90, interval_s: float = 3) -> tuple[bool, list[str]]:
    deadline = time.monotonic() + timeout_s
    ok, problems = False, ["not checked"]
    while time.monotonic() < deadline:
        ok, problems = healthy_now()
        if ok:
            return True, []
        time.sleep(interval_s)
    return ok, problems
