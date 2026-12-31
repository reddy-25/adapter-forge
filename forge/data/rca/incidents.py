"""Synthetic incidents on the shop app. Each has one injected root cause; the bundle shows its symptoms, how they
propagate to callers, and unrelated noise (healthy logs, harmless recent changes, normal metrics).

Config-level faults reuse the sandbox injectors and renderer, so the PODS/EVENTS part looks exactly like what the
live collector produces from kind. App-level faults (bad deploy, dependency down, pool exhaustion, slow dependency,
memory leak) exist only as synthetic bundles for now.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from forge.sandbox.faults import Fault, eligible, inject
from forge.sandbox.snapshot import from_cluster, render
from forge.sandbox.world import SERVICES, container, varied_cluster

CALLERS: dict[str, tuple[str, ...]] = {  # who calls whom
    "frontend": ("checkout", "catalog"),
    "checkout": ("payment", "cart", "postgres"),
    "cart": ("redis",),
    "catalog": ("postgres",),
    "payment": (),
}
APP_FAULTS = ("bad_deploy", "dependency_down", "connection_exhaustion", "slow_dependency", "memory_leak")
CONFIG_FAULTS = tuple(f.value for f in Fault)
FAULT_TYPES = APP_FAULTS + CONFIG_FAULTS
INFRA = ("redis", "postgres")
APP_SERVICES = tuple(SERVICES)


def callers_of(service: str) -> list[str]:
    return [c for c, deps in CALLERS.items() if service in deps]


def roots_for(fault: str) -> list[str]:
    if fault == "dependency_down":
        return list(INFRA)
    if fault == "connection_exhaustion":
        return ["checkout", "catalog"]  # the services holding a Postgres pool
    if fault == "slow_dependency":
        return ["payment", "cart", "catalog", "checkout"]
    if fault in CONFIG_FAULTS:
        return [s for s in APP_SERVICES if eligible(Fault(fault), s)]
    return list(APP_SERVICES)


@dataclass(frozen=True)
class Incident:
    fault: str
    root: str
    bundle: str
    evidence: list[str]
    suspects: list[str]
    summary: str


class _Log:
    def __init__(self, t0: datetime, rng: random.Random) -> None:
        self.t, self.rng, self.lines = t0, rng, []  # type: datetime, random.Random, list[str]

    def add(self, service: str, level: str, msg: str) -> str:
        self.t += timedelta(seconds=self.rng.randint(1, 20))
        line = f"{self.t:%Y-%m-%dT%H:%M:%SZ} {service} {level} {msg}"
        self.lines.append(line)
        return line


_NOISE = {
    "frontend": ("GET /products 200 {ms}ms", "GET / 200 {ms}ms", "GET /cart 200 {ms}ms"),
    "checkout": ("order {id} placed in {ms}ms", "POST /checkout 200 {ms}ms"),
    "payment": ("charge {id} authorized in {ms}ms", "POST /charge 200 {ms}ms"),
    "cart": ("GET /cart/{id} 200 {ms}ms", "cart {id} updated"),
    "catalog": ("GET /products 200 {ms}ms", "cache refresh done in {ms}ms"),
}


def _noise(log: _Log, rng: random.Random, n: int, exclude: set[str]) -> None:
    for _ in range(n):
        s = rng.choice([s for s in _NOISE if s not in exclude] or list(_NOISE))
        log.add(s, "INFO", rng.choice(_NOISE[s]).format(ms=rng.randint(8, 180), id=rng.randint(10000, 99999)))


def _version(rng: random.Random) -> str:
    return f"1.{rng.randint(2, 14)}.{rng.randint(0, 9)}"


def _changes(rng: random.Random, t0: datetime, real: tuple[str, str] | None) -> list[str]:
    """Recent changes: the causal one (if any) plus 1-2 harmless ones on other services."""
    items: list[tuple[datetime, str]] = []
    others = [s for s in APP_SERVICES if real is None or s != real[0]]
    for s in rng.sample(others, rng.randint(1, 2)):
        kind = rng.choice(("deploy", "config", "scale"))
        when = t0 - timedelta(minutes=rng.randint(15, 600))
        if kind == "deploy":
            v = _version(rng)
            items.append((when, f"deployment/{s} image {s}:{v} -> {s}:{v[:-1]}{int(v[-1]) + 1} (rollout complete)"))
        elif kind == "config":
            items.append((when, f"configmap/{s}-config LOG_LEVEL info -> debug"))
        else:
            items.append((when, f"hpa/{s} maxReplicas 4 -> 6"))
    if real is not None:
        items.append((t0 - timedelta(minutes=rng.randint(3, 25)), real[1]))
    return [f"{w:%Y-%m-%dT%H:%MZ} {text}" for w, text in sorted(items)]


def _metrics(rng: random.Random, abnormal: list[str]) -> list[str]:
    normal = [f"{s} http 5xx rate {rng.uniform(0.01, 0.2):.2f}% (baseline 0.1%)" for s in rng.sample(APP_SERVICES, 2)]
    normal.append(f"{rng.choice(APP_SERVICES)} p99 latency {rng.uniform(0.08, 0.3):.2f}s (baseline 0.2s)")
    lines = abnormal + normal
    rng.shuffle(lines)
    return lines


def build_incident(fault: str, root: str, rng: random.Random) -> Incident:
    t0 = datetime(2026, 11, 1, tzinfo=UTC) + timedelta(minutes=rng.randint(0, 60 * 24 * 25))
    log = _Log(t0 - timedelta(minutes=10), rng)
    evidence: list[str] = []
    abnormal: list[str] = []
    change: tuple[str, str] | None = None
    pods_text = ""
    upstream = callers_of(root) or ["frontend"]
    victim = upstream[0]
    alert_svc = "frontend" if rng.random() < 0.5 else victim
    _noise(log, rng, rng.randint(3, 6), set())

    if fault in CONFIG_FAULTS:
        inj = inject(varied_cluster(rng), Fault(fault), root, rng)
        pods_text = render(from_cluster(inj.cluster))
        evidence = [
            ln
            for ln in pods_text.splitlines()
            if root in ln
            and any(k in ln for k in ("Failed", "BackOff", "Killing", "Unhealthy", "FATAL", "<none>", "Error"))
        ][:2]
        if not evidence:
            evidence = [ln for ln in pods_text.splitlines() if ln.startswith(root) and "0/1" in ln][:1]
        for c in callers_of(root) or ["frontend"]:
            evidence.append(
                log.add(
                    c,
                    "ERROR",
                    f"call to {root} failed: connect: connection refused"
                    if fault != "bad_probe"
                    else f"call to {root} failed: no healthy upstream",
                )
            )
        what = {
            "image_pull": f"deployment/{root} image set to {container(inj.cluster.deployments[root])['image']}",
            "missing_configmap": f"deployment/{root} envFrom changed",
            "missing_config_key": f"configmap/{root}-config edited (keys removed)",
            "missing_env": f"deployment/{root} env updated",
            "oom_limit": f"deployment/{root} resources.limits.memory lowered",
            "bad_probe": f"deployment/{root} readinessProbe changed",
            "bad_selector": f"service/{root} selector changed",
        }[fault]
        change = (root, what) if rng.random() < 0.7 else None
        abnormal = [f"{alert_svc} http 5xx rate {rng.uniform(5, 40):.1f}% (baseline 0.1%)"]
        summary = inj.diagnosis
    elif fault == "bad_deploy":
        new = _version(rng)
        change = (
            root,
            f"deployment/{root} image {root}:{new} -> {root}:{new[:-1]}{int(new[-1]) + 1} (rollout complete)",
        )
        exc = rng.choice(
            (
                "NullPointerException in OrderMapper.toDto",
                "panic: runtime error: index out of range [3]",
                "TypeError: Cannot read properties of undefined (reading 'id')",
                "KeyError: 'currency'",
            )
        )
        for _ in range(rng.randint(2, 3)):
            evidence.append(log.add(root, "ERROR", f"unhandled exception: {exc}"))
        for c in upstream:
            log.add(c, "WARN", f"upstream {root} returned 500")
        abnormal = [f"{root} http 5xx rate {rng.uniform(20, 70):.1f}% (baseline 0.1%)"]
        evidence = evidence[:2]
        summary = f"the latest {root} rollout throws '{exc}' on requests"
    elif fault == "dependency_down":
        users = callers_of(root)
        port = 6379 if root == "redis" else 5432
        for u in users:
            for _ in range(2):
                evidence.append(log.add(u, "ERROR", f"dial tcp {root}:{port}: connect: connection refused"))
        log.add("frontend", "WARN", f"upstream {users[0]} returned 503")
        abnormal = [
            f"{root} up 0 (scrape target down for {rng.randint(3, 12)}m)",
            f"{users[0]} http 5xx rate {rng.uniform(10, 60):.1f}% (baseline 0.1%)",
        ]
        evidence = [abnormal[0], evidence[0]]
        summary = f"{root} is down; {', '.join(users)} cannot connect to it"
    elif fault == "connection_exhaustion":
        for _ in range(3):
            evidence.append(
                log.add(
                    root,
                    "ERROR",
                    "timeout acquiring connection from pool after 30000ms (pool size 20, active 20, waiting 57)",
                )
            )
        abnormal = [
            f"{root} db pool active connections 20/20 (baseline 6)",
            f"{root} p99 latency {rng.uniform(8, 30):.1f}s (baseline 0.2s)",
        ]
        for c in callers_of(root):
            log.add(c, "ERROR", f"timeout calling {root} after 5000ms")
        evidence = [evidence[0], abnormal[0]]
        summary = f"{root} exhausted its Postgres connection pool; requests wait and time out"
    elif fault == "slow_dependency":
        lat = rng.uniform(3, 12)
        abnormal = [f"{root} p99 latency {lat:.1f}s (baseline 0.2s)"]
        evidence.append(log.add(root, "WARN", f"slow request POST /{root} took {int(lat * 1000)}ms"))
        for c in callers_of(root) or ["frontend"]:
            log.add(c, "ERROR", f"timeout calling {root} after 3000ms")
            abnormal.append(f"{c} p99 latency {rng.uniform(3, 5):.1f}s (baseline 0.3s)")
        evidence.append(abnormal[0])
        summary = f"{root} became slow, and its callers time out"
    else:  # memory_leak
        lim = rng.choice((256, 512, 1024))
        abnormal = [f"{root} memory working set {int(lim * 0.97)}Mi rising for 2h (limit {lim}Mi)"]
        evidence.append(log.add(root, "WARN", f"heap usage {rng.randint(91, 99)}% after GC"))
        pods_text = (
            f"$ kubectl -n shop get events --field-selector type!=Normal\n"
            f"Normal   Killing  pod/{root}-7c9d8f6b5-k2x9q  Container {root} terminated: OOMKilled "
            f"(limit {lim}Mi)\nWarning  BackOff  pod/{root}-7c9d8f6b5-k2x9q  Back-off restarting failed "
            f"container {root}"
        )
        evidence += [abnormal[0], pods_text.splitlines()[1]]
        for c in callers_of(root) or ["frontend"]:
            log.add(c, "ERROR", f"call to {root} failed: connection reset by peer")
        evidence = evidence[1:3]
        summary = f"{root} leaks memory until it is OOMKilled at its {lim}Mi limit, then restarts"

    _noise(log, rng, rng.randint(3, 6), {root})
    log.lines.sort()
    alert = rng.choice(
        (
            f"ALERT HighErrorRate {alert_svc}: 5xx ratio above 5% for 5m",
            f"ALERT SLOBurn {alert_svc}: error budget burning 14x over 1h",
            f"ALERT HighLatency {alert_svc}: p99 above 2s for 10m",
        )
    )
    sections = [
        alert,
        "== LOGS ==",
        *log.lines,
        "== METRICS (last 15m vs baseline) ==",
        *_metrics(rng, abnormal),
        "== RECENT CHANGES ==",
        *_changes(rng, t0, change),
    ]
    if pods_text:
        sections[1:1] = ["== CLUSTER ==", pods_text]
    bundle = "\n".join(sections)
    others = [s for s in (*APP_SERVICES, *INFRA) if s != root]
    suspects = [root, *rng.sample([s for s in others if s in (callers_of(root) or others)] or others, 1)]
    suspects += [s for s in rng.sample(others, len(others)) if s not in suspects][: 3 - len(suspects)]
    return Incident(fault, root, bundle, [e for e in evidence if e in bundle][:3], suspects, summary)
