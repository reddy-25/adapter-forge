"""The metric catalog of the seeded Prometheus, and a deterministic OpenMetrics writer for it.

The series are synthetic but shaped like a small shop on Kubernetes: request counters and latency histograms per
service, container CPU / memory / restarts, scrape targets, filesystems and Kafka consumer lag. A few anomalies are
planted (payment returns 5xx, one target is down, one pod restarts, one disk is nearly full) so questions about
problems have non-empty answers.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

SERVICES = ("checkout", "cart", "payment", "catalog", "auth", "search")
NAMESPACE = "shop"
METHODS = ("GET", "POST")
CODES = ("200", "404", "500")
BUCKETS = ("0.05", "0.1", "0.25", "0.5", "1", "2.5", "+Inf")
TOPICS = ("orders", "payments", "inventory")
GROUPS = ("order-processor", "ledger-writer")
NODES = ("node-1", "node-2", "node-3")
JOBS = {
    "shop-api": ("10.0.1.11:9090", "10.0.1.12:9090", "10.0.1.13:9090"),
    "node": ("node-1:9100", "node-2:9100", "node-3:9100"),
    "kafka-exporter": ("10.0.2.20:9308",),
}

START = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
HOURS = 6
STEP_S = 30
EVAL_TIME = START.timestamp() + HOURS * 3600  # every question is answered at this instant

# The catalog the model sees in its system prompt: name, type, labels, meaning.
METRICS: tuple[tuple[str, str, str, str], ...] = (
    ("http_requests_total", "counter", "service, method, code, pod", "HTTP requests served"),
    ("http_request_duration_seconds_bucket", "histogram", "service, pod, le", "request latency buckets"),
    ("http_request_duration_seconds_sum", "counter", "service, pod", "total request latency"),
    ("http_request_duration_seconds_count", "counter", "service, pod", "number of timed requests"),
    ("container_cpu_usage_seconds_total", "counter", "namespace, pod, container", "CPU seconds used"),
    ("container_memory_working_set_bytes", "gauge", "namespace, pod, container", "memory working set"),
    ("kube_pod_container_status_restarts_total", "counter", "namespace, pod, container", "container restarts"),
    ("up", "gauge", "job, instance", "1 if the scrape target is up, 0 if down"),
    ("node_filesystem_avail_bytes", "gauge", "instance, mountpoint", "free bytes on a filesystem"),
    ("node_filesystem_size_bytes", "gauge", "instance, mountpoint", "size of a filesystem"),
    ("kafka_consumergroup_lag", "gauge", "consumergroup, topic, partition", "messages behind the head"),
)


def catalog_text() -> str:
    lines = [f"- {n} ({t}; labels: {lbl}): {desc}" for n, t, lbl, desc in METRICS]
    lines.append(
        f'Label values: service in {{{", ".join(SERVICES)}}}; namespace="{NAMESPACE}"; pods are named '
        "<service>-<hash>-<id>; method in {GET, POST}; code in {200, 404, 500}; topic in "
        f'{{{", ".join(TOPICS)}}}; consumergroup in {{{", ".join(GROUPS)}}}; mountpoint="/"; '
        f"job in {{{', '.join(JOBS)}}}."
    )
    return "\n".join(lines)


@dataclass(frozen=True)
class Series:
    name: str
    labels: dict[str, str]
    values: list[float]

    def lines(self, timestamps: list[float]) -> Iterator[str]:
        lbl = ",".join(f'{k}="{v}"' for k, v in sorted(self.labels.items()))
        for ts, v in zip(timestamps, self.values, strict=True):
            yield f"{self.name}{{{lbl}}} {_num(v)} {ts:.0f}"


def _num(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:.6g}"


def pods() -> dict[str, tuple[str, str]]:
    rng = random.Random(11)
    out: dict[str, tuple[str, str]] = {}
    for s in SERVICES:
        h = "".join(rng.choices("abcdef0123456789", k=6))
        out[s] = (f"{s}-{h}-x1", f"{s}-{h}-x2")
    return out


def build_series(seed: int = 3) -> tuple[list[float], list[Series]]:
    rng = random.Random(seed)
    n = HOURS * 3600 // STEP_S + 1
    ts = [START.timestamp() + i * STEP_S for i in range(n)]
    out: list[Series] = []
    base_rps = {"checkout": 12.0, "cart": 30.0, "payment": 8.0, "catalog": 55.0, "auth": 20.0, "search": 40.0}
    err_share = {s: 0.004 for s in SERVICES} | {"payment": 0.06, "checkout": 0.012}
    lat_scale = {"checkout": 0.18, "cart": 0.06, "payment": 0.35, "catalog": 0.04, "auth": 0.08, "search": 0.12}
    pod_names = pods()

    def diurnal(i: int) -> float:
        return 1.0 + 0.3 * math.sin(2 * math.pi * i / (n / 1.5))

    for svc in SERVICES:
        for pod in pod_names[svc]:
            share = rng.uniform(0.4, 0.6)
            for method in METHODS:
                m_share = 0.7 if method == "GET" else 0.3
                for code in CODES:
                    c_share = {"500": err_share[svc], "404": 0.02}.get(code, 1 - err_share[svc] - 0.02)
                    acc = 0.0
                    vals: list[float] = []
                    for i in range(n):
                        acc += base_rps[svc] * share * m_share * c_share * diurnal(i) * STEP_S * rng.uniform(0.8, 1.2)
                        vals.append(round(acc))
                    out.append(
                        Series(
                            "http_requests_total", {"service": svc, "pod": pod, "method": method, "code": code}, vals
                        )
                    )
            # latency histogram: exponential-ish with a per-service scale
            cum = dict.fromkeys(BUCKETS, 0.0)
            hist = {b: [] for b in BUCKETS}  # type: dict[str, list[float]]
            s_sum, s_cnt, sums, cnts = 0.0, 0.0, [], []
            for i in range(n):
                reqs = base_rps[svc] * share * diurnal(i) * STEP_S
                for b in BUCKETS:
                    frac = 1.0 if b == "+Inf" else 1 - math.exp(-float(b) / lat_scale[svc])
                    cum[b] += round(reqs * frac)
                    hist[b].append(cum[b])
                s_cnt = cum["+Inf"]
                s_sum += reqs * lat_scale[svc] * rng.uniform(0.9, 1.1)
                sums.append(round(s_sum, 3))
                cnts.append(s_cnt)
            for b in BUCKETS:
                out.append(
                    Series("http_request_duration_seconds_bucket", {"service": svc, "pod": pod, "le": b}, hist[b])
                )
            out.append(Series("http_request_duration_seconds_sum", {"service": svc, "pod": pod}, sums))
            out.append(Series("http_request_duration_seconds_count", {"service": svc, "pod": pod}, cnts))
            # container resources
            core = {"payment": 0.6, "catalog": 0.9, "search": 1.4}.get(svc, 0.3) * rng.uniform(0.7, 1.3)
            acc, cpu = 0.0, []
            for i in range(n):
                acc += core * diurnal(i) * STEP_S * rng.uniform(0.9, 1.1)
                cpu.append(round(acc, 2))
            c_lbl = {"namespace": NAMESPACE, "pod": pod, "container": svc}
            out.append(Series("container_cpu_usage_seconds_total", c_lbl, cpu))
            mem0 = {"search": 900, "catalog": 600}.get(svc, 250) * 1024**2 * rng.uniform(0.8, 1.2)
            leak = 1.0 + (0.8 if pod.endswith("x2") and svc == "checkout" else 0.0)
            out.append(
                Series(
                    "container_memory_working_set_bytes",
                    c_lbl,
                    [round(mem0 * (1 + (leak - 1) * i / n) * rng.uniform(0.98, 1.02)) for i in range(n)],
                )
            )
            restarts = [0.0] * n
            if pod.endswith("x2") and svc == "checkout":
                count = 0
                for i in range(n):
                    if i > n // 2 and i % 60 == 0:
                        count += 1
                    restarts[i] = count
            out.append(Series("kube_pod_container_status_restarts_total", c_lbl, restarts))
    for job, instances in JOBS.items():
        for inst in instances:
            down_from = n - 240 if inst == "10.0.1.13:9090" else n + 1
            out.append(Series("up", {"job": job, "instance": inst}, [0.0 if i >= down_from else 1.0 for i in range(n)]))
    for node in NODES:
        size = 200 * 1024**3
        free0 = {"node-3": 0.12}.get(node, rng.uniform(0.4, 0.7))
        drift = 0.06 if node == "node-3" else 0.01
        lbl = {"instance": f"{node}:9100", "mountpoint": "/"}
        out.append(Series("node_filesystem_size_bytes", lbl, [float(size)] * n))
        out.append(
            Series("node_filesystem_avail_bytes", lbl, [round(size * (free0 - drift * i / n)) for i in range(n)])
        )
    for group in GROUPS:
        for topic in TOPICS:
            for part in ("0", "1"):
                lag0 = {"payments": 4000}.get(topic, 200) if group == "ledger-writer" else 50
                out.append(
                    Series(
                        "kafka_consumergroup_lag",
                        {"consumergroup": group, "topic": topic, "partition": part},
                        [round(lag0 * rng.uniform(0.5, 1.5) * (1 + i / n)) for i in range(n)],
                    )
                )
    return ts, out


def write_openmetrics(path: Path, seed: int = 3) -> int:
    """Writes every series as OpenMetrics text for `promtool tsdb create-blocks-from openmetrics`."""
    ts, series = build_series(seed)
    by_name: dict[str, list[Series]] = {}
    for s in series:
        by_name.setdefault(s.name, []).append(s)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for name, group in by_name.items():
            f.write(f"# TYPE {name} unknown\n")
            for s in group:
                for line in s.lines(ts):
                    f.write(line + "\n")
                    count += 1
        f.write("# EOF\n")
    return count
