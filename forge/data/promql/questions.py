"""Question families: one reference PromQL template and several phrasings each.

A *template* is one phrasing of one family (`<family>.<n>`); splits are made on templates, so the test set holds
phrasings never seen in training, and some whole families too.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from forge.data.promql.catalog import GROUPS, NAMESPACE, SERVICES, TOPICS, pods

WINDOWS = {"1m": "the last minute", "5m": "the last 5 minutes", "15m": "the last 15 minutes", "1h": "the last hour"}
QUANTILES = {"0.5": "median", "0.9": "p90", "0.95": "p95", "0.99": "p99"}


@dataclass(frozen=True)
class Family:
    id: str
    query: str
    phrasings: tuple[str, ...]


NS = NAMESPACE
FAMILIES: tuple[Family, ...] = (
    Family(
        "req_rate_service",
        'sum(rate(http_requests_total{{service="{s}"}}[{w}]))',
        (
            "What is the request rate per second of the {s} service over {wt}?",
            "How many requests per second is {s} serving, averaged over {wt}?",
            "{s} throughput in req/s ({w} window)",
        ),
    ),
    Family(
        "req_rate_by_service",
        "sum by (service) (rate(http_requests_total[{w}]))",
        (
            "Show the request rate per service over {wt}.",
            "Requests per second broken down by service, {w} rate window.",
            "Which services get how much traffic? Per-second rate over {wt}, one value per service.",
        ),
    ),
    Family(
        "error_ratio_service",
        'sum(rate(http_requests_total{{service="{s}",code=~"5.."}}[{w}])) / '
        'sum(rate(http_requests_total{{service="{s}"}}[{w}]))',
        (
            "What fraction of {s} requests failed with a 5xx over {wt}?",
            "Error ratio (5xx / all) for {s}, {w} window.",
            "Share of server errors among all {s} requests in {wt}",
        ),
    ),
    Family(
        "errors_by_service",
        'sum by (service) (rate(http_requests_total{{code=~"5.."}}[{w}]))',
        (
            "Rate of 5xx responses per service over {wt}.",
            "How many server errors per second does each service return ({w} window)?",
            "Per-service 5xx rate, {w}",
        ),
    ),
    Family(
        "latency_q_service",
        'histogram_quantile({q}, sum by (le) (rate(http_request_duration_seconds_bucket{{service="{s}"}}[{w}])))',
        (
            "What is the {qt} latency of {s} over {wt}?",
            "{qt} request duration in seconds for the {s} service, {w} window.",
            "Give me {s}'s {qt} response time across all its pods ({wt}).",
        ),
    ),
    Family(
        "latency_q_by_service",
        "histogram_quantile({q}, sum by (service, le) (rate(http_request_duration_seconds_bucket[{w}])))",
        (
            "{qt} latency of every service over {wt}.",
            "Per-service {qt} request duration, {w} window.",
            "Show the {qt} response time for each service ({wt}).",
        ),
    ),
    Family(
        "avg_latency_service",
        'sum(rate(http_request_duration_seconds_sum{{service="{s}"}}[{w}])) / '
        'sum(rate(http_request_duration_seconds_count{{service="{s}"}}[{w}]))',
        (
            "Average request latency of {s} over {wt}, in seconds.",
            "Mean response time for {s} ({w} window).",
            "What's the average duration of a {s} request in {wt}?",
        ),
    ),
    Family(
        "req_rate_method_code",
        'sum(rate(http_requests_total{{service="{s}",method="{m}",code="{c}"}}[{w}]))',
        (
            "Per-second rate of {m} requests to {s} that returned {c}, over {wt}.",
            "How many {m} calls with status {c} per second does {s} get ({w} window)?",
            "{s}: rate of {m} {c} responses over {wt}",
        ),
    ),
    Family(
        "topk_services",
        "topk({k}, sum by (service) (rate(http_requests_total[{w}])))",
        (
            "Which {k} services have the highest request rate over {wt}?",
            "Top {k} services by traffic ({w} rate window).",
            "List the {k} busiest services by requests per second over {wt}.",
        ),
    ),
    Family(
        "cpu_by_pod",
        f'sum by (pod) (rate(container_cpu_usage_seconds_total{{{{namespace="{NS}"}}}}[{{w}}]))',
        (
            "CPU usage in cores of each pod in the shop namespace over {wt}.",
            "How many CPU cores is every shop pod using ({w} rate)?",
            "Per-pod CPU consumption in namespace shop, {w} window",
        ),
    ),
    Family(
        "cpu_service",
        f'sum(rate(container_cpu_usage_seconds_total{{{{namespace="{NS}",pod=~"{{s}}-.*"}}}}[{{w}}]))',
        (
            "Total CPU cores used by all {s} pods over {wt}.",
            "How much CPU does the {s} service consume across its pods ({w} window)?",
            "{s} CPU usage in cores, summed over pods, {wt}",
        ),
    ),
    Family(
        "mem_by_pod",
        f'sum by (pod) (container_memory_working_set_bytes{{{{namespace="{NS}"}}}})',
        (
            "Current memory working set of each pod in the shop namespace, in bytes.",
            "How much memory is every shop pod using right now?",
            "Per-pod working-set memory, namespace shop",
        ),
    ),
    Family(
        "mem_service_mib",
        f'sum(container_memory_working_set_bytes{{{{namespace="{NS}",pod=~"{{s}}-.*"}}}}) / 1024 / 1024',
        (
            "Total memory used by the {s} pods, in MiB.",
            "How many MiB of memory does {s} use across all its pods?",
            "{s} working-set memory summed over pods, MiB",
        ),
    ),
    Family(
        "restarts_by_pod",
        f'sum by (pod) (increase(kube_pod_container_status_restarts_total{{{{namespace="{NS}"}}}}[{{w}}]))',
        (
            "How many times did each shop pod restart in {wt}?",
            "Container restarts per pod in namespace shop over {wt}.",
            "Restart count increase per pod, {w} window, shop namespace",
        ),
    ),
    Family(
        "pods_restarting",
        f'count(increase(kube_pod_container_status_restarts_total{{{{namespace="{NS}"}}}}[{{w}}]) > 0)',
        (
            "How many shop pods restarted at least once in {wt}?",
            "Number of pods in namespace shop with restarts during {wt}.",
            "Count the shop pods that restarted in the {w} window",
        ),
    ),
    Family(
        "targets_down",
        "up == 0",
        (
            "Which scrape targets are down right now?",
            "List all targets whose up metric is 0.",
            "Show me the instances Prometheus cannot scrape at the moment.",
        ),
    ),
    Family(
        "up_by_job",
        "sum by (job) (up)",
        (
            "How many targets are up in each job?",
            "Number of healthy scrape targets per job.",
            "Per job, count the instances that are up.",
        ),
    ),
    Family(
        "disk_free_ratio",
        'node_filesystem_avail_bytes{{mountpoint="/"}} / node_filesystem_size_bytes{{mountpoint="/"}}',
        (
            "What fraction of the root filesystem is free on each node?",
            "Free disk ratio of / per instance.",
            "Show available / total for the root mount on every node.",
        ),
    ),
    Family(
        "disk_low",
        'node_filesystem_avail_bytes{{mountpoint="/"}} / node_filesystem_size_bytes{{mountpoint="/"}} < {t}',
        (
            "Which nodes have less than {tp}% of their root filesystem free?",
            "Nodes whose / free ratio is below {t}.",
            "Find root filesystems with under {tp} percent free space.",
        ),
    ),
    Family(
        "lag_by_group",
        "sum by (consumergroup) (kafka_consumergroup_lag)",
        (
            "Total Kafka consumer lag for each consumer group.",
            "How far behind is every consumer group, summed over topics and partitions?",
            "Consumer lag per group",
        ),
    ),
    Family(
        "lag_topic_max",
        'max(kafka_consumergroup_lag{{topic="{topic}"}})',
        (
            "What is the highest consumer lag on the {topic} topic?",
            "Worst partition lag for topic {topic}, across groups.",
            "Max kafka consumer lag, topic {topic}",
        ),
    ),
    Family(
        "lag_group_topic",
        'sum(kafka_consumergroup_lag{{consumergroup="{g}",topic="{topic}"}})',
        (
            "How many messages is {g} behind on {topic}?",
            "Total lag of consumer group {g} on topic {topic}, all partitions.",
            "{g} lag on {topic}",
        ),
    ),
    Family(
        "error_ratio_above",
        'sum by (service) (rate(http_requests_total{{code=~"5.."}}[{w}])) / '
        "sum by (service) (rate(http_requests_total[{w}])) > {t}",
        (
            "Which services have a 5xx error ratio above {t} over {wt}?",
            "Services where more than {tp}% of requests failed with 5xx in {wt}.",
            "List services whose server-error share exceeds {t} ({w} window).",
        ),
    ),
    Family(
        "req_increase",
        'sum(increase(http_requests_total{{service="{s}"}}[{w}]))',
        (
            "How many requests did {s} serve in {wt}?",
            "Total number of {s} requests during {wt}.",
            "Request count for {s} over the past {w}",
        ),
    ),
    Family(
        "rate_by_code",
        'sum by (code) (rate(http_requests_total{{service="{s}"}}[{w}]))',
        (
            "Request rate of {s} broken down by status code over {wt}.",
            "Per status code, how many requests per second does {s} answer ({w})?",
            "{s} req/s by response code, {wt}",
        ),
    ),
    Family(
        "cpu_top_pods",
        f'topk({{k}}, sum by (pod) (rate(container_cpu_usage_seconds_total{{{{namespace="{NS}"}}}}[{{w}}])))',
        (
            "Which {k} shop pods use the most CPU over {wt}?",
            "Top {k} pods by CPU usage in namespace shop ({w} rate).",
            "The {k} most CPU-hungry pods in shop, {wt}",
        ),
    ),
    Family(
        "not_found_by_service",
        'sum by (service) (rate(http_requests_total{{code="404"}}[{w}]))',
        (
            "Rate of 404 responses per service over {wt}.",
            "How many not-found errors per second does each service return ({w})?",
            "Per-service 404 rate, {w} window",
        ),
    ),
    Family(
        "mem_pod_avg",
        'avg_over_time(container_memory_working_set_bytes{{namespace="shop",pod="{pod}"}}[{w}])',
        (
            "Average memory working set of pod {pod} over {wt}.",
            "Mean memory usage of {pod} in {wt}, bytes.",
            "{pod} memory, averaged over the {w} window",
        ),
    ),
)


def render(family: Family, phrasing: int, rng: random.Random) -> tuple[str, str]:
    """Draws parameter values and returns (question, reference query)."""
    w = rng.choice(list(WINDOWS))
    q = rng.choice(list(QUANTILES))
    t = rng.choice(("0.01", "0.05", "0.2"))
    all_pods = [p for pair in pods().values() for p in pair]
    params = {
        "s": rng.choice(SERVICES),
        "w": w,
        "wt": WINDOWS[w],
        "q": q,
        "qt": QUANTILES[q],
        "m": rng.choice(("GET", "POST")),
        "c": rng.choice(("200", "404", "500")),
        "k": str(rng.choice((2, 3, 5))),
        "t": t,
        "tp": f"{float(t) * 100:g}",
        "topic": rng.choice(TOPICS),
        "g": rng.choice(GROUPS),
        "pod": rng.choice(all_pods),
    }
    if family.id == "error_ratio_above":
        params["t"] = rng.choice(("0.01", "0.03"))
        params["tp"] = f"{float(params['t']) * 100:g}"
    if family.id == "disk_low":
        params["t"] = rng.choice(("0.1", "0.2", "0.5"))
        params["tp"] = f"{float(params['t']) * 100:g}"
    question = family.phrasings[phrasing].format(**params)
    return question[0].upper() + question[1:], family.query.format(**params)
