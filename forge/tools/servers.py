"""The three MCP servers. Tool names, descriptions and argument names are what the embedding tool selector indexes,
so they are written for a model to choose from.

- kubernetes: reads and policy-checked writes through a ClusterBackend (simulator or real kubectl)
- prometheus: instant/range queries and metadata over the HTTP API
- jenkins: jobs, builds, logs, deploy history and the declarative linter over the REST API
"""

from __future__ import annotations

import json
from typing import Any

import httpx
from mcp.server import MCPServer

from forge.tools.cluster import ClusterBackend


def kubernetes_server(backend: ClusterBackend) -> MCPServer:
    m = MCPServer("kubernetes")
    ns = backend.namespace
    k = f"kubectl -n {ns}"

    @m.tool()
    def namespace_overview() -> str:
        """Pods with status and restarts, service endpoints, warning events, crash logs and the YAML of broken
        workloads in the namespace. Start every investigation here."""
        return backend.snapshot_text()

    @m.tool()
    def list_pods() -> str:
        """List pods in the namespace with READY, STATUS and RESTARTS."""
        return backend.read(f"{k} get pods")

    @m.tool()
    def describe_pod(pod: str) -> str:
        """Describe one pod: containers, image, env, probes, resource limits and its recent events."""
        return backend.read(f"{k} describe pod {pod}")

    @m.tool()
    def get_pod_logs(pod: str, previous: bool = False) -> str:
        """Container logs of a pod; previous=true returns the logs of the last crashed container."""
        return backend.read(f"{k} logs {pod}" + (" --previous" if previous else ""))

    @m.tool()
    def get_events(involved_object: str = "") -> str:
        """Warning events in the namespace (image pull errors, back-offs, OOM kills, probe failures),
        optionally only for one object."""
        return backend.read(f"{k} get events {involved_object}".strip())

    @m.tool()
    def get_deployment(name: str) -> str:
        """YAML of a deployment: image, env, envFrom ConfigMaps, resources, readiness probe, selector."""
        return backend.read(f"{k} get deployment {name} -o yaml")

    @m.tool()
    def list_deployments() -> str:
        """List deployments with ready/desired replicas."""
        return backend.read(f"{k} get deployments")

    @m.tool()
    def rollout_history(deployment: str) -> str:
        """Revision history of a deployment with the image of each revision."""
        return backend.read(f"{k} rollout history deployment/{deployment}")

    @m.tool()
    def get_service(name: str) -> str:
        """YAML of a service: selector and ports."""
        return backend.read(f"{k} get service {name} -o yaml")

    @m.tool()
    def get_endpoints(service: str = "") -> str:
        """Endpoints (ready pod IPs) behind services; an empty list means the selector matches no ready pod."""
        return backend.read(f"{k} get endpoints {service}".strip())

    @m.tool()
    def list_configmaps() -> str:
        """List ConfigMaps in the namespace with their number of keys."""
        return backend.read(f"{k} get configmaps")

    @m.tool()
    def get_configmap(name: str) -> str:
        """Keys and values of one ConfigMap."""
        return backend.read(f"{k} get configmap {name} -o yaml")

    @m.tool()
    def top_pods() -> str:
        """Current CPU and memory usage per pod."""
        return backend.read(f"{k} top pods")

    @m.tool()
    def set_image(deployment: str, container: str, image: str) -> str:
        """Change the container image of a deployment (rolls out a new revision)."""
        return backend.write(f"{k} set image deployment/{deployment} {container}={image}")

    @m.tool()
    def rollout_undo(deployment: str) -> str:
        """Roll a deployment back to its previous revision."""
        return backend.write(f"{k} rollout undo deployment/{deployment}")

    @m.tool()
    def rollout_restart(deployment: str) -> str:
        """Restart all pods of a deployment without changing its spec."""
        return backend.write(f"{k} rollout restart deployment/{deployment}")

    @m.tool()
    def set_env(deployment: str, name: str, value: str) -> str:
        """Set an environment variable on a deployment's container."""
        return backend.write(f"{k} set env deployment/{deployment} {name}={value}")

    @m.tool()
    def set_memory_limit(deployment: str, container: str, limit: str) -> str:
        """Set the memory limit of a container, e.g. limit=256Mi."""
        return backend.write(f"{k} set resources deployment/{deployment} -c {container} --limits=memory={limit}")

    @m.tool()
    def patch_resource(kind: str, name: str, patch: dict[str, Any]) -> str:
        """Strategic-merge patch a deployment, service or configmap; use null to delete a key."""
        return backend.write(f"{k} patch {kind}/{name} -p '{json.dumps(patch)}'")

    @m.tool()
    def create_configmap(name: str, data: dict[str, str]) -> str:
        """Create a ConfigMap from literal key/value pairs."""
        lits = " ".join(f"--from-literal={key}={v}" for key, v in data.items())
        return backend.write(f"{k} create configmap {name} {lits}")

    @m.tool()
    def delete_pod(pod: str) -> str:
        """Delete one pod so its deployment recreates it."""
        return backend.write(f"{k} delete pod {pod}")

    @m.tool()
    def scale_deployment(deployment: str, replicas: int) -> str:
        """Change the replica count of a deployment (scaling to zero is blocked)."""
        return backend.write(f"{k} scale deployment/{deployment} --replicas={replicas}")

    return m


def prometheus_server(base_url: str, timeout_s: float = 10.0) -> MCPServer:
    m = MCPServer("prometheus")
    client = httpx.Client(base_url=base_url, timeout=timeout_s)

    def get(path: str, **params: Any) -> str:
        try:
            resp = client.get(path, params={k: v for k, v in params.items() if v not in (None, "")})
        except httpx.HTTPError as e:
            return f"error: {e}"
        return resp.text[:8000]

    @m.tool()
    def query(promql: str, time: str = "") -> str:
        """Run an instant PromQL query (optionally at a unix time) and return the result vector."""
        return get("/api/v1/query", query=promql, time=time)

    @m.tool()
    def query_range(promql: str, start: str, end: str, step: str = "60s") -> str:
        """Run a PromQL range query between two unix times and return the series."""
        return get("/api/v1/query_range", query=promql, start=start, end=end, step=step)

    @m.tool()
    def list_metrics() -> str:
        """List all metric names known to Prometheus."""
        return get("/api/v1/label/__name__/values")

    @m.tool()
    def label_values(label: str, metric: str = "") -> str:
        """List the values of a label, optionally only on one metric (e.g. label=service)."""
        return get(f"/api/v1/label/{label}/values", **({"match[]": metric} if metric else {}))

    @m.tool()
    def find_series(selector: str) -> str:
        """List the label sets of series matching a selector such as up{job="node"}."""
        return get("/api/v1/series", **{"match[]": selector})

    @m.tool()
    def metric_metadata(metric: str = "") -> str:
        """Type (counter, gauge, histogram) and help text of metrics."""
        return get("/api/v1/metadata", metric=metric)

    @m.tool()
    def scrape_targets() -> str:
        """Scrape targets with their health (up/down) and last error."""
        return get("/api/v1/targets")

    @m.tool()
    def firing_alerts() -> str:
        """Alerts currently pending or firing."""
        return get("/api/v1/alerts")

    @m.tool()
    def alert_rules() -> str:
        """Configured alerting and recording rules with their expressions and thresholds."""
        return get("/api/v1/rules")

    return m


def jenkins_server(base_url: str, user: str = "", token: str = "", timeout_s: float = 20.0) -> MCPServer:
    m = MCPServer("jenkins")
    client = httpx.Client(base_url=base_url, timeout=timeout_s, auth=(user, token) if user else None)

    def call(method: str, path: str, **kw: Any) -> str:
        try:
            resp = client.request(method, path, **kw)
        except httpx.HTTPError as e:
            return f"error: {e}"
        return resp.text[:8000]

    @m.tool()
    def list_jobs() -> str:
        """List Jenkins jobs with their last build result."""
        return call("GET", "/api/json", params={"tree": "jobs[name,color,lastBuild[number,result]]"})

    @m.tool()
    def get_job(job: str) -> str:
        """Configuration summary and recent builds of one job."""
        return call("GET", f"/job/{job}/api/json")

    @m.tool()
    def get_build(job: str, build: str = "lastBuild") -> str:
        """Result, duration, parameters and causes of one build."""
        return call("GET", f"/job/{job}/{build}/api/json")

    @m.tool()
    def build_log(job: str, build: str = "lastBuild") -> str:
        """Console output of a build (truncated)."""
        return call("GET", f"/job/{job}/{build}/consoleText")

    @m.tool()
    def recent_deploys(job: str = "deploy") -> str:
        """Recent deployment builds: what was deployed, when and by whom (recent changes for RCA)."""
        return call("GET", f"/job/{job}/api/json", params={"tree": "builds[number,result,timestamp,actions]{0,10}"})

    @m.tool()
    def trigger_build(job: str, parameters: dict[str, str] | None = None) -> str:
        """Start a build of a job, optionally with parameters."""
        path = f"/job/{job}/buildWithParameters" if parameters else f"/job/{job}/build"
        return call("POST", path, params=parameters or {})

    @m.tool()
    def validate_jenkinsfile(jenkinsfile: str) -> str:
        """Lint a declarative Jenkinsfile with Jenkins' own validator."""
        return call("POST", "/pipeline-model-converter/validate", data={"jenkinsfile": jenkinsfile})

    @m.tool()
    def list_nodes() -> str:
        """Build agents with their status and labels."""
        return call("GET", "/computer/api/json")

    @m.tool()
    def build_queue() -> str:
        """Builds waiting in the queue and why."""
        return call("GET", "/queue/api/json")

    return m
