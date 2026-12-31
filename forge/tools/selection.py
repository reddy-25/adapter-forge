"""Embedding-based tool selection: index each tool's name + description + argument names once, embed the request,
and put only the top-k tool schemas in the prompt."""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from typing import Any, Protocol

from mcp.server import MCPServer

# "Tool cards": symptoms and request words each tool is the answer to. Indexed next to the description, because a
# request describes a problem ("CrashLoopBackOff", "p99 is up"), not the tool it needs.
TOOL_HINTS: dict[str, str] = {
    "namespace_overview": "unhealthy namespace, pods not ready, start of an investigation",
    "get_events": "ImagePullBackOff, CreateContainerConfigError, OOMKilled, BackOff, probe failed, warnings",
    "get_pod_logs": "CrashLoopBackOff, FATAL, error messages, exceptions, application logs",
    "rollout_history": "bad rollout, new image, image tag, previous revision, what changed",
    "set_image": "wrong image tag, image not found, ImagePullBackOff fix",
    "rollout_undo": "revert a bad deploy or rollout",
    "get_deployment": "env vars, envFrom ConfigMap, memory limit, readiness probe port and path",
    "list_configmaps": "configmap not found, missing ConfigMap",
    "get_configmap": "missing config key, APP_MODE, configuration values",
    "create_configmap": "configmap not found, recreate missing ConfigMap",
    "patch_resource": "fix probe, fix service selector, fix envFrom reference, add config key",
    "set_env": "env var is not set, missing environment variable, *_URL",
    "set_memory_limit": "OOMKilled, memory limit too low",
    "get_endpoints": "service has no endpoints, <none>, traffic not reaching pods",
    "get_service": "service selector, ports, no endpoints",
    "query": "PromQL, metric values, request rate, error ratio, 5xx, p99 latency, CPU, memory, lag, disk",
    "query_range": "metric trend over time, graph, history of a metric",
    "label_values": "which services, pods, jobs exist; label values",
    "recent_deploys": "recent changes, deployments, releases, what was deployed when",
    "validate_jenkinsfile": "Jenkinsfile, declarative pipeline, lint, CI pipeline, stages, agent",
    "trigger_build": "run a Jenkins job, start a build",
    "build_log": "why did the build fail, console output",
}


@dataclass(frozen=True)
class ToolDef:
    server: str
    name: str
    description: str
    parameters: dict[str, Any]

    def index_text(self, hints: bool = True) -> str:
        args = ", ".join(self.parameters.get("properties", {}))
        hint = f" Use for: {TOOL_HINTS[self.name]}." if hints and self.name in TOOL_HINTS else ""
        return f"{self.server} tool {self.name}({args}): {self.description}{hint}"

    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }


def tool_defs(servers: list[MCPServer]) -> list[ToolDef]:
    async def collect() -> list[ToolDef]:
        out = []
        for s in servers:
            for t in await s.list_tools():
                out.append(ToolDef(s.name, t.name, t.description or "", dict(t.input_schema)))
        return out

    return asyncio.run(collect())


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_queries(self, texts: list[str]) -> list[list[float]]: ...


class OllamaEmbedder:
    """nomic-embed-text through Ollama; it expects task prefixes for documents and queries."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "nomic-embed-text",
        timeout_s: float = 60.0,
        max_chars: int = 6000,
    ) -> None:
        import httpx

        self._client = httpx.Client(base_url=base_url, timeout=timeout_s)
        self._model = model
        self._max = max_chars

    def _embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), 32):
            resp = self._client.post(
                "/api/embed", json={"model": self._model, "input": [t[: self._max] for t in texts[i : i + 32]]}
            )
            resp.raise_for_status()
            out.extend(resp.json()["embeddings"])
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([f"search_document: {t}" for t in texts])

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return self._embed([f"search_query: {t}" for t in texts])


def _cos(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)) or 1.0)


_SIGNAL = (
    "ALERT",
    "Warning",
    "Error",
    "FATAL",
    "ERROR",
    "WARN",
    "0/1",
    "<none>",
    "BackOff",
    "OOMKilled",
    "baseline",
    "image",
    "deployment/",
    "configmap",
)


def condense(request: str, max_lines: int = 14) -> str:
    """Keeps the lines of a long observation that carry the symptom (alerts, warnings, failing pods, empty
    endpoints, abnormal metrics, changes); short requests pass through unchanged."""
    lines = [ln for ln in request.splitlines() if ln.strip()]
    if len(lines) <= max_lines:
        return request
    keep = [lines[0]] + [ln for ln in lines[1:] if any(s in ln for s in _SIGNAL) and "INFO" not in ln]
    return "\n".join(keep[:max_lines])


class ToolSelector:
    def __init__(
        self,
        tools: list[ToolDef],
        embedder: Embedder,
        hints: bool = True,
        condense_query: bool = True,
    ) -> None:
        self.tools = tools
        self._embedder = embedder
        self._condense = condense_query
        self._vectors = embedder.embed_documents([t.index_text(hints) for t in tools])

    def embed_queries(self, queries: list[str]) -> list[list[float]]:
        return self._embedder.embed_queries([condense(q) if self._condense else q for q in queries])

    def rank(self, query_vector: list[float]) -> list[ToolDef]:
        scored = sorted(zip(self.tools, self._vectors, strict=True), key=lambda tv: -_cos(query_vector, tv[1]))
        return [t for t, _ in scored]

    def pick(self, query_vector: list[float], k: int, per_server: int = 0) -> list[ToolDef]:
        """Top-k overall, but first the best `per_server` tools of every server, so a request that needs logs,
        metrics and deploy history gets a candidate from each system."""
        ranked = self.rank(query_vector)
        chosen: list[ToolDef] = []
        if per_server:
            for server in dict.fromkeys(t.server for t in self.tools):
                chosen += [t for t in ranked if t.server == server][:per_server]
        chosen += [t for t in ranked if t not in chosen]
        return chosen[:k]

    def select(self, query: str, k: int, per_server: int = 1) -> list[ToolDef]:
        return self.pick(self.embed_queries([query])[0], k, per_server)
