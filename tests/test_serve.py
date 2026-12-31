import asyncio

import pytest
from opentelemetry.sdk.trace import TracerProvider

from forge.core.errors import UnknownAdapterError
from forge.router.base import RouteDecision
from forge.serve.models.schemas import ChatMessage, CompletionRequest, Usage
from forge.serve.repositories.adapters import StaticAdapterRepository
from forge.serve.repositories.registry import ServedAdapter, vllm_command
from forge.serve.services.completions import CompletionService


class FakeBackend:
    def __init__(self):
        self.calls = []

    async def chat(self, messages, adapter, max_tokens):
        self.calls.append(adapter)
        return "ok", Usage()


class FixedRouter:
    def route(self, text):
        return RouteDecision("promql", 0.9, "classifier")


def _service(backend):
    tracer = TracerProvider().get_tracer("t")
    return CompletionService(backend, StaticAdapterRepository(["promql", "ledger"]), FixedRouter(), tracer)


def test_router_picks_adapter_and_unknown_adapter_rejected():
    backend = FakeBackend()
    svc = _service(backend)
    msg = [ChatMessage(role="user", content="p99 latency of checkout?")]
    resp = asyncio.run(svc.complete(CompletionRequest(messages=msg)))
    assert resp.routed and resp.adapter == "promql" and backend.calls == ["promql"]
    with pytest.raises(UnknownAdapterError):
        asyncio.run(svc.complete(CompletionRequest(messages=msg, adapter="nope")))


def test_vllm_command_lists_each_champion():
    cmd = vllm_command("Qwen/Qwen3-1.7B", [ServedAdapter("ledger", 3, "/c/ledger/3/adapter")], port=8101)
    assert cmd[cmd.index("--lora-modules") + 1] == "ledger=/c/ledger/3/adapter"
    assert "8000" not in cmd


def test_backend_names_gateway_models_and_sends_key():
    import httpx

    from forge.serve.services.backend import InferenceBackend

    seen = []

    def handler(request):
        seen.append((request.headers["authorization"], httpx.Request.read(request)))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    async def go():
        async with httpx.AsyncClient(
            base_url="http://gw/v1", transport=httpx.MockTransport(handler), headers={"Authorization": "Bearer k"}
        ) as client:
            backend = InferenceBackend(client, "vllm", "base", StaticAdapterRepository(["promql"]), None, "forge-")
            await backend.chat([ChatMessage(role="user", content="q")], "promql", 8)
            await backend.chat([ChatMessage(role="user", content="q")], "none", 8)

    asyncio.run(go())
    assert [a for a, _ in seen] == ["Bearer k", "Bearer k"]
    assert [b'"model":"forge-promql"' in b for _, b in seen] == [True, False]
    assert b'"model":"forge-base"' in seen[1][1]
