"""Client for the OpenAI-compatible inference backend. Hides how each backend selects an adapter."""

from __future__ import annotations

from typing import Any, Literal

import httpx

from forge.core.errors import UpstreamError
from forge.router.base import NONE_ADAPTER
from forge.serve.models.schemas import ChatMessage, Usage
from forge.serve.repositories.adapters import AdapterRepository


class InferenceBackend:
    def __init__(
        self,
        client: httpx.AsyncClient,
        backend: Literal["vllm", "llama-cpp"],
        base_model: str,
        adapters: AdapterRepository,
        extra_body: dict[str, Any] | None = None,
        model_prefix: str = "",
    ) -> None:
        self._client = client
        self._backend = backend
        self._base_model = base_model
        self._adapters = adapters
        self._extra = extra_body or {}
        self._prefix = model_prefix  # the gateway names vLLM's models forge-base, forge-<adapter>

    async def chat(self, messages: list[ChatMessage], adapter: str, max_tokens: int) -> tuple[str, Usage]:
        body: dict[str, Any] = {
            **self._extra,
            "messages": [m.model_dump() for m in messages],
            "max_tokens": max_tokens,
            "temperature": 0,
        }
        body.update(self._select(adapter))
        try:
            resp = await self._client.post("/chat/completions", json=body)
        except httpx.HTTPError as e:
            raise UpstreamError(f"backend unreachable: {e}") from e
        if resp.status_code >= 400:
            raise UpstreamError(f"backend returned {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        usage = data.get("usage") or {}
        return data["choices"][0]["message"]["content"] or "", Usage(
            prompt_tokens=usage.get("prompt_tokens", 0), completion_tokens=usage.get("completion_tokens", 0)
        )

    def _select(self, adapter: str) -> dict[str, Any]:
        if self._backend == "vllm":
            # vLLM exposes each LoRA as its own model name
            return {"model": self._prefix + (self._base_model if adapter == NONE_ADAPTER else adapter)}
        # llama-server loads all adapters at start and takes per-request scales by index; unlisted ones get 0
        scales = [{"id": i, "scale": 1.0 if name == adapter else 0.0} for i, name in enumerate(self._adapters.list())]
        return {"model": self._base_model, "lora": scales}
