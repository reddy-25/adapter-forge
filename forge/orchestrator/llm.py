"""Model client for the orchestrator: one OpenAI-compatible server (vLLM) holding every adapter; the adapter is the
`model` field. Timeouts on every call; model calls are not retried blindly (only transport errors, once)."""

from __future__ import annotations

import re
from typing import Any, Protocol

import httpx

from forge.core.errors import UpstreamError

Messages = list[dict[str, str]]
_THINK = re.compile(r"^\s*<think>.*?</think>\s*", re.S)


class ChatModel(Protocol):
    def chat(self, adapter: str, messages: Messages, max_tokens: int, timeout_s: float) -> tuple[str, int]: ...


class OpenAICompatChat:
    def __init__(
        self,
        base_url: str,
        extra_body: dict[str, Any] | None = None,
        schemas: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        """`schemas`: adapter → JSON schema sent as `response_format` (constrained decoding) for that adapter."""
        self._client = httpx.Client(base_url=base_url)
        self._extra = extra_body or {}
        self._schemas = schemas or {}

    def chat(self, adapter: str, messages: Messages, max_tokens: int, timeout_s: float) -> tuple[str, int]:
        body = {**self._extra, "model": adapter, "messages": messages, "max_tokens": max_tokens, "temperature": 0}
        if adapter in self._schemas:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": adapter, "schema": self._schemas[adapter]},
            }
        for attempt in range(2):
            try:
                resp = self._client.post("/chat/completions", json=body, timeout=timeout_s)
                break
            except httpx.TransportError as e:
                if attempt:
                    raise UpstreamError(f"model server unreachable: {e}") from e
        if resp.status_code >= 400:
            raise UpstreamError(f"model server returned {resp.status_code}: {resp.text[:200]}")
        data = resp.json()
        usage = data.get("usage") or {}
        text = _THINK.sub("", data["choices"][0]["message"]["content"] or "")
        return text, int(usage.get("total_tokens", 0))
