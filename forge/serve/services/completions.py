from __future__ import annotations

from opentelemetry import trace

from forge.core.errors import UnknownAdapterError
from forge.router.base import NONE_ADAPTER, Router
from forge.serve.models.schemas import CompletionRequest, CompletionResponse
from forge.serve.repositories.adapters import AdapterRepository
from forge.serve.services.backend import InferenceBackend


class CompletionService:
    def __init__(
        self, backend: InferenceBackend, adapters: AdapterRepository, router: Router, tracer: trace.Tracer
    ) -> None:
        self._backend = backend
        self._adapters = adapters
        self._router = router
        self._tracer = tracer

    async def complete(self, req: CompletionRequest) -> CompletionResponse:
        with self._tracer.start_as_current_span("completion") as span:
            routed = req.adapter is None
            confidence: float | None = None
            reason = "named by the caller"
            if req.adapter is None:
                decision = self._router.route(req.messages[-1].content)
                adapter = decision.adapter
                confidence, reason = decision.confidence, decision.reason
                span.set_attributes(
                    {"forge.router.confidence": decision.confidence, "forge.router.reason": decision.reason}
                )
            else:
                adapter = req.adapter
            if adapter != NONE_ADAPTER and self._adapters.index_of(adapter) is None:
                raise UnknownAdapterError(f"unknown adapter '{adapter}'")
            span.set_attributes({"forge.adapter": adapter, "forge.routed": routed})
            content, usage = await self._backend.chat(req.messages, adapter, req.max_tokens)
            span.set_attributes(
                {
                    "gen_ai.usage.input_tokens": usage.prompt_tokens,
                    "gen_ai.usage.output_tokens": usage.completion_tokens,
                }
            )
            return CompletionResponse(
                adapter=adapter, routed=routed, confidence=confidence, reason=reason, content=content, usage=usage
            )
