"""App factory. All wiring happens here; controllers read their dependencies from app.state."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.responses import FileResponse

from forge.core.container import Container, build_container
from forge.router.base import FallbackRouter, Router
from forge.serve.controllers.completions import router as completions_router
from forge.serve.repositories.adapters import StaticAdapterRepository
from forge.serve.services.backend import InferenceBackend
from forge.serve.services.completions import CompletionService


def build_router(container: Container) -> Router:
    s = container.settings
    if s.router_dir and (Path(s.router_dir) / "router.json").exists():
        from forge.router.embedding import EmbeddingRouter
        from forge.tools.selection import OllamaEmbedder

        return EmbeddingRouter.load(Path(s.router_dir), OllamaEmbedder(s.embed_base_url))
    return FallbackRouter()


def create_app(container: Container | None = None, router: Router | None = None) -> FastAPI:
    container = container or build_container()
    s = container.settings

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with httpx.AsyncClient(
            base_url=s.inference_base_url,
            timeout=s.inference_timeout_s,
            headers={"Authorization": f"Bearer {s.inference_key}"},
        ) as client:
            adapters = StaticAdapterRepository(s.serve_adapters)
            backend = InferenceBackend(
                client,
                s.inference_backend,
                s.inference_base_model,
                adapters,
                s.inference_extra_body,
                s.inference_model_prefix,
            )
            app.state.adapters = adapters
            app.state.completion_service = CompletionService(
                backend,
                adapters,
                router or build_router(container),
                container.tracer_provider.get_tracer("forge.serve"),
            )
            yield
        container.tracer_provider.shutdown()

    app = FastAPI(title="Adapter Forge", lifespan=lifespan)
    app.include_router(completions_router)

    static = Path(__file__).parent / "static"

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(static / "index.html")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app
