from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request

from forge.core.errors import UnknownAdapterError, UpstreamError
from forge.serve.models.schemas import AdapterInfo, CompletionRequest, CompletionResponse
from forge.serve.repositories.adapters import AdapterRepository
from forge.serve.services.completions import CompletionService

router = APIRouter(prefix="/v1")


def get_service(request: Request) -> CompletionService:
    service: CompletionService = request.app.state.completion_service
    return service


def get_adapters(request: Request) -> AdapterRepository:
    repo: AdapterRepository = request.app.state.adapters
    return repo


@router.post("/completions", response_model=CompletionResponse)
async def complete(
    body: CompletionRequest, service: Annotated[CompletionService, Depends(get_service)]
) -> CompletionResponse:
    try:
        return await service.complete(body)
    except UnknownAdapterError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except UpstreamError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@router.get("/adapters", response_model=list[AdapterInfo])
async def list_adapters(adapters: Annotated[AdapterRepository, Depends(get_adapters)]) -> list[AdapterInfo]:
    return [AdapterInfo(name=n) for n in adapters.list()]
