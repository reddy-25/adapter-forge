from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class CompletionRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)
    adapter: str | None = Field(default=None, description="Adapter name; omit to let the router decide.")
    max_tokens: int = Field(default=256, ge=1, le=4096)


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0


class CompletionResponse(BaseModel):
    adapter: str
    routed: bool
    confidence: float | None = None
    reason: str = ""
    content: str
    usage: Usage


class AdapterInfo(BaseModel):
    name: str
