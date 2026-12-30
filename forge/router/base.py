from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

NONE_ADAPTER = "none"


@dataclass(frozen=True)
class RouteDecision:
    adapter: str  # NONE_ADAPTER means "use the base model"
    confidence: float
    reason: str


class Router(Protocol):
    def route(self, text: str) -> RouteDecision: ...


class FallbackRouter:
    """Always answers `none`. Used until the trained router exists, so unnamed requests go to the base model."""

    def route(self, text: str) -> RouteDecision:
        return RouteDecision(adapter=NONE_ADAPTER, confidence=0.0, reason="no router configured")
