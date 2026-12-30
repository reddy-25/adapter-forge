"""Which adapters the backend serves. Static for now; an MLflow `champion`-alias repository replaces it later."""

from __future__ import annotations

from typing import Protocol


class AdapterRepository(Protocol):
    def list(self) -> list[str]: ...
    def index_of(self, name: str) -> int | None: ...


class StaticAdapterRepository:
    """Order matters for llama-server, which addresses adapters by load index."""

    def __init__(self, names: list[str]) -> None:
        self._names = list(names)

    def list(self) -> list[str]:
        return list(self._names)

    def index_of(self, name: str) -> int | None:
        return self._names.index(name) if name in self._names else None
