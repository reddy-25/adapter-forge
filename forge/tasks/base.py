"""Task interface shared by every adapter."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field

Messages = list[dict[str, str]]


class Example(BaseModel):
    """One prompt with its reference answer. `group` is the template or scenario the split was made on."""

    id: str
    group: str
    messages: list[dict[str, str]] = Field(min_length=1)
    target: str
    meta: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True)
class TaskScore:
    """Aggregate metrics plus one row per example (pass/fail flags and details) for error analysis."""

    n: int
    metrics: dict[str, float]
    rows: list[dict[str, Any]] = field(repr=False)


class Task(Protocol):
    name: str
    primary_metric: str  # the metric sweeps optimize and promotion gates on
    max_new_tokens: int

    def load(self, root: Path, version: str, split: str) -> list[Example]: ...

    def score(self, predictions: list[str], examples: list[Example]) -> TaskScore: ...


def to_prompt_completion(example: Example) -> dict[str, Any]:
    """TRL conversational prompt/completion row; TRL computes the loss on the completion tokens only."""
    return {"prompt": example.messages, "completion": [{"role": "assistant", "content": example.target}]}


def check_lengths(predictions: list[str], examples: list[Example]) -> None:
    if len(predictions) != len(examples):
        raise ValueError(f"{len(predictions)} predictions for {len(examples)} examples")
    if not examples:
        raise ValueError("nothing to score")
