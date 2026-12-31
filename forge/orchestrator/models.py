from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class Outcome(StrEnum):
    RECOVERED = "recovered"
    NOT_RECOVERED = "not_recovered"  # fix applied, verification failed (rolled back where possible, escalated)
    LOW_CONFIDENCE = "low_confidence"  # diagnosis not trusted: reported, nothing changed
    NO_FIX = "no_fix"  # the fixer proposed no usable command
    BUDGET_EXHAUSTED = "budget_exhausted"
    ERROR = "error"  # model or tool failure after retries


@dataclass(frozen=True)
class Budget:
    max_tool_calls: int = 12
    max_tokens: int = 12_000  # prompt + completion over all model calls
    max_seconds: float = 180.0
    model_timeout_s: float = 60.0
    verify_timeout_s: float = 60.0
    max_commands: int = 4


@dataclass
class Step:
    name: str
    seconds: float
    detail: dict[str, object] = field(default_factory=dict)


@dataclass
class RunReport:
    outcome: Outcome
    alert: str
    root_cause: str | None = None
    fault_type: str | None = None
    evidence: list[str] = field(default_factory=list)
    summary: str = ""
    actions: list[str] = field(default_factory=list)
    action_results: list[str] = field(default_factory=list)
    rolled_back: list[str] = field(default_factory=list)
    escalation: str = ""
    recovered: bool = False
    tool_calls: int = 0
    tokens: int = 0
    seconds: float = 0.0
    steps: list[Step] = field(default_factory=list)
