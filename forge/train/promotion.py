"""Eval-gated promotion: the registered `candidate` becomes `champion` only if it scores at least as well as the
current champion (plus a margin) and above a floor on the gate split. Scores are stored as model-version tags, so
the champion is not re-evaluated when its gate score for the same dataset is known."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from forge.core.errors import TrackingError
from forge.core.logging import get_logger
from forge.tasks.base import Example, Task
from forge.train.tracking import AdapterRegistry

log = get_logger(__name__)


@dataclass(frozen=True)
class Decision:
    promote: bool
    reason: str


def decide(candidate: float, champion: float | None, min_delta: float, floor: float) -> Decision:
    if candidate < floor:
        return Decision(False, f"candidate {candidate:.4f} is below the floor {floor:.4f}")
    if champion is None:
        return Decision(True, f"no champion yet; candidate {candidate:.4f} clears the floor")
    if candidate >= champion + min_delta:
        return Decision(True, f"candidate {candidate:.4f} >= champion {champion:.4f} + {min_delta}")
    return Decision(False, f"candidate {candidate:.4f} < champion {champion:.4f} + {min_delta}")


class Scorer(Protocol):
    """Scores the adapter at `adapter_dir` on `examples` and returns the task metrics."""

    def __call__(self, adapter_dir: Path, examples: list[Example]) -> dict[str, float]: ...


@dataclass(frozen=True)
class PromotionReport:
    name: str
    candidate_version: int
    champion_version: int | None
    candidate_score: float
    champion_score: float | None
    decision: Decision
    gate: str


class PromotionService:
    def __init__(self, registry: AdapterRegistry, task: Task, scorer: Scorer, cache_dir: Path) -> None:
        self._registry = registry
        self._task = task
        self._scorer = scorer
        self._cache = cache_dir

    def promote(
        self,
        name: str,
        examples: list[Example],
        gate: str,
        min_delta: float = 0.0,
        floor: float = 0.0,
        dry_run: bool = False,
    ) -> PromotionReport:
        cand = self._registry.version_for_alias(name, "candidate")
        if cand is None:
            raise TrackingError(f"{name} has no 'candidate' alias")
        champ = self._registry.version_for_alias(name, "champion")
        metric_tag = f"gate.{gate}.{self._task.primary_metric}"
        cand_score = self._score(name, *cand, examples, metric_tag)
        champ_score = None
        if champ is not None:
            champ_score = cand_score if champ[0] == cand[0] else self._score(name, *champ, examples, metric_tag)
        decision = decide(cand_score, champ_score, min_delta, floor)
        if champ is not None and champ[0] == cand[0]:
            decision = Decision(False, "candidate is already the champion")
        if decision.promote and not dry_run:
            self._registry.set_alias(name, "champion", cand[0])
        log.info(
            "promotion",
            name=name,
            candidate=cand[0],
            champion=champ[0] if champ else None,
            promote=decision.promote,
            reason=decision.reason,
            dry_run=dry_run,
        )
        return PromotionReport(name, cand[0], champ[0] if champ else None, cand_score, champ_score, decision, gate)

    def _score(self, name: str, version: int, source: str, examples: list[Example], tag: str) -> float:
        cached = self._registry.version_tags(name, version).get(tag)
        if cached is not None:
            return float(cached)
        adapter = self._registry.download(source, self._cache / name / str(version))
        metrics = self._scorer(adapter, examples)
        score = metrics[self._task.primary_metric]
        self._registry.set_version_tags(name, version, {tag: f"{score:.6f}"})
        return score
