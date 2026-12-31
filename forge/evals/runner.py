"""Runs a generator over a task split, scores it, writes per-example predictions and logs to MLflow."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from forge.core.logging import get_logger
from forge.evals.generation import Generator
from forge.tasks.base import Example, Task, TaskScore
from forge.train.tracking import Tracker

log = get_logger(__name__)


@dataclass(frozen=True)
class EvalReport:
    task: str
    generator: str
    split: str
    score: TaskScore
    tokens_per_s: float
    seconds: float
    predictions_path: Path | None
    served_by: dict[str, int] = field(default_factory=dict)

    def summary(self) -> dict[str, object]:
        return {
            "task": self.task,
            "generator": self.generator,
            "split": self.split,
            "n": self.score.n,
            "gen_tokens_per_s": round(self.tokens_per_s, 1),
            "seconds": round(self.seconds, 1),
            **{k: round(v, 4) for k, v in self.score.metrics.items()},
            **({"served_by": self.served_by} if self.served_by else {}),
        }


class EvalRunner:
    def __init__(
        self, task: Task, generator: Generator, tracker: Tracker | None = None, out_dir: Path | None = None
    ) -> None:
        self._task = task
        self._gen = generator
        self._tracker = tracker
        self._out_dir = out_dir

    def run(self, examples: list[Example], split: str = "test", label: str | None = None) -> EvalReport:
        result = self._gen.generate([e.messages for e in examples])
        sc = self._task.score(result.texts, examples)
        served = result.served_by or [""] * len(examples)
        rows = [
            {"id": e.id, "group": e.group, "prediction": text, "target": e.target, **row}
            | ({"served_by": by} if by else {})
            for e, text, row, by in zip(examples, result.texts, sc.rows, served, strict=True)
        ]
        name = label or _slug(self._gen.name)
        path = self._write(rows, split, name)
        report = EvalReport(
            task=self._task.name,
            generator=self._gen.name,
            split=split,
            score=sc,
            tokens_per_s=result.new_tokens / result.seconds if result.seconds else 0.0,
            seconds=result.seconds,
            predictions_path=path,
            served_by=dict(Counter(b for b in served if b)),
        )
        log.info("eval_done", task=self._task.name, generator=self._gen.name, split=split, n=sc.n, **sc.metrics)
        if self._tracker is not None:
            with self._tracker.run(f"eval-{self._task.name}-{split}-{name}", tags={"kind": "eval"}):
                self._tracker.log_params(
                    {"task": self._task.name, "generator": self._gen.name, "split": split, "n": sc.n}
                )
                self._tracker.log_metrics(
                    {**sc.metrics, "gen_tokens_per_s": report.tokens_per_s, "eval_seconds": report.seconds}
                )
                self._tracker.log_dict({"rows": rows}, f"eval/{split}_predictions.json")
        return report

    def _write(self, rows: list[dict[str, object]], split: str, name: str) -> Path | None:
        if self._out_dir is None:
            return None
        self._out_dir.mkdir(parents=True, exist_ok=True)
        path = self._out_dir / f"{self._task.name}-{split}-{name}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
        return path


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
