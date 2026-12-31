"""`rca`: incident bundle → root-cause report, scored against the injected fault."""

from __future__ import annotations

from pathlib import Path

from forge.data import store
from forge.evals.rca_checker import score_one
from forge.tasks.base import Example, TaskScore, check_lengths


class RcaTask:
    name = "rca"
    primary_metric = "correct_rate"
    max_new_tokens = 320

    def load(self, root: Path, version: str, split: str) -> list[Example]:
        return store.read_split(root, self.name, version, split)

    def score(self, predictions: list[str], examples: list[Example]) -> TaskScore:
        check_lengths(predictions, examples)
        rs = [
            score_one(p, e.messages[-1]["content"], e.meta["root"], e.meta["fault"])
            for p, e in zip(predictions, examples, strict=True)
        ]
        n = len(rs)
        rows = [
            {
                "correct": r.correct,
                "valid_json": r.valid_json,
                "top1": r.top1,
                "top3": r.top3,
                "fault_correct": r.fault_correct,
                "evidence_valid": r.evidence_valid,
            }
            for r in rs
        ]
        return TaskScore(
            n=n,
            metrics={
                "valid_json_rate": sum(r.valid_json for r in rs) / n,
                "top1_rate": sum(r.top1 for r in rs) / n,
                "top3_rate": sum(r.top3 for r in rs) / n,
                "fault_accuracy": sum(r.fault_correct for r in rs) / n,
                "evidence_valid_rate": sum(r.evidence_valid for r in rs) / n,
                "correct_rate": sum(r.correct for r in rs) / n,
            },
            rows=rows,
        )
