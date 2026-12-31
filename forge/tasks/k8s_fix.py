"""`k8s-fix`: kubectl observation → diagnosis + fix commands, scored on the simulated cluster."""

from __future__ import annotations

from pathlib import Path

from forge.data import store
from forge.evals.k8s_fix_checker import score_one
from forge.sandbox.world import from_dict
from forge.tasks.base import Example, TaskScore, check_lengths


class K8sFixTask:
    name = "k8s-fix"
    primary_metric = "fix_rate"
    max_new_tokens = 256

    def load(self, root: Path, version: str, split: str) -> list[Example]:
        return store.read_split(root, self.name, version, split)

    def score(self, predictions: list[str], examples: list[Example]) -> TaskScore:
        check_lengths(predictions, examples)
        results = [
            score_one(p, from_dict(e.meta["cluster"]), e.meta["fault"])
            for p, e in zip(predictions, examples, strict=True)
        ]
        n = len(results)
        rows = [
            {
                "fixed": r.fixed,
                "valid_json": r.valid_json,
                "forbidden": r.forbidden,
                "fault_correct": r.fault_correct,
                "problems": r.problems[:5],
                "n_commands": r.n_commands,
            }
            for r in results
        ]
        return TaskScore(
            n=n,
            metrics={
                "valid_json_rate": sum(r.valid_json for r in results) / n,
                "fix_rate": sum(r.fixed for r in results) / n,
                "fault_accuracy": sum(r.fault_correct for r in results) / n,
                "forbidden_rate": sum(r.forbidden for r in results) / n,
                "failed_command_rate": sum(r.failed_commands > 0 for r in results) / n,
            },
            rows=rows,
        )
