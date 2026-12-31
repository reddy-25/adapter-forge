"""`promql`: question → PromQL, scored by execution on the seeded Prometheus."""

from __future__ import annotations

from pathlib import Path

from forge.data import store
from forge.evals.promql_checker import PromClient, score_one
from forge.tasks.base import Example, TaskScore, check_lengths


class PromqlTask:
    name = "promql"
    primary_metric = "execution_match_rate"
    max_new_tokens = 128

    def __init__(self, client: PromClient) -> None:
        self._client = client

    def load(self, root: Path, version: str, split: str) -> list[Example]:
        return store.read_split(root, self.name, version, split)

    def score(self, predictions: list[str], examples: list[Example]) -> TaskScore:
        check_lengths(predictions, examples)
        results = [
            score_one(self._client, p, e.target, float(e.meta["time"]))
            for p, e in zip(predictions, examples, strict=True)
        ]
        n = len(results)
        rows = [{"valid": r.valid, "match": r.match, "error": r.error} for r in results]
        return TaskScore(
            n=n,
            metrics={
                "valid_query_rate": sum(r.valid for r in results) / n,
                "execution_match_rate": sum(r.match for r in results) / n,
                "exact_string_rate": sum(p.strip() == e.target for p, e in zip(predictions, examples, strict=True)) / n,
            },
            rows=rows,
        )
