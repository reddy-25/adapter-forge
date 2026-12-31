"""`promql`: question → PromQL, scored by execution on the seeded Prometheus."""

from __future__ import annotations

import re
from pathlib import Path

from forge.data import store
from forge.evals.promql_checker import PromClient, score_one
from forge.tasks.base import Example, TaskScore, check_lengths

_FENCE = re.compile(r"```(?:promql)?\s*(.*?)```", re.S)


def extract_query(text: str) -> str:
    """The query from a model reply: inside a code fence if there is one, otherwise the first non-empty line, without
    surrounding backticks. Applied to every generator the same way; a backticked query is otherwise a PromQL string
    literal and never matches."""
    m = _FENCE.search(text)
    body = m.group(1) if m else text
    line = next((ln.strip() for ln in body.splitlines() if ln.strip()), "")
    return line.strip("`").strip()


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
        queries = [extract_query(p) for p in predictions]
        results = [
            score_one(self._client, q, e.target, float(e.meta["time"])) for q, e in zip(queries, examples, strict=True)
        ]
        n = len(results)
        rows = [{"valid": r.valid, "match": r.match, "error": r.error} for r in results]
        return TaskScore(
            n=n,
            metrics={
                "valid_query_rate": sum(r.valid for r in results) / n,
                "execution_match_rate": sum(r.match for r in results) / n,
                "exact_string_rate": sum(q == e.target for q, e in zip(queries, examples, strict=True)) / n,
            },
            rows=rows,
        )
