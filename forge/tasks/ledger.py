"""`ledger`: bank / UPI SMS → expense JSON."""

from __future__ import annotations

from pathlib import Path

from forge.data.ledger import dataset
from forge.data.ledger.prompt import prompt_messages, target_json
from forge.data.ledger.schema import LedgerLabel, LedgerSample
from forge.evals.ledger_checker import score as score_ledger
from forge.tasks.base import Example, TaskScore, check_lengths


def to_example(sample: LedgerSample) -> Example:
    return Example(
        id=sample.id,
        group=sample.template_id,
        messages=prompt_messages(sample.sms),
        target=target_json(sample.label),
        meta={"label": sample.label.model_dump(mode="json"), "bank": sample.bank},
    )


class LedgerTask:
    name = "ledger"
    primary_metric = "exact_match_rate"
    max_new_tokens = 128

    def load(self, root: Path, version: str, split: str) -> list[Example]:
        return [to_example(s) for s in dataset.read(root, version).splits[split]]

    def score(self, predictions: list[str], examples: list[Example]) -> TaskScore:
        check_lengths(predictions, examples)
        golds = [LedgerLabel.model_validate(e.meta["label"]) for e in examples]
        sc = score_ledger(predictions, golds)
        rows = [{"valid_json": r.valid_json, "exact": r.exact, "fields": r.fields} for r in sc.examples]
        return TaskScore(n=sc.n, metrics=sc.as_metrics(), rows=rows)
