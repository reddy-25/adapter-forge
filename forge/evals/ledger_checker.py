"""Scores model outputs for the ledger adapter: valid-JSON rate, field-level accuracy and exact-match rate."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from forge.data.ledger.schema import LABEL_FIELDS, LedgerLabel

_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*(?:```)?$", re.DOTALL)  # closing fence may be cut off at the token limit
_AMOUNT_TOLERANCE = 0.005


@dataclass(frozen=True)
class ExampleResult:
    valid_json: bool
    fields: dict[str, bool]

    @property
    def exact(self) -> bool:
        return self.valid_json and all(self.fields.values())


@dataclass(frozen=True)
class LedgerScore:
    n: int
    valid_json_rate: float
    exact_match_rate: float
    field_accuracy: dict[str, float]
    examples: list[ExampleResult] = field(repr=False)

    @property
    def mean_field_accuracy(self) -> float:
        return sum(self.field_accuracy.values()) / len(self.field_accuracy)

    def as_metrics(self, prefix: str = "") -> dict[str, float]:
        out = {
            f"{prefix}valid_json_rate": self.valid_json_rate,
            f"{prefix}exact_match_rate": self.exact_match_rate,
            f"{prefix}mean_field_accuracy": self.mean_field_accuracy,
        }
        out.update({f"{prefix}acc_{k}": v for k, v in self.field_accuracy.items()})
        return out


def parse_output(text: str) -> dict[str, Any] | None:
    """Strict JSON after trimming whitespace and one optional markdown fence; anything else counts as invalid."""
    stripped = text.strip()
    m = _FENCE.match(stripped)
    if m:
        stripped = m.group(1)
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def score_one(prediction: str, gold: LedgerLabel) -> ExampleResult:
    parsed = parse_output(prediction)
    if parsed is None:
        return ExampleResult(valid_json=False, fields=dict.fromkeys(LABEL_FIELDS, False))
    g = gold.model_dump(mode="json")
    return ExampleResult(valid_json=True, fields={k: _field_ok(k, parsed.get(k), g[k]) for k in LABEL_FIELDS})


def score(predictions: list[str], golds: list[LedgerLabel]) -> LedgerScore:
    if len(predictions) != len(golds):
        raise ValueError(f"{len(predictions)} predictions for {len(golds)} labels")
    if not golds:
        raise ValueError("nothing to score")
    results = [score_one(p, g) for p, g in zip(predictions, golds, strict=True)]
    n = len(results)
    return LedgerScore(
        n=n,
        valid_json_rate=sum(r.valid_json for r in results) / n,
        exact_match_rate=sum(r.exact for r in results) / n,
        field_accuracy={k: sum(r.fields[k] for r in results) / n for k in LABEL_FIELDS},
        examples=results,
    )


def _field_ok(name: str, pred: Any, gold: Any) -> bool:
    if gold is None:
        return pred is None
    if name in ("amount", "balance"):
        num = _as_number(pred)
        return num is not None and abs(num - float(gold)) < _AMOUNT_TOLERANCE
    if name == "merchant":
        return isinstance(pred, str) and _norm(pred) == _norm(gold)
    return isinstance(pred, str) and pred.strip().lower() == str(gold).lower()


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.replace(",", "").strip())
        except ValueError:
            return None
    return None


def _norm(s: str) -> str:
    return " ".join(s.lower().split())
