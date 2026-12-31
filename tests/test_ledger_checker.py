import json

import pytest

from forge.data.ledger.schema import LedgerLabel
from forge.evals.ledger_checker import parse_output, score

GOLD = LedgerLabel(
    amount=1234.5, direction="debit", merchant="SWIGGY", category="food", balance=None, date="2025-03-12"
)


def _pred(**override):
    return json.dumps({**GOLD.model_dump(mode="json"), **override})


def test_metrics_mix_of_exact_partial_and_invalid():
    preds = [
        _pred(),  # exact
        "```json\n" + _pred(merchant="swiggy ") + "\n```",  # fenced, merchant normalised → exact
        _pred(amount="1,234.50", category="shopping"),  # amount string ok, category wrong
        "Sure! here is the JSON",  # invalid
    ]
    sc = score(preds, [GOLD] * 4)
    assert sc.valid_json_rate == 0.75
    assert sc.exact_match_rate == 0.5
    assert sc.field_accuracy["amount"] == 0.75
    assert sc.field_accuracy["category"] == 0.5
    assert sc.field_accuracy["balance"] == 0.75


def test_null_gold_requires_null_prediction():
    assert score([_pred(balance=0)], [GOLD]).field_accuracy["balance"] == 0.0


@pytest.mark.parametrize("text", ["[1, 2]", "{'amount': 1}", ""])
def test_non_object_or_non_strict_json_is_invalid(text):
    assert parse_output(text) is None


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        score([], [GOLD])


def test_fence_cut_off_at_token_limit_still_parses():
    assert parse_output('```json\n{"a": 1}\n') == {"a": 1}
    assert parse_output('```json\n{"a": 1') is None
