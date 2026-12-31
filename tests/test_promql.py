import re

import pytest

from forge.data.promql.dataset import build, split_templates
from forge.evals.promql_checker import QueryOutcome, normalize, same, score_one


def test_scalar_equals_unlabeled_vector_and_label_order_ignored():
    scalar = normalize({"resultType": "scalar", "result": [0, "2.5"]})
    vec = normalize({"resultType": "vector", "result": [{"metric": {}, "value": [0, "2.5000000001"]}]})
    assert same(scalar, vec)
    a = normalize(
        {"resultType": "vector", "result": [{"metric": {"__name__": "x", "a": "1", "b": "2"}, "value": [0, "1"]}]}
    )
    b = normalize({"resultType": "vector", "result": [{"metric": {"b": "2", "a": "1"}, "value": [0, "1"]}]})
    assert same(a, b)
    assert not same(a, normalize({"resultType": "vector", "result": [{"metric": {"a": "1"}, "value": [0, "1"]}]}))


class FakeProm:
    def __init__(self, answers):
        self.answers = answers

    def query(self, expr, time):
        return self.answers.get(expr, QueryOutcome(False, {}, "parse error"))


def test_equivalent_query_passes_and_broken_query_is_invalid():
    res = {frozenset({("service", "a")}): 1.0}
    prom = FakeProm({"ref": QueryOutcome(True, res), "equivalent": QueryOutcome(True, dict(res))})
    assert score_one(prom, "```promql\nequivalent\n```", "ref", 0).match
    broken = score_one(prom, "sum(rate(", "ref", 0)
    assert not broken.valid and not broken.match


def test_splits_are_template_disjoint_and_references_fully_rendered():
    split = split_templates(7)
    assert not set(split["train"]) & set(split["test"]) and not set(split["val"]) & set(split["test"])
    _, splits = build(seed=7, n_train=50, n_val=10, n_test=20)
    for name, rows in splits.items():
        assert {r.group for r in rows} <= set(split[name])
        for r in rows:
            assert not re.search(r"\{[a-z]+\}", r.target), r.target  # no unfilled placeholder


@pytest.mark.parametrize("text", ["", "   "])
def test_empty_prediction_invalid(text):
    assert not score_one(FakeProm({"ref": QueryOutcome(True, {})}), text, "ref", 0).valid


def test_string_result_does_not_crash_scoring():
    assert normalize({"resultType": "string", "result": [0, "abc"]})


def test_extract_query_strips_fences_and_backticks():
    from forge.tasks.promql import extract_query

    assert extract_query("```promql\nsum(up)\n```") == "sum(up)"
    assert extract_query("`sum(up)`") == "sum(up)"
    assert extract_query("sum(up)\nexplanation") == "sum(up)"
