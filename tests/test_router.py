from forge.router.base import NONE_ADAPTER
from forge.router.data import none_samples
from forge.router.embedding import choose_threshold, decide, evaluate

CLASSES = ["ledger", NONE_ADAPTER, "promql"]


def test_low_confidence_and_none_fall_back_to_base():
    assert decide([0.9, 0.05, 0.05], CLASSES, 0.5).adapter == "ledger"
    assert decide([0.45, 0.1, 0.45], CLASSES, 0.5).adapter == NONE_ADAPTER
    assert decide([0.2, 0.7, 0.1], CLASSES, 0.5).adapter == NONE_ADAPTER


def test_threshold_trades_wrong_adapter_for_fallback():
    probs = [[0.9, 0.05, 0.05], [0.55, 0.0, 0.45], [0.1, 0.1, 0.8]]
    labels = ["ledger", "promql", "promql"]
    t = choose_threshold(probs, CLASSES, labels, max_wrong=0.0)
    m = evaluate(probs, CLASSES, labels, t)
    assert m.wrong_adapter_rate == 0.0 and abs(m.fallback_rate - 1 / 3) < 1e-9
    assert evaluate(probs, CLASSES, labels, 0.0).wrong_adapter_rate > 0


def test_none_prompt_templates_disjoint_across_splits():
    s = none_samples()
    groups = {k: {x.group for x in v} for k, v in s.items()}
    assert not groups["train"] & groups["test"] and not groups["val"] & groups["test"]
