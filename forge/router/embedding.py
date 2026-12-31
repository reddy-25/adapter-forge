"""Embedding + logistic-regression router with a confidence threshold. Below the threshold, or for class `none`,
requests go to the base model. The threshold is chosen on validation to keep wrong-adapter routing rare."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from forge.router.base import NONE_ADAPTER, RouteDecision
from forge.tools.selection import Embedder, condense


@dataclass(frozen=True)
class RouterMetrics:
    accuracy: float  # argmax class, no threshold
    routed_accuracy: float  # final decision (after threshold) matches the label
    wrong_adapter_rate: float  # sent to an adapter that is not the label
    fallback_rate: float  # adapter-labelled requests that fell back to the base model
    none_leak_rate: float  # `none` requests sent to an adapter
    per_class: dict[str, dict[str, float]]
    confusion: dict[str, dict[str, int]]


def decide(probs: list[float], classes: list[str], threshold: float) -> RouteDecision:
    best = max(range(len(classes)), key=lambda i: probs[i])
    label, p = classes[best], float(probs[best])
    if label == NONE_ADAPTER:
        return RouteDecision(NONE_ADAPTER, p, "classified as none")
    if p < threshold:
        return RouteDecision(NONE_ADAPTER, p, f"low confidence for {label} ({p:.2f} < {threshold:.2f})")
    return RouteDecision(label, p, "classifier")


def evaluate(probs: list[list[float]], classes: list[str], labels: list[str], threshold: float) -> RouterMetrics:
    n = len(labels)
    argmax = [classes[max(range(len(classes)), key=lambda i: p[i])] for p in probs]
    final = [decide(p, classes, threshold).adapter for p in probs]
    wrong = sum(f not in (NONE_ADAPTER, y) for f, y in zip(final, labels, strict=True))
    adapter_rows = [(f, y) for f, y in zip(final, labels, strict=True) if y != NONE_ADAPTER]
    none_rows = [f for f, y in zip(final, labels, strict=True) if y == NONE_ADAPTER]
    confusion = {y: {c: 0 for c in classes} for y in classes}
    for f, y in zip(final, labels, strict=True):
        confusion[y][f] += 1
    per_class = {}
    for c in classes:
        tp = confusion[c][c]
        pred = sum(confusion[y][c] for y in classes)
        actual = sum(confusion[c].values())
        per_class[c] = {
            "precision": tp / pred if pred else 0.0,
            "recall": tp / actual if actual else 0.0,
            "n": float(actual),
        }
    return RouterMetrics(
        accuracy=sum(a == y for a, y in zip(argmax, labels, strict=True)) / n,
        routed_accuracy=sum(f == y for f, y in zip(final, labels, strict=True)) / n,
        wrong_adapter_rate=wrong / n,
        fallback_rate=sum(f == NONE_ADAPTER for f, _ in adapter_rows) / max(1, len(adapter_rows)),
        none_leak_rate=sum(f != NONE_ADAPTER for f in none_rows) / max(1, len(none_rows)),
        per_class=per_class,
        confusion=confusion,
    )


def choose_threshold(probs: list[list[float]], classes: list[str], labels: list[str], max_wrong: float = 0.01) -> float:
    """Lowest threshold whose wrong-adapter rate on validation is at most `max_wrong` (lowest = fewest fallbacks)."""
    for t in [i / 100 for i in range(0, 100, 5)]:
        if evaluate(probs, classes, labels, t).wrong_adapter_rate <= max_wrong:
            return t
    return 0.95


class EmbeddingRouter:
    def __init__(self, embedder: Embedder, classifier: Any, classes: list[str], threshold: float) -> None:
        self._embedder = embedder
        self._clf = classifier
        self.classes = classes
        self.threshold = threshold

    def probabilities(self, texts: list[str]) -> list[list[float]]:
        vecs = self._embedder.embed_queries([condense(t) for t in texts])
        return [list(map(float, row)) for row in self._clf.predict_proba(vecs)]

    def route(self, text: str) -> RouteDecision:
        return decide(self.probabilities([text])[0], self.classes, self.threshold)

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        (path / "classifier.pkl").write_bytes(pickle.dumps(self._clf))
        (path / "router.json").write_text(json.dumps({"classes": self.classes, "threshold": self.threshold}), "utf-8")

    @classmethod
    def load(cls, path: Path, embedder: Embedder) -> EmbeddingRouter:
        meta = json.loads((path / "router.json").read_text("utf-8"))
        clf = pickle.loads((path / "classifier.pkl").read_bytes())  # our own artifact, written by save()
        return cls(embedder, clf, meta["classes"], meta["threshold"])


def train(embedder: Embedder, texts: list[str], labels: list[str], seed: int = 0) -> tuple[Any, list[str]]:
    from sklearn.linear_model import LogisticRegression

    vecs = embedder.embed_queries([condense(t) for t in texts])
    clf = LogisticRegression(max_iter=2000, C=4.0, random_state=seed)
    clf.fit(vecs, labels)
    return clf, [str(c) for c in clf.classes_]
