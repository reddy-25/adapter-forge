"""Template-disjoint splits: every template belongs to exactly one split, so test formats are unseen in training."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass

from forge.core.errors import DatasetError
from forge.data.ledger.templates import Template


@dataclass(frozen=True)
class TemplateSplit:
    train: tuple[Template, ...]
    val: tuple[Template, ...]
    test: tuple[Template, ...]


def split_templates(
    templates: tuple[Template, ...], seed: int, val_frac: float = 0.15, test_frac: float = 0.2
) -> TemplateSplit:
    """Stratified by direction so each split has debits and credits."""
    if not 0 < val_frac < 1 or not 0 < test_frac < 1 or val_frac + test_frac >= 1:
        raise DatasetError(f"bad split fractions val={val_frac} test={test_frac}")
    ids = [t.id for t in templates]
    if len(ids) != len(set(ids)):
        raise DatasetError("template ids must be unique")
    groups: dict[str, list[Template]] = defaultdict(list)
    for t in sorted(templates, key=lambda t: t.id):
        groups[t.direction.value].append(t)
    rng = random.Random(seed)
    train: list[Template] = []
    val: list[Template] = []
    test: list[Template] = []
    for _, group in sorted(groups.items()):
        rng.shuffle(group)
        if len(group) < 3:
            raise DatasetError(f"need at least 3 templates per direction, got {len(group)}")
        n_test = max(1, round(len(group) * test_frac))
        n_val = max(1, round(len(group) * val_frac))
        test.extend(group[:n_test])
        val.extend(group[n_test : n_test + n_val])
        train.extend(group[n_test + n_val :])
    return TemplateSplit(tuple(train), tuple(val), tuple(test))
