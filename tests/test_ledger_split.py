import pytest

from forge.core.errors import DatasetError
from forge.data.ledger.dataset import DatasetSpec, build
from forge.data.ledger.split import split_templates
from forge.data.ledger.templates import TEMPLATES


def test_split_is_template_disjoint_and_covers_all():
    s = split_templates(TEMPLATES, seed=7)
    train, val, test = ({t.id for t in part} for part in (s.train, s.val, s.test))
    assert not (train & val) and not (train & test) and not (val & test)
    assert train | val | test == {t.id for t in TEMPLATES}
    for part in (s.val, s.test):
        assert {t.direction for t in part} == {"debit", "credit"}


def test_built_dataset_keeps_test_formats_unseen():
    ds = build(DatasetSpec(version="t", n_train=200, n_val=40, n_test=60))
    train_templates = {s.template_id for s in ds.splits["train"]}
    assert train_templates.isdisjoint({s.template_id for s in ds.splits["test"]})
    assert train_templates.isdisjoint({s.template_id for s in ds.splits["val"]})


def test_bad_fractions_rejected():
    with pytest.raises(DatasetError):
        split_templates(TEMPLATES, seed=1, val_frac=0.5, test_frac=0.5)
