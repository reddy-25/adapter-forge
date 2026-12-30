import re
from datetime import date

import pytest

from forge.data.ledger.generator import LedgerSmsGenerator, format_amount
from forge.data.ledger.schema import Category
from forge.data.ledger.templates import TEMPLATES, AmountFmt

_NUM = re.compile(r"\d+(?:\.\d+)?")
_DATE_FORMATS = (
    "%d/%m/%y",
    "%d-%m-%y",
    "%Y-%m-%d",
    "%d-%b-%y",
    "%d%b%y",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%d-%b-%Y",
    "%Y:%m:%d",
    "%d %b %Y",
)


def _numbers(text: str) -> set[float]:
    return {float(n) for n in _NUM.findall(text.replace(",", ""))}


@pytest.mark.parametrize("template", TEMPLATES, ids=lambda t: t.id)
def test_labels_match_rendered_text(template):
    gen = LedgerSmsGenerator(seed=3)
    for i in range(25):
        s = gen.sample(template, f"t{i}")
        label, text = s.label, s.sms
        assert label.amount in _numbers(text)
        if template.has_balance:
            assert label.balance in _numbers(text)
        else:
            assert label.balance is None
        if label.merchant is None:
            assert label.category is Category.ATM
        else:
            assert label.merchant in text
        d = date.fromisoformat(label.date)
        assert any(d.strftime(f).lower() in text.lower() for f in _DATE_FORMATS)
        assert label.direction is template.direction


def test_generator_is_deterministic():
    a = LedgerSmsGenerator(seed=11).sample(TEMPLATES[0], "x")
    b = LedgerSmsGenerator(seed=11).sample(TEMPLATES[0], "x")
    assert a == b


@pytest.mark.parametrize(
    ("raw", "fmt", "expected"),
    [
        ("1234567.5", AmountFmt.INDIAN2, "12,34,567.50"),
        ("999", AmountFmt.INDIAN2, "999.00"),
        ("100000", AmountFmt.INDIAN2, "1,00,000.00"),
        ("250", AmountFmt.TRIM, "250"),
        ("250.4", AmountFmt.TRIM, "250.40"),
        ("10421.3", AmountFmt.ONE_DP, "10421.3"),
    ],
)
def test_amount_formats(raw, fmt, expected):
    from decimal import Decimal

    assert format_amount(Decimal(raw), fmt) == expected
