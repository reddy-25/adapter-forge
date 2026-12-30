"""Deterministic synthetic SMS generator. Same seed and template list → same samples."""

from __future__ import annotations

import random
import string
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal

from forge.data.ledger.schema import Category, LedgerLabel, LedgerSample
from forge.data.ledger.templates import AmountFmt, Kind, MerchantStyle, Template

_SHOPS: tuple[tuple[str, Category], ...] = (
    ("Swiggy", Category.FOOD),
    ("Zomato", Category.FOOD),
    ("Dominos Pizza", Category.FOOD),
    ("Chai Point", Category.FOOD),
    ("Udupi Sagar Hotel", Category.FOOD),
    ("Haldirams", Category.FOOD),
    ("BigBasket", Category.GROCERIES),
    ("Blinkit", Category.GROCERIES),
    ("Zepto", Category.GROCERIES),
    ("DMart", Category.GROCERIES),
    ("Sri Lakshmi Kirana Stores", Category.GROCERIES),
    ("Amazon", Category.SHOPPING),
    ("Flipkart", Category.SHOPPING),
    ("Myntra", Category.SHOPPING),
    ("Croma", Category.SHOPPING),
    ("Decathlon", Category.SHOPPING),
    ("Uber India", Category.TRANSPORT),
    ("Ola Cabs", Category.TRANSPORT),
    ("Rapido", Category.TRANSPORT),
    ("Namma Metro", Category.TRANSPORT),
    ("Indian Oil", Category.FUEL),
    ("HP Petrol Pump", Category.FUEL),
    ("Bharat Petroleum", Category.FUEL),
    ("BESCOM", Category.UTILITIES),
    ("Airtel Prepaid", Category.UTILITIES),
    ("Jio Recharge", Category.UTILITIES),
    ("ACT Fibernet", Category.UTILITIES),
    ("Tata Power", Category.UTILITIES),
    ("BookMyShow", Category.ENTERTAINMENT),
    ("PVR Cinemas", Category.ENTERTAINMENT),
    ("Netflix", Category.ENTERTAINMENT),
    ("Spotify India", Category.ENTERTAINMENT),
    ("Apollo Pharmacy", Category.HEALTH),
    ("MedPlus", Category.HEALTH),
    ("Practo", Category.HEALTH),
    ("IRCTC", Category.TRAVEL),
    ("MakeMyTrip", Category.TRAVEL),
    ("IndiGo Airlines", Category.TRAVEL),
    ("redBus", Category.TRAVEL),
)
_REFUNDERS: tuple[str, ...] = ("Amazon", "Flipkart", "Myntra", "IRCTC", "Swiggy", "MakeMyTrip", "Zomato")
# Fictional employers; any resemblance to a real company is accidental.
_EMPLOYERS: tuple[str, ...] = (
    "Nimbus Softlabs Pvt Ltd",
    "Kaveri Analytics LLP",
    "Bluepeak Systems Pvt Ltd",
    "Saffron Logistics Ltd",
    "Indus Byteworks Pvt Ltd",
    "Lotus Fintech Solutions",
)
_FIRST = (
    "Rahul",
    "Priya",
    "Arjun",
    "Sneha",
    "Vikram",
    "Ananya",
    "Karthik",
    "Divya",
    "Rohan",
    "Meera",
    "Suresh",
    "Lakshmi",
    "Aditya",
    "Kavya",
    "Manoj",
    "Pooja",
    "Naveen",
    "Ishita",
)
_LAST = (
    "Sharma",
    "Reddy",
    "Iyer",
    "Patel",
    "Nair",
    "Gupta",
    "Rao",
    "Singh",
    "Menon",
    "Das",
    "Kulkarni",
    "Joshi",
)
_UPI_HANDLES = ("ybl", "okaxis", "okhdfcbank", "okicici", "oksbi", "paytm", "ibl", "axl")

_AMOUNT_RANGES: dict[Kind, tuple[int, int]] = {
    Kind.SHOP: (20, 25_000),
    Kind.PERSON: (50, 50_000),
    Kind.SALARY: (25_000, 3_50_000),
    Kind.REFUND: (99, 15_000),
    Kind.ATM: (500, 20_000),
}


@dataclass(frozen=True)
class _Counterparty:
    display: str | None
    category: Category


def format_amount(value: Decimal, fmt: AmountFmt) -> str:
    q = value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if fmt is AmountFmt.PLAIN2:
        return f"{q:.2f}"
    if fmt is AmountFmt.INDIAN2:
        return _indian_grouping(q)
    if fmt is AmountFmt.TRIM:
        return f"{q:.0f}" if q == q.to_integral_value() else f"{q:.2f}"
    one = q.quantize(Decimal("0.1"))
    return f"{one:.1f}"


def _indian_grouping(q: Decimal) -> str:
    whole, frac = f"{q:.2f}".split(".")
    if len(whole) <= 3:
        return f"{whole}.{frac}"
    head, tail = whole[:-3], whole[-3:]
    groups: list[str] = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return f"{','.join(groups)},{tail}.{frac}"


class LedgerSmsGenerator:
    def __init__(self, seed: int, start: date = date(2024, 1, 1), end: date = date(2026, 12, 31)) -> None:
        self._rng = random.Random(seed)
        self._start = start
        self._days = (end - start).days

    def sample(self, template: Template, sample_id: str) -> LedgerSample:
        rng = self._rng
        amount = self._amount(template)
        when = self._start + timedelta(days=rng.randint(0, self._days))
        party = self._counterparty(template)
        balance = (
            Decimal(rng.randint(100, 5_00_000)) + Decimal(rng.randint(0, 99)) / 100 if template.has_balance else None
        )
        date_text = when.strftime(template.date_fmt)
        values = {
            "amt": format_amount(amount, template.amount_fmt),
            "date": date_text.upper() if template.date_upper else date_text,
            "acct4": f"{rng.randint(0, 9999):04d}",
            "merchant": party.display or "",
            "bal": format_amount(balance, template.amount_fmt) if balance is not None else "",
            "limit": format_amount(Decimal(rng.randint(5_000, 4_00_000)), template.amount_fmt),
            "ref": "".join(rng.choices(string.digits, k=12)),
            "time": f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}",
        }
        label = LedgerLabel(
            amount=float(Decimal(values["amt"].replace(",", ""))),
            direction=template.direction,
            merchant=party.display,
            category=party.category,
            balance=float(Decimal(values["bal"].replace(",", ""))) if balance is not None else None,
            date=when.isoformat(),
        )
        return LedgerSample(
            id=sample_id,
            template_id=template.id,
            bank=template.bank,
            sms=template.text.format(**values),
            label=label,
        )

    def _amount(self, template: Template) -> Decimal:
        lo, hi = _AMOUNT_RANGES[template.kind]
        whole = Decimal(self._rng.randint(lo, hi))
        if template.kind in (Kind.ATM, Kind.SALARY) or self._rng.random() < 0.5:
            return whole
        if template.amount_fmt is AmountFmt.ONE_DP:
            return whole + Decimal(self._rng.randint(1, 9)) / 10
        return whole + Decimal(self._rng.randint(1, 99)) / 100

    def _counterparty(self, template: Template) -> _Counterparty:
        rng = self._rng
        if template.kind is Kind.ATM:
            return _Counterparty(None, Category.ATM)
        if template.kind is Kind.SALARY:
            name, category = rng.choice(_EMPLOYERS), Category.SALARY
        elif template.kind is Kind.REFUND:
            name, category = rng.choice(_REFUNDERS), Category.REFUND
        elif template.kind is Kind.PERSON:
            name, category = f"{rng.choice(_FIRST)} {rng.choice(_LAST)}", Category.TRANSFER
        else:
            name, category = rng.choice(_SHOPS)
        return _Counterparty(self._style(name, template.merchant_style), category)

    def _style(self, name: str, style: MerchantStyle | None) -> str:
        if style is MerchantStyle.UPPER:
            return name.upper()
        if style is MerchantStyle.VPA:
            slug = "".join(ch for ch in name.lower() if ch.isalnum() or ch == " ").replace(" ", ".")
            suffix = str(self._rng.randint(1, 99)) if self._rng.random() < 0.4 else ""
            return f"{slug}{suffix}@{self._rng.choice(_UPI_HANDLES)}"
        return name
