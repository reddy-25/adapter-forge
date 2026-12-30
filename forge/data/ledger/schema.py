from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class Direction(StrEnum):
    DEBIT = "debit"
    CREDIT = "credit"


class Category(StrEnum):
    FOOD = "food"
    GROCERIES = "groceries"
    SHOPPING = "shopping"
    TRANSPORT = "transport"
    FUEL = "fuel"
    UTILITIES = "utilities"
    ENTERTAINMENT = "entertainment"
    HEALTH = "health"
    TRAVEL = "travel"
    SALARY = "salary"
    TRANSFER = "transfer"
    REFUND = "refund"
    ATM = "atm"
    OTHER = "other"


class LedgerLabel(BaseModel):
    """Target JSON. `merchant` is the counterparty as written in the SMS (name or VPA); `balance` is the account
    balance only, never a credit-card available limit."""

    amount: float = Field(gt=0)
    direction: Direction
    merchant: str | None
    category: Category
    balance: float | None
    date: str  # ISO YYYY-MM-DD


class LedgerSample(BaseModel):
    id: str
    template_id: str
    bank: str
    sms: str
    label: LedgerLabel


LABEL_FIELDS: tuple[str, ...] = tuple(LedgerLabel.model_fields)
