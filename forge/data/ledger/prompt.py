"""Chat formatting shared by training, evaluation and serving, so all three see the same prompt."""

from __future__ import annotations

import json
from typing import Any

from forge.data.ledger.schema import Category, LedgerLabel

SYSTEM_PROMPT = (
    "Extract the transaction from the bank or UPI SMS. Reply with only a JSON object with these keys: "
    '"amount" (number), "direction" ("debit" when money is spent or leaves the account, including purchases on a credit '
    'card; "credit" when money comes in), "merchant" (counterparty exactly as written in the SMS, '
    'or null), "category" (one of: ' + ", ".join(c.value for c in Category) + '), "balance" (account balance '
    'as a number, or null; a credit card limit is not a balance), "date" (YYYY-MM-DD).'
)


def prompt_messages(sms: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": sms}]


def target_json(label: LedgerLabel) -> str:
    return json.dumps(label.model_dump(mode="json"), ensure_ascii=False)


def to_prompt_completion(sms: str, label: LedgerLabel) -> dict[str, Any]:
    """TRL conversational prompt/completion row; TRL then computes loss on the completion tokens only."""
    return {
        "prompt": prompt_messages(sms),
        "completion": [{"role": "assistant", "content": target_json(label)}],
    }
