"""Scores PromQL by execution: the predicted and reference queries run on the seeded Prometheus at the same instant
and must return the same series with the same values. Different but equivalent queries therefore pass."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Protocol

from forge.core.errors import UpstreamError

_FENCE = re.compile(r"^```(?:promql)?\s*(.*?)\s*```$", re.DOTALL)
_REL_TOL = 1e-6

Result = dict[frozenset[tuple[str, str]], float]


@dataclass(frozen=True)
class QueryOutcome:
    ok: bool
    result: Result
    error: str | None = None


class PromClient(Protocol):
    def query(self, expr: str, time: float) -> QueryOutcome: ...


class HttpPromClient:
    def __init__(self, base_url: str, timeout_s: float = 10.0) -> None:
        import httpx

        self._client = httpx.Client(base_url=base_url, timeout=timeout_s)

    def query(self, expr: str, time: float) -> QueryOutcome:
        import httpx

        try:
            resp = self._client.get("/api/v1/query", params={"query": expr, "time": time})
        except httpx.HTTPError as e:
            raise UpstreamError(f"prometheus unreachable: {e}") from e
        data: dict[str, Any] = resp.json()
        if data.get("status") != "success":
            return QueryOutcome(False, {}, str(data.get("error", resp.status_code)))
        try:
            return QueryOutcome(True, normalize(data["data"]))
        except (KeyError, TypeError, ValueError) as e:
            return QueryOutcome(False, {}, f"unexpected result shape: {e}")


def normalize(data: dict[str, Any]) -> Result:
    """Vector → {labels without __name__: value}; scalar → {(): value}. Matrices are not expected for instant
    queries and count as one key per series using the last value."""
    rtype = data["resultType"]
    if rtype in ("scalar", "string"):
        try:
            return {frozenset(): float(data["result"][1])}
        except (TypeError, ValueError, IndexError):
            return {frozenset(): math.nan}
    out: Result = {}
    for item in data["result"]:
        labels = frozenset((k, v) for k, v in item["metric"].items() if k != "__name__")
        value = item["value"][1] if rtype == "vector" else item["values"][-1][1]
        out[labels] = float(value)
    return out


def same(pred: Result, ref: Result) -> bool:
    # a single unlabeled sample equals a scalar or a 1-element vector without labels
    if set(pred) != set(ref):
        return False
    return all(_close(pred[k], ref[k]) for k in ref)


def _close(a: float, b: float) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return math.isclose(a, b, rel_tol=_REL_TOL, abs_tol=1e-9)


def extract_query(text: str) -> str:
    """The model should reply with the bare query; tolerate one code fence and surrounding whitespace."""
    stripped = text.strip()
    m = _FENCE.match(stripped)
    if m:
        stripped = m.group(1).strip()
    return stripped


@dataclass(frozen=True)
class PromqlResult:
    valid: bool  # the predicted query parsed and executed
    match: bool  # same result as the reference
    error: str | None


def score_one(client: PromClient, prediction: str, reference: str, time: float) -> PromqlResult:
    expr = extract_query(prediction)
    if not expr:
        return PromqlResult(False, False, "empty")
    ref = client.query(reference, time)
    if not ref.ok:
        raise ValueError(f"reference query failed: {reference}: {ref.error}")
    got = client.query(expr, time)
    if not got.ok:
        return PromqlResult(False, False, got.error)
    return PromqlResult(True, same(got.result, ref.result), None)
