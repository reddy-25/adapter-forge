"""Scores RCA reports against the injected fault: root-cause service top-1 / top-3, fault type, and evidence that
must be quoted verbatim from the bundle (a report citing invented lines does not count as correct)."""

from __future__ import annotations

from dataclasses import dataclass

from forge.evals.ledger_checker import parse_output


@dataclass(frozen=True)
class RcaResult:
    valid_json: bool
    top1: bool
    top3: bool
    fault_correct: bool
    evidence_valid: bool  # at least one evidence line and every line is in the bundle
    n_evidence: int

    @property
    def correct(self) -> bool:
        return self.top1 and self.fault_correct and self.evidence_valid


def _norm(s: str) -> str:
    return " ".join(s.split())


def score_one(prediction: str, bundle: str, root: str, fault: str) -> RcaResult:
    parsed = parse_output(prediction)
    if parsed is None:
        return RcaResult(False, False, False, False, False, 0)
    pred_root = str(parsed.get("root_cause_service", "")).strip().lower()
    suspects = parsed.get("suspects")
    ranked = [str(s).strip().lower() for s in suspects] if isinstance(suspects, list) else []
    if pred_root and (not ranked or ranked[0] != pred_root):
        ranked = [pred_root, *ranked]
    evidence = parsed.get("evidence")
    lines = [str(e) for e in evidence] if isinstance(evidence, list) else []
    haystack = {_norm(line) for line in bundle.splitlines()}
    norm_bundle = _norm(bundle)
    ev_ok = bool(lines) and all(
        _norm(e) in haystack or (len(_norm(e)) >= 25 and _norm(e) in norm_bundle) for e in lines
    )
    return RcaResult(
        True,
        pred_root == root,
        root in ranked[:3],
        str(parsed.get("fault_type", "")).strip() == fault,
        ev_ok,
        len(lines),
    )
