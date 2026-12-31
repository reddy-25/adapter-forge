"""JSON schemas for constrained decoding (vLLM `response_format`). They bound list lengths: on observations unlike
its training bundles, the rca adapter can loop on a repeated line until the token budget runs out, which leaves
unparseable JSON. The schema keeps the answer complete; the fields are the ones the adapters were trained to emit."""

from __future__ import annotations

from typing import Any

RCA_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "root_cause_service": {"type": "string"},
        "fault_type": {"type": "string"},
        "suspects": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
        "evidence": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
        "summary": {"type": "string"},
    },
    "required": ["root_cause_service", "fault_type", "suspects", "evidence", "summary"],
    "additionalProperties": False,
}

FIX_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string"},
        "fault": {"type": "string"},
        "commands": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 4},
    },
    "required": ["diagnosis", "fault", "commands"],
    "additionalProperties": False,
}


def structured(rca_adapter: str = "rca", fix_adapter: str = "k8s-fix") -> dict[str, dict[str, Any]]:
    return {rca_adapter: RCA_SCHEMA, fix_adapter: FIX_SCHEMA}
