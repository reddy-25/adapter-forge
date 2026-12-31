"""Error analysis over a predictions file written by the eval runner: pass rate per group (template / scenario)
and, for dict-valued checks (`fields`, `constructs`), accuracy of each key per group."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

PASS_KEYS = ("exact", "match", "passed", "correct")


def load_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line]


def breakdown(rows: list[dict[str, Any]]) -> dict[str, Any]:
    pass_key = next((k for k in PASS_KEYS if rows and k in rows[0]), None)
    dict_key = next((k for k in ("fields", "constructs") if rows and isinstance(rows[0].get(k), dict)), None)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    out: dict[str, Any] = {}
    for g, rs in sorted(groups.items()):
        entry: dict[str, Any] = {"n": len(rs)}
        if pass_key:
            entry["pass_rate"] = sum(bool(r[pass_key]) for r in rs) / len(rs)
        if dict_key:
            keys = sorted({k for r in rs for k in r[dict_key]})
            entry[dict_key] = {
                k: sum(bool(r[dict_key].get(k)) for r in rs if k in r[dict_key])
                / max(1, sum(k in r[dict_key] for r in rs))
                for k in keys
            }
        out[g] = entry
    return out


def markdown(table: dict[str, Any]) -> str:
    first: dict[str, Any] = next(iter(table.values()), {})
    dict_key = "fields" if "fields" in first else "constructs" if "constructs" in first else None
    keys = sorted({k for e in table.values() for k in e.get(dict_key, {})}) if dict_key else []
    head = ["group", "n", "pass", *keys]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for g, e in table.items():
        cells = [g, str(e["n"]), f"{e.get('pass_rate', float('nan')):.2f}"]
        cells += [f"{e[dict_key][k]:.2f}" if dict_key and k in e[dict_key] else "" for k in keys]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
