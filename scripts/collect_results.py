"""Collects the eval summaries printed by the batch logs into evals/results/summary.jsonl (one line per eval run),
so the README tables can be traced to a command and its output."""

import json
from pathlib import Path

rows = []
for log in sorted(Path("outputs/logs").glob("*.log")):
    cmd = None
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("=== ") and "forge" in line:
            cmd = line.split(" ", 2)[2]
        elif line.startswith('{"task"') and '"predictions"' in line:
            d = json.loads(line)
            d.pop("predictions", None)
            rows.append({"log": log.name, "command": cmd, **d})
out = Path("evals/results/summary.jsonl")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("".join(json.dumps(r) + "\n" for r in rows))
print(f"{len(rows)} eval runs -> {out}")
