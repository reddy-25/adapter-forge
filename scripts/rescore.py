"""Re-scores saved prediction files with the current task scorer (no regeneration), e.g. after an output-cleanup
change. Usage: rescore.py <task> <predictions.jsonl>... ; prints the new summary and rewrites the rows."""

import json
import sys
from pathlib import Path

from forge.core.config import Settings
from forge.tasks.registry import build_task

settings = Settings()
task = build_task(sys.argv[1], settings)
for f in sys.argv[2:]:
    path = Path(f)
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    by_id = {e.id: e for e in task.load(Path("data"), "v1", "test")}
    examples = [by_id[r["id"]] for r in rows]
    sc = task.score([r["prediction"] for r in rows], examples)
    new = [{**r, **row} for r, row in zip(rows, sc.rows, strict=True)]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new), "utf-8")
    line = json.dumps({"file": f, "n": sc.n, **{k: round(v, 4) for k, v in sc.metrics.items()}})
    print(line)
    with Path("evals/results/rescored.jsonl").open("a") as out:
        out.write(line + "\n")
