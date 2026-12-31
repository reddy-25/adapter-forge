"""Sends held-out router test prompts through the forge API (router → vLLM) and checks the adapter that answered,
plus the time the router adds (embedding + classifier) per request."""

import json
import statistics
import time
from pathlib import Path

import httpx

from forge.core.config import Settings
from forge.router import data
from forge.router.embedding import EmbeddingRouter
from forge.tools.selection import OllamaEmbedder

samples = data.build(Path("data"), "v1", Settings(), {"test": 12})["test"]
router = EmbeddingRouter.load(Path("outputs/router"), OllamaEmbedder())
t_route = []
for s in samples:
    t0 = time.perf_counter()
    router.route(s.text)
    t_route.append(time.perf_counter() - t0)
rows = []
with httpx.Client(base_url="http://127.0.0.1:8102", timeout=300) as c:
    for s in samples:
        t0 = time.perf_counter()
        r = c.post("/v1/completions", json={"messages": [{"role": "user", "content": s.text}], "max_tokens": 64})
        r.raise_for_status()
        rows.append({"label": s.label, "adapter": r.json()["adapter"], "seconds": time.perf_counter() - t0})
out = {
    "n": len(rows),
    "routed_correct": sum(r["adapter"] == r["label"] for r in rows) / len(rows),
    "router_ms_p50": round(1000 * statistics.median(t_route), 1),
    "end_to_end_s_p50": round(statistics.median(r["seconds"] for r in rows), 2),
}
Path("outputs/evals/router-e2e.json").write_text(json.dumps({**out, "rows": rows}, indent=2))
print(json.dumps(out))
