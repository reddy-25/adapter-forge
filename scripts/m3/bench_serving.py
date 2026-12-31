"""Mixed-adapter load on the vLLM server: concurrent requests spread over base + every adapter, prompts from each
task's test split. Reports aggregate output tokens/s and latency percentiles."""

import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import httpx

from forge.core.config import Settings
from forge.tasks.registry import build_task

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8101/v1"
CONCURRENCY = int(sys.argv[2]) if len(sys.argv) > 2 else 32
TARGETS = ["base", "ledger", "promql", "jenkins-pipeline", "rca", "k8s-fix"]


async def main() -> None:
    s = Settings()
    prompts = {}
    for t in TARGETS[1:]:
        task = build_task(t, s)
        prompts[t] = [(e.messages, task.max_new_tokens) for e in task.load(Path("data"), "v1", "test")[:20]]
    prompts["base"] = prompts["ledger"]
    jobs = [
        (TARGETS[i % len(TARGETS)], prompts[TARGETS[i % len(TARGETS)]][i // len(TARGETS) % 20])
        for i in range(CONCURRENCY * 2)
    ]
    sem = asyncio.Semaphore(CONCURRENCY)
    lat, tokens = [], 0
    async with httpx.AsyncClient(base_url=URL, timeout=600) as client:

        async def one(model: str, msgs: list, max_tokens: int) -> None:
            nonlocal tokens
            async with sem:
                t0 = time.perf_counter()
                r = await client.post(
                    "/chat/completions",
                    json={
                        "model": model,
                        "messages": msgs,
                        "max_tokens": max_tokens,
                        "temperature": 0,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
                r.raise_for_status()
                lat.append(time.perf_counter() - t0)
                tokens += r.json()["usage"]["completion_tokens"]

        t0 = time.perf_counter()
        await asyncio.gather(*(one(m, p[0], p[1]) for m, p in jobs))
        wall = time.perf_counter() - t0
    q = statistics.quantiles(lat, n=20)
    out = {
        "requests": len(jobs),
        "concurrency": CONCURRENCY,
        "wall_s": round(wall, 1),
        "output_tokens": tokens,
        "output_tok_per_s": round(tokens / wall, 1),
        "latency_p50_s": round(statistics.median(lat), 2),
        "latency_p95_s": round(q[18], 2),
    }
    Path("outputs/evals").mkdir(parents=True, exist_ok=True)
    Path(f"outputs/evals/serving-bench-c{CONCURRENCY}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out))


asyncio.run(main())
