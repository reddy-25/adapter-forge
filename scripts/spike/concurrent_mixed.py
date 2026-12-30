"""Spike: concurrent requests spread over base + adapters in one vLLM server; aggregate output tokens/s."""

import asyncio
import json
import sys
import time
from pathlib import Path

import httpx

from forge.data.ledger import dataset
from forge.data.ledger.prompt import prompt_messages

URL, N = sys.argv[1], int(sys.argv[2])
TARGETS = ["base", "ledger", "ledger-small"]


async def main() -> None:
    samples = dataset.read(Path("data"), "v1").splits["test"][:N]
    async with httpx.AsyncClient(base_url=URL, timeout=600) as client:

        async def one(i: int) -> int:
            body = {
                "model": TARGETS[i % 3],
                "messages": prompt_messages(samples[i].sms),
                "temperature": 0,
                "max_tokens": 128,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            r = await client.post("/chat/completions", json=body)
            r.raise_for_status()
            return int(r.json()["usage"]["completion_tokens"])

        started = time.perf_counter()
        tokens = await asyncio.gather(*(one(i) for i in range(N)))
        wall = time.perf_counter() - started
    print(
        json.dumps(
            {
                "requests": N,
                "targets": TARGETS,
                "output_tokens": sum(tokens),
                "wall_s": round(wall, 2),
                "aggregate_tokens_per_s": round(sum(tokens) / wall, 1),
            }
        )
    )


asyncio.run(main())
