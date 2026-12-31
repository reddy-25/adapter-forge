"""Text generators the eval runner can score: a local HF model (optionally with a PEFT adapter) or any
OpenAI-compatible server (the LiteLLM gateway, or vLLM directly)."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from forge.core.errors import UpstreamError
from forge.train.device import Device

Messages = list[dict[str, str]]


@dataclass(frozen=True)
class Generation:
    texts: list[str]
    new_tokens: int
    seconds: float
    # per prompt, the deployment that answered (LiteLLM's x-litellm-model-name; empty for direct servers)
    served_by: list[str] = field(default_factory=list)


class Generator(Protocol):
    name: str

    def generate(self, prompts: list[Messages]) -> Generation: ...


class HfGenerator:
    """Greedy, batched, left-padded generation. Prompts are sorted by length so batches pad little."""

    def __init__(
        self, model: Any, tokenizer: Any, device: Device, name: str, batch_size: int = 8, max_new_tokens: int = 128
    ) -> None:
        self.name = name
        self._model = model.eval()
        self._tok = tokenizer
        self._tok.padding_side = "left"
        self._device = device
        self._batch = batch_size
        self._max_new = max_new_tokens

    @classmethod
    def load(
        cls,
        base_model: str,
        device: Device,
        adapter_dir: Path | None = None,
        batch_size: int = 8,
        max_new_tokens: int = 128,
        quant: str = "none",
    ) -> HfGenerator:
        from forge.train.modeling import load_base_model, load_tokenizer

        model = load_base_model(base_model, device, "4bit" if quant == "4bit" else "none")
        if adapter_dir is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(adapter_dir))
        name = (
            f"{base_model}+{adapter_dir.parent.name if adapter_dir.name == 'adapter' else adapter_dir.name}"
            if adapter_dir
            else base_model
        )
        if quant == "4bit":
            name += "@4bit"
        return cls(model, load_tokenizer(base_model), device, name, batch_size, max_new_tokens)

    def generate(self, prompts: list[Messages]) -> Generation:
        import torch

        rendered = [self._render(p) for p in prompts]
        order = sorted(range(len(rendered)), key=lambda i: len(rendered[i]))
        texts: list[str] = [""] * len(rendered)
        new_tokens = 0
        started = time.perf_counter()
        for i in range(0, len(order), self._batch):
            idx = order[i : i + self._batch]
            enc = self._tok([rendered[j] for j in idx], return_tensors="pt", padding=True).to(self._device)
            with torch.inference_mode():
                out = self._model.generate(
                    **enc, max_new_tokens=self._max_new, do_sample=False, pad_token_id=self._tok.pad_token_id
                )
            gen = out[:, enc["input_ids"].shape[1] :]
            new_tokens += int((gen != self._tok.pad_token_id).sum())
            for j, text in zip(idx, self._tok.batch_decode(gen, skip_special_tokens=True), strict=True):
                texts[j] = text
        return Generation(texts, new_tokens, time.perf_counter() - started)

    def _render(self, messages: Messages) -> str:
        # Qwen3 thinks by default; the tasks want the answer directly, and other templates ignore the flag.
        rendered: str = self._tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return rendered


class OpenAICompatGenerator:
    """Chat completions against an OpenAI-compatible endpoint, `concurrency` requests in flight."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_s: float = 120.0,
        extra_body: dict[str, Any] | None = None,
        api_key: str = "none",
        max_new_tokens: int = 128,
        concurrency: int = 1,
        retries: int = 2,
        name: str | None = None,
    ) -> None:
        import httpx

        self.name = name or model
        self._client = httpx.Client(
            base_url=base_url, timeout=timeout_s, headers={"Authorization": f"Bearer {api_key}"}
        )
        self._model = model
        self._extra = extra_body or {}
        self._max_new = max_new_tokens
        self._concurrency = max(1, concurrency)
        self._retries = retries

    def generate(self, prompts: list[Messages]) -> Generation:
        started = time.perf_counter()
        with ThreadPoolExecutor(self._concurrency) as pool:
            results = list(pool.map(self._one, prompts))
        return Generation(
            [t for t, _, _ in results],
            sum(n for _, n, _ in results),
            time.perf_counter() - started,
            [s for _, _, s in results],
        )

    def _one(self, messages: Messages) -> tuple[str, int, str]:
        import httpx

        body = {
            "model": self._model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": self._max_new,
            **self._extra,
        }
        last: Exception | None = None
        for attempt in range(self._retries + 1):
            try:
                resp = self._client.post("/chat/completions", json=body)
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise UpstreamError(f"{resp.status_code}: {resp.text[:200]}")
                resp.raise_for_status()
                data = resp.json()
                return (
                    data["choices"][0]["message"].get("content") or "",
                    int((data.get("usage") or {}).get("completion_tokens", 0)),
                    resp.headers.get("x-litellm-model-name", ""),
                )
            except (httpx.TransportError, UpstreamError) as e:
                last = e
                # free tiers answer 429 on per-minute token caps; back off long enough for the window to pass
                time.sleep(min(60, 5 * 2**attempt))
        raise UpstreamError(f"{self.name}: request failed after {self._retries + 1} attempts: {last}")
