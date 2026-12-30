"""Text generators the eval runner can score: a local HF model (optionally with a PEFT adapter) or any
OpenAI-compatible server (vLLM, llama-server, a frontier API)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from forge.train.device import Device


@dataclass(frozen=True)
class Generation:
    texts: list[str]
    new_tokens: int
    seconds: float


class Generator(Protocol):
    name: str

    def generate(self, prompts: list[list[dict[str, str]]]) -> Generation: ...


class HfGenerator:
    """Greedy, batched, left-padded generation."""

    def __init__(
        self,
        base_model: str,
        device: Device,
        adapter_dir: Path | None = None,
        batch_size: int = 8,
        max_new_tokens: int = 128,
    ) -> None:
        from forge.train.modeling import load_base_model, load_tokenizer

        self.name = f"{base_model}+{adapter_dir.name}" if adapter_dir else base_model
        self._device = device
        self._tok = load_tokenizer(base_model)
        self._tok.padding_side = "left"
        model = load_base_model(base_model, device, "none")
        if adapter_dir is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(adapter_dir))
        self._model = model.eval()
        self._batch = batch_size
        self._max_new = max_new_tokens

    def generate(self, prompts: list[list[dict[str, str]]]) -> Generation:
        import torch

        texts: list[str] = []
        new_tokens = 0
        started = time.perf_counter()
        for i in range(0, len(prompts), self._batch):
            chunk = [self._render(p) for p in prompts[i : i + self._batch]]
            enc = self._tok(chunk, return_tensors="pt", padding=True).to(self._device)
            with torch.inference_mode():
                out = self._model.generate(
                    **enc, max_new_tokens=self._max_new, do_sample=False, pad_token_id=self._tok.pad_token_id
                )
            gen = out[:, enc["input_ids"].shape[1] :]
            new_tokens += int((gen != self._tok.pad_token_id).sum())
            texts.extend(self._tok.batch_decode(gen, skip_special_tokens=True))
        return Generation(texts, new_tokens, time.perf_counter() - started)

    def _render(self, messages: list[dict[str, str]]) -> str:
        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        # Qwen3 thinks by default; the task wants the JSON directly, and other templates ignore the flag.
        kwargs["enable_thinking"] = False
        rendered: str = self._tok.apply_chat_template(messages, **kwargs)
        return rendered


class OpenAICompatGenerator:
    """Sequential chat completions against an OpenAI-compatible endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_s: float = 60.0,
        extra_body: dict[str, Any] | None = None,
        api_key: str = "none",
    ) -> None:
        import httpx

        self.name = model
        self._client = httpx.Client(
            base_url=base_url, timeout=timeout_s, headers={"Authorization": f"Bearer {api_key}"}
        )
        self._model = model
        self._extra = extra_body or {}

    def generate(self, prompts: list[list[dict[str, str]]]) -> Generation:
        texts: list[str] = []
        tokens = 0
        started = time.perf_counter()
        for messages in prompts:
            body = {
                "model": self._model,
                "messages": messages,
                "temperature": 0,
                "max_tokens": 128,
                **self._extra,
            }
            resp = self._client.post("/chat/completions", json=body)
            resp.raise_for_status()
            data = resp.json()
            texts.append(data["choices"][0]["message"]["content"] or "")
            tokens += int(data.get("usage", {}).get("completion_tokens", 0))
        return Generation(texts, tokens, time.perf_counter() - started)
