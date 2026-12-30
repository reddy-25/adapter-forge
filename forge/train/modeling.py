"""Loading the base model and tokenizer for a device and quantization choice."""

from __future__ import annotations

from typing import Any

from forge.train.device import Device, Quant


def torch_dtype(device: Device) -> Any:
    import torch

    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device == "mps":
        return torch.bfloat16
    return torch.float32


def load_tokenizer(base_model: str) -> Any:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base_model(base_model: str, device: Device, quant: Quant) -> Any:
    from transformers import AutoModelForCausalLM

    kwargs: dict[str, Any] = {"dtype": torch_dtype(device)}
    if quant == "4bit":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_dtype(device),
        )
        kwargs["device_map"] = {"": 0} if device == "cuda" else {"": device}
    model = AutoModelForCausalLM.from_pretrained(base_model, **kwargs)
    if quant == "none":
        model.to(device)
    return model
