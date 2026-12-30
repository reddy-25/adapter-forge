"""Device and quantization resolution, kept free of torch imports so it is testable anywhere."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

from forge.core.errors import DeviceUnavailableError, UnsupportedQuantizationError

Device = Literal["cuda", "mps", "cpu"]
Quant = Literal["none", "4bit"]


class Capabilities(Protocol):
    def cuda(self) -> bool: ...
    def mps(self) -> bool: ...
    def bitsandbytes_4bit(self, device: Device) -> bool: ...


@dataclass(frozen=True)
class QuantDecision:
    requested: Quant
    effective: Quant
    warning: str | None = None


def select_device(requested: Literal["auto", "cuda", "mps", "cpu"], caps: Capabilities) -> Device:
    if requested == "auto":
        if caps.cuda():
            return "cuda"
        return "mps" if caps.mps() else "cpu"
    if requested == "cuda" and not caps.cuda():
        raise DeviceUnavailableError("device 'cuda' requested but CUDA is not available")
    if requested == "mps" and not caps.mps():
        raise DeviceUnavailableError("device 'mps' requested but MPS is not available")
    return requested


def resolve_quant(
    requested: Quant, device: Device, caps: Capabilities, on_unsupported: Literal["error", "fallback"]
) -> QuantDecision:
    if requested == "none" or caps.bitsandbytes_4bit(device):
        return QuantDecision(requested, requested)
    msg = f"4-bit quantization (bitsandbytes) is not supported on {device}"
    if on_unsupported == "error":
        raise UnsupportedQuantizationError(f"{msg}; set quant: none or on_unsupported_quant: fallback")
    return QuantDecision(requested, "none", warning=f"{msg}; falling back to full-precision LoRA")


class TorchCapabilities:
    """Real probes. For 4-bit, a tiny NF4 layer is quantized and run on the device, because whether bitsandbytes
    works off CUDA depends on its version (0.51 works on MPS, see docs/spike.md)."""

    def cuda(self) -> bool:
        import torch

        return bool(torch.cuda.is_available())

    def mps(self) -> bool:
        import torch

        return bool(torch.backends.mps.is_available())

    def bitsandbytes_4bit(self, device: Device) -> bool:
        try:
            import bitsandbytes as bnb
            import torch
        except ImportError:
            return False
        if device == "cuda":
            return True
        try:
            layer = bnb.nn.Linear4bit(64, 64, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4").to(device)
            layer(torch.ones(1, 64, device=device, dtype=torch.bfloat16))
        except Exception:  # any failure here means "not usable", whatever bitsandbytes raised
            return False
        return True
