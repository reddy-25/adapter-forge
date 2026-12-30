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
    """Real probes. bitsandbytes is trusted only on CUDA: the spike (docs/spike.md) records why not on MPS."""

    def cuda(self) -> bool:
        import torch

        return bool(torch.cuda.is_available())

    def mps(self) -> bool:
        import torch

        return bool(torch.backends.mps.is_available())

    def bitsandbytes_4bit(self, device: Device) -> bool:
        if device != "cuda":
            return False
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            return False
        return True
