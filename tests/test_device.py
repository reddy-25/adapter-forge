from dataclasses import dataclass

import pytest

from forge.core.errors import DeviceUnavailableError, UnsupportedQuantizationError
from forge.train.device import resolve_quant, select_device


@dataclass
class Caps:
    has_cuda: bool = False
    has_mps: bool = False
    bnb_on: tuple[str, ...] = ("cuda",)

    def cuda(self):
        return self.has_cuda

    def mps(self):
        return self.has_mps

    def bitsandbytes_4bit(self, device):
        return device in self.bnb_on


@pytest.mark.parametrize(
    ("caps", "expected"),
    [(Caps(True, True), "cuda"), (Caps(False, True), "mps"), (Caps(), "cpu")],
)
def test_auto_prefers_cuda_then_mps_then_cpu(caps, expected):
    assert select_device("auto", caps) == expected


def test_explicit_unavailable_device_raises():
    with pytest.raises(DeviceUnavailableError):
        select_device("cuda", Caps(has_mps=True))


def test_4bit_on_mps_errors_or_falls_back():
    with pytest.raises(UnsupportedQuantizationError):
        resolve_quant("4bit", "mps", Caps(), "error")
    d = resolve_quant("4bit", "mps", Caps(), "fallback")
    assert d.effective == "none" and d.warning


def test_4bit_on_cuda_kept():
    assert resolve_quant("4bit", "cuda", Caps(has_cuda=True), "error").effective == "4bit"
