"""Peak accelerator memory. MPS has no peak counter, so a sampler thread polls the driver allocation."""

from __future__ import annotations

import threading
from types import TracebackType

from forge.train.device import Device


class PeakMemory:
    def __init__(self, device: Device, interval_s: float = 0.25) -> None:
        self._device = device
        self._interval = interval_s
        self._peak = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def peak_gb(self) -> float:
        return self._peak / 1024**3

    def __enter__(self) -> PeakMemory:
        import torch

        if self._device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        elif self._device == "mps":
            self._thread = threading.Thread(target=self._poll, daemon=True)
            self._thread.start()
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        import torch

        if self._device == "cuda":
            self._peak = int(torch.cuda.max_memory_allocated())
        elif self._thread is not None:
            self._stop.set()
            self._thread.join()

    def _poll(self) -> None:
        import torch

        while not self._stop.is_set():
            self._peak = max(self._peak, int(torch.mps.driver_allocated_memory()))
            self._stop.wait(self._interval)
