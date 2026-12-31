"""Spike: force the 4-bit path on MPS (bypassing the capability gate) for a few steps and record what happens."""

import sys
from pathlib import Path

from forge.core.container import build_container
from forge.tasks.ledger import LedgerTask
from forge.train.config import load_config
from forge.train.device import TorchCapabilities
from forge.train.sft import SftTrainer
from forge.train.tracking import MlflowTracker


class ForceBnb(TorchCapabilities):
    def bitsandbytes_4bit(self, device: str) -> bool:  # type: ignore[override]
        return True


cfg = load_config(Path(sys.argv[1]))
cfg = cfg.model_copy(update={"optim": cfg.optim.model_copy(update={"max_steps": int(sys.argv[2])})})
c = build_container()
tracker = MlflowTracker(c.settings.mlflow_tracking_uri, c.settings.mlflow_experiment)
print(SftTrainer(cfg, c.settings, tracker, ForceBnb(), LedgerTask()).run().metrics)
