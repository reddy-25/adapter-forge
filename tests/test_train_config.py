from pathlib import Path

import pytest

from forge.core.errors import ConfigError
from forge.train.config import load_config
from forge.train.sweep import load_sweep

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted(p for p in ROOT.glob("configs/**/*.yaml") if "sweeps" not in p.parts)
SWEEPS = sorted(ROOT.glob("configs/sweeps/*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_repo_configs_are_valid(path):
    load_config(path)


@pytest.mark.parametrize("path", SWEEPS, ids=lambda p: p.name)
def test_repo_sweeps_are_valid(path):
    sweep = load_sweep(path)
    load_config(ROOT / sweep.base_config)


def _write(tmp_path, body):
    p = tmp_path / "c.yaml"
    p.write_text(body)
    return p


BASE = "run_name: r\nbase_model: m\ndata: {adapter: ledger, version: v1}\n"


@pytest.mark.parametrize(
    "extra",
    [
        "quant: 8bit\n",
        "lora: {r: 0}\n",
        "optim: {per_device_batch: 3, effective_batch: 16}\n",
        "unknown_key: 1\n",
    ],
)
def test_invalid_configs_rejected(tmp_path, extra):
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, BASE + extra))


def test_grad_accum_derived(tmp_path):
    cfg = load_config(_write(tmp_path, BASE + "optim: {per_device_batch: 4, effective_batch: 16}\n"))
    assert cfg.optim.grad_accum == 4
