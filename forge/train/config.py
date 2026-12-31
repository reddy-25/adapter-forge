"""Run config, one YAML file per training run."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from forge.core.errors import ConfigError


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class LoraSpec(_Strict):
    r: int = Field(default=16, ge=1, le=256)
    alpha: int = Field(default=32, ge=1)
    dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_modules: list[str] | Literal["all-linear"] = "all-linear"


class OptimSpec(_Strict):
    learning_rate: float = Field(default=2e-4, gt=0, le=1e-2)
    scheduler: Literal["cosine", "linear", "constant_with_warmup"] = "cosine"
    warmup_ratio: float = Field(default=0.05, ge=0, lt=0.5)
    epochs: float = Field(default=1.0, gt=0)
    max_steps: int | None = Field(default=None, gt=0)
    per_device_batch: int = Field(default=4, ge=1)
    effective_batch: int = Field(default=16, ge=1)
    weight_decay: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def _divisible(self) -> OptimSpec:
        if self.effective_batch % self.per_device_batch:
            raise ValueError("effective_batch must be a multiple of per_device_batch")
        return self

    @property
    def grad_accum(self) -> int:
        return self.effective_batch // self.per_device_batch


class DataSpec(_Strict):
    adapter: Literal["ledger", "promql", "jenkins-pipeline", "rca", "k8s-fix"]
    version: str
    root: Path = Path("data")
    limit_train: int | None = Field(default=None, gt=0)
    limit_eval: int | None = Field(default=None, gt=0)


class TrainConfig(_Strict):
    run_name: str
    base_model: str
    quant: Literal["none", "4bit"] = "none"
    on_unsupported_quant: Literal["error", "fallback"] = "error"
    device: Literal["auto", "cuda", "mps", "cpu"] = "auto"
    lora: LoraSpec = LoraSpec()
    optim: OptimSpec = OptimSpec()
    data: DataSpec
    max_seq_len: int = Field(default=512, ge=64, le=32768)
    seed: int = 42
    output_dir: Path = Path("outputs")
    register_as: str | None = None  # registered model name; None skips registration


def load_config(path: Path) -> TrainConfig:
    try:
        raw = yaml.safe_load(path.read_text("utf-8"))
    except FileNotFoundError as e:
        raise ConfigError(f"config not found: {path}") from e
    except yaml.YAMLError as e:
        raise ConfigError(f"{path}: invalid YAML: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    try:
        return TrainConfig.model_validate(raw)
    except ValidationError as e:
        raise ConfigError(f"{path}: {e}") from e
