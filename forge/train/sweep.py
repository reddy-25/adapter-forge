"""Optuna hyperparameter search. Each trial is one short training run (an MLflow run tagged with the study) scored
on the validation split with the trained model still in memory; the test split is never touched here."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forge.core.config import Settings
from forge.core.errors import ConfigError
from forge.core.logging import get_logger
from forge.tasks.base import Example, Task
from forge.train.config import LoraSpec, OptimSpec, TrainConfig, load_config
from forge.train.device import Capabilities
from forge.train.tracking import Tracker

log = get_logger(__name__)

ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]


class SearchSpace(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    learning_rate: tuple[float, float] = (5e-5, 5e-4)
    r: list[int] = [8, 16, 32]
    alpha_multiplier: list[int] = [1, 2]
    dropout: list[float] = [0.0, 0.05, 0.1]
    target_modules: list[Literal["attention", "all-linear"]] = ["attention", "all-linear"]
    scheduler: list[Literal["cosine", "linear"]] = ["cosine"]
    warmup_ratio: list[float] = [0.05]


class SweepConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    study_name: str
    base_config: Path
    n_trials: int = Field(ge=1, le=200)
    val_examples: int = Field(default=60, ge=1)
    seed: int = 42
    storage: str = "sqlite:///outputs/optuna.db"
    space: SearchSpace = SearchSpace()


def load_sweep(path: Path) -> SweepConfig:
    try:
        return SweepConfig.model_validate(yaml.safe_load(path.read_text("utf-8")))
    except (OSError, yaml.YAMLError, ValidationError) as e:
        raise ConfigError(f"{path}: {e}") from e


def trial_config(base: TrainConfig, params: dict[str, Any], run_name: str) -> TrainConfig:
    """Applies sampled parameters to the base run config; the result is validated like any YAML config."""
    lora = LoraSpec(
        r=params["r"],
        alpha=params["r"] * params["alpha_multiplier"],
        dropout=params["dropout"],
        target_modules=ATTENTION if params["target_modules"] == "attention" else "all-linear",
    )
    optim = OptimSpec.model_validate(
        {
            **base.optim.model_dump(),
            "learning_rate": params["learning_rate"],
            "scheduler": params["scheduler"],
            "warmup_ratio": params["warmup_ratio"],
        }
    )
    return base.model_copy(update={"run_name": run_name, "lora": lora, "optim": optim, "register_as": None})


class ValidationEval:
    """PostTrainEval: generates on the first `n` validation examples and returns `val_<metric>`."""

    def __init__(self, task: Task, examples: list[Example], batch_size: int = 8) -> None:
        self._task = task
        self._examples = examples
        self._batch = batch_size

    def __call__(self, model: Any, tokenizer: Any, device: str) -> dict[str, float]:
        from forge.evals.generation import HfGenerator

        gen = HfGenerator(model, tokenizer, device, "trial", self._batch, self._task.max_new_tokens)  # type: ignore[arg-type]
        out = gen.generate([e.messages for e in self._examples])
        score = self._task.score(out.texts, self._examples)
        model.train()
        return {f"val_{k}": v for k, v in score.metrics.items()}


class SweepRunner:
    def __init__(
        self, sweep: SweepConfig, settings: Settings, tracker: Tracker, caps: Capabilities, task: Task
    ) -> None:
        self._sweep = sweep
        self._settings = settings
        self._tracker = tracker
        self._caps = caps
        self._task = task

    def run(self) -> dict[str, Any]:
        import optuna

        from forge.train.sft import SftTrainer

        sw = self._sweep
        base = load_config(sw.base_config)
        val = self._task.load(base.data.root, base.data.version, "val")[: sw.val_examples]
        metric = f"val_{self._task.primary_metric}"
        evaluator = ValidationEval(self._task, val)
        study = optuna.create_study(
            study_name=sw.study_name,
            storage=sw.storage,
            load_if_exists=True,  # a crashed or interrupted sweep resumes where it stopped
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=sw.seed, n_startup_trials=min(4, sw.n_trials)),
        )
        sp = sw.space

        def objective(trial: optuna.Trial) -> float:
            params = {
                "learning_rate": trial.suggest_float("learning_rate", *sp.learning_rate, log=True),
                "r": trial.suggest_categorical("r", sp.r),
                "alpha_multiplier": trial.suggest_categorical("alpha_multiplier", sp.alpha_multiplier),
                "dropout": trial.suggest_categorical("dropout", sp.dropout),
                "target_modules": trial.suggest_categorical("target_modules", sp.target_modules),
                "scheduler": trial.suggest_categorical("scheduler", sp.scheduler),
                "warmup_ratio": trial.suggest_categorical("warmup_ratio", sp.warmup_ratio),
            }
            cfg = trial_config(base, params, f"{sw.study_name}-t{trial.number:02d}")
            result = SftTrainer(cfg, self._settings, self._tracker, self._caps, self._task).run(
                post_eval=evaluator, save=False, extra_tags={"sweep": sw.study_name, "trial": str(trial.number)}
            )
            for k in ("wall_time_s", "peak_mem_gb", "train_loss", "eval_loss"):
                if k in result.metrics:
                    trial.set_user_attr(k, result.metrics[k])
            value = result.metrics[metric]
            log.info("trial_done", trial=trial.number, value=value, **params)
            return value

        done = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
        if done < sw.n_trials:
            study.optimize(objective, n_trials=sw.n_trials - done)
        summary = {
            "study": sw.study_name,
            "metric": metric,
            "best_value": study.best_value,
            "best_params": study.best_params,
            "trials": [
                {"number": t.number, "value": t.value, "params": t.params, **t.user_attrs}
                for t in study.trials
                if t.state == optuna.trial.TrialState.COMPLETE
            ],
        }
        out = Path("outputs/sweeps") / f"{sw.study_name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2), "utf-8")
        return summary
