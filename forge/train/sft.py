"""Supervised fine-tuning of a LoRA adapter with TRL, tracked in MLflow."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from forge.core.config import Settings
from forge.core.errors import DatasetError
from forge.core.logging import get_logger
from forge.tasks.base import Example, Task, to_prompt_completion
from forge.train.config import TrainConfig
from forge.train.device import Capabilities, QuantDecision, resolve_quant, select_device
from forge.train.memory import PeakMemory
from forge.train.modeling import load_base_model, load_tokenizer
from forge.train.tracking import Tracker

log = get_logger(__name__)

ADAPTER_ARTIFACT_PATH = "adapter"


class PostTrainEval(Protocol):
    """Called with the trained model still in memory (sweeps score validation without reloading)."""

    def __call__(self, model: Any, tokenizer: Any, device: str) -> dict[str, float]: ...


@dataclass(frozen=True)
class TrainResult:
    run_id: str
    adapter_dir: Path
    device: str
    quant: QuantDecision
    metrics: dict[str, float]
    model_version: int | None


class SftTrainer:
    def __init__(
        self, config: TrainConfig, settings: Settings, tracker: Tracker, caps: Capabilities, task: Task
    ) -> None:
        self._cfg = config
        self._settings = settings
        self._tracker = tracker
        self._caps = caps
        self._task = task

    def run(
        self, post_eval: PostTrainEval | None = None, save: bool = True, extra_tags: dict[str, str] | None = None
    ) -> TrainResult:
        cfg = self._cfg
        device = select_device(cfg.device, self._caps)
        quant = resolve_quant(cfg.quant, device, self._caps, cfg.on_unsupported_quant)
        if quant.warning:
            log.warning("quant_fallback", detail=quant.warning)
        log.info("train_start", run=cfg.run_name, device=device, quant=quant.effective, base=cfg.base_model)

        train_ds, eval_ds, manifest = self._datasets()
        out_dir = cfg.output_dir / cfg.run_name
        tags: dict[str, str] = {
            "adapter": cfg.data.adapter,
            "device": device,
            "quant": quant.effective,
            **(extra_tags or {}),
        }
        with self._tracker.run(cfg.run_name, tags=tags) as run_id:
            self._tracker.log_params(self._flat_params(device, quant))
            self._tracker.log_dict(manifest, "dataset/manifest.json")
            trainer = self._build_trainer(device, quant, train_ds, eval_ds, out_dir)
            with PeakMemory(device) as mem:
                started = time.perf_counter()
                output = trainer.train()
                wall = time.perf_counter() - started
            tokens = float(trainer.state.num_input_tokens_seen)
            metrics = {
                "wall_time_s": wall,
                "train_loss": float(output.training_loss),
                "tokens_seen": tokens,
                "tokens_per_s": tokens / wall if wall else 0.0,
                "peak_mem_gb": mem.peak_gb,
                "steps": float(trainer.state.global_step),
            }
            metrics.update({k: float(v) for k, v in trainer.evaluate().items() if isinstance(v, int | float)})
            if post_eval is not None:
                metrics.update(post_eval(trainer.model, trainer.processing_class, device))
            self._tracker.log_metrics(metrics)

            adapter_dir = out_dir / ADAPTER_ARTIFACT_PATH
            version = None
            if save:
                trainer.model.save_pretrained(adapter_dir)
                trainer.processing_class.save_pretrained(adapter_dir)
                self._tracker.log_artifacts(adapter_dir, ADAPTER_ARTIFACT_PATH)
            if save and cfg.register_as:
                version = self._tracker.register_adapter(run_id, ADAPTER_ARTIFACT_PATH, cfg.register_as, "candidate")
        log.info("train_done", run_id=run_id, **metrics)
        return TrainResult(run_id, adapter_dir, device, quant, metrics, version)

    def _datasets(self) -> tuple[Any, Any, dict[str, Any]]:
        from datasets import Dataset

        d = self._cfg.data
        train = self._task.load(d.root, d.version, "train")[: d.limit_train]
        val = self._task.load(d.root, d.version, "val")[: d.limit_eval]
        manifest_path = d.root / d.adapter / d.version / "manifest.json"
        if not manifest_path.exists():
            raise DatasetError(f"no manifest at {manifest_path}")

        def to_rows(examples: list[Example]) -> Any:
            return Dataset.from_list([to_prompt_completion(e) for e in examples])

        return to_rows(train), to_rows(val), json.loads(manifest_path.read_text("utf-8"))

    def _build_trainer(self, device: str, quant: QuantDecision, train_ds: Any, eval_ds: Any, out_dir: Path) -> Any:
        from peft import LoraConfig, prepare_model_for_kbit_training
        from trl import SFTConfig, SFTTrainer

        cfg = self._cfg
        tokenizer = load_tokenizer(cfg.base_model)
        model = load_base_model(cfg.base_model, device, quant.effective)  # type: ignore[arg-type]
        if quant.effective == "4bit":
            model = prepare_model_for_kbit_training(model)
        lora = LoraConfig(
            r=cfg.lora.r,
            lora_alpha=cfg.lora.alpha,
            lora_dropout=cfg.lora.dropout,
            target_modules=cfg.lora.target_modules,
            task_type="CAUSAL_LM",
        )
        report_to = ["mlflow"]
        if self._settings.wandb_enabled:
            os.environ.setdefault("WANDB_PROJECT", self._settings.wandb_project)
            report_to.append("wandb")
        args = SFTConfig(
            output_dir=str(out_dir / "checkpoints"),
            run_name=cfg.run_name,
            seed=cfg.seed,
            num_train_epochs=cfg.optim.epochs,
            max_steps=cfg.optim.max_steps or -1,
            learning_rate=cfg.optim.learning_rate,
            lr_scheduler_type=cfg.optim.scheduler,
            warmup_steps=cfg.optim.warmup_ratio,  # a float < 1 is read as a ratio of total steps
            weight_decay=cfg.optim.weight_decay,
            per_device_train_batch_size=cfg.optim.per_device_batch,
            per_device_eval_batch_size=cfg.optim.per_device_batch,
            gradient_accumulation_steps=cfg.optim.grad_accum,
            max_length=cfg.max_seq_len,
            completion_only_loss=True,
            packing=False,
            logging_steps=5,
            eval_strategy="no",
            save_strategy="no",
            report_to=report_to,
            include_num_input_tokens_seen="non_padding",
            dataloader_pin_memory=device == "cuda",
            bf16=device == "cuda" and quant.effective == "4bit",
        )
        return SFTTrainer(
            model=model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            processing_class=tokenizer,
            peft_config=lora,
        )

    def _flat_params(self, device: str, quant: QuantDecision) -> dict[str, Any]:
        cfg = self._cfg
        return {
            "base_model": cfg.base_model,
            "device": device,
            "quant_requested": quant.requested,
            "quant_effective": quant.effective,
            "lora_r": cfg.lora.r,
            "lora_alpha": cfg.lora.alpha,
            "lora_dropout": cfg.lora.dropout,
            "lora_target_modules": str(cfg.lora.target_modules),
            "learning_rate": cfg.optim.learning_rate,
            "scheduler": cfg.optim.scheduler,
            "warmup_ratio": cfg.optim.warmup_ratio,
            "epochs": cfg.optim.epochs,
            "max_steps": cfg.optim.max_steps,
            "effective_batch": cfg.optim.effective_batch,
            "grad_accum": cfg.optim.grad_accum,
            "max_seq_len": cfg.max_seq_len,
            "seed": cfg.seed,
            "dataset": f"{cfg.data.adapter}/{cfg.data.version}",
            "limit_train": cfg.data.limit_train,
        }
