"""Process-level settings from the environment (and `.env`). Run configs live in YAML, see forge.train.config."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_json: bool = True

    mlflow_tracking_uri: str = "http://127.0.0.1:8105"
    mlflow_experiment: str = "adapter-forge"
    wandb_api_key: SecretStr | None = None
    wandb_project: str = "adapter-forge"

    otel_service_name: str = "adapter-forge"
    otel_exporter_otlp_endpoint: str | None = None

    # serving: OpenAI-compatible backend (vLLM or llama-server) that holds the base model and adapters
    inference_base_url: str = "http://127.0.0.1:8101/v1"
    inference_base_model: str = "base"
    inference_backend: Literal["vllm", "llama-cpp"] = "vllm"
    inference_timeout_s: float = Field(default=60.0, gt=0)
    serve_adapters: list[str] = Field(default_factory=lambda: ["ledger"])
    # merged into every backend request, e.g. {"chat_template_kwargs": {"enable_thinking": false}} for Qwen3
    inference_extra_body: dict[str, Any] = Field(default_factory=dict)

    @property
    def wandb_enabled(self) -> bool:
        return self.wandb_api_key is not None and bool(self.wandb_api_key.get_secret_value())
