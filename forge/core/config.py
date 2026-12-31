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
    # adapters were trained with Qwen3 thinking off; the server must render the same template or they answer off-format
    inference_extra_body: dict[str, Any] = Field(
        default_factory=lambda: {"chat_template_kwargs": {"enable_thinking": False}}
    )

    # frontier baseline: any OpenAI-compatible chat API (OpenAI, or Anthropic's OpenAI-compatible endpoint)
    frontier_base_url: str = "https://api.openai.com/v1"
    frontier_model: str = "gpt-4.1"
    frontier_api_key: SecretStr | None = None
    # local reference baseline when no frontier key exists: Ollama's OpenAI-compatible API
    ollama_base_url: str = "http://127.0.0.1:11434/v1"
    reference_model: str = "gemma3:4b"

    # router: directory written by `forge router train`; unset or missing → every unnamed request goes to the base
    router_dir: str | None = None
    embed_base_url: str = "http://127.0.0.1:11434"

    # task checkers
    prometheus_url: str = "http://127.0.0.1:8190"
    jenkins_url: str | None = None  # optional: declarative linter of a running Jenkins
    jenkins_user: str | None = None
    jenkins_token: SecretStr | None = None

    @property
    def frontier_enabled(self) -> bool:
        return self.frontier_api_key is not None and bool(self.frontier_api_key.get_secret_value())

    @property
    def wandb_enabled(self) -> bool:
        return self.wandb_api_key is not None and bool(self.wandb_api_key.get_secret_value())
