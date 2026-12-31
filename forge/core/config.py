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

    # LLM gateway: the shared LiteLLM proxy (OpenAI-compatible) in front of hosted and local models. Every model call
    # (eval reference, served adapters, orchestrator) goes through an OpenAI-compatible client set by URL + key + model,
    # so a vLLM server works the same way by pointing the URL at it. Training stays local and never calls a model API.
    llm_base_url: str = "http://localhost:8090/v1"
    llm_api_key: SecretStr | None = None
    # reference model for `forge eval --reference`: a gateway model name (gpt-oss-120b, llama-3.3-70b, local-gemma3-4b)
    reference_model: str = "gpt-oss-120b"
    # merged into reference requests; gpt-oss reasons before answering, other models drop the field (drop_params)
    reference_extra_body: dict[str, Any] = Field(default_factory=lambda: {"reasoning_effort": "low"})
    # added to the task's answer budget so a reasoning model's hidden tokens do not truncate the answer
    reference_reasoning_tokens: int = Field(default=1024, ge=0)

    # serving + orchestrator: base model and adapters behind an OpenAI-compatible URL. Default: the gateway, where
    # vLLM's models are registered as `forge-base`, `forge-<adapter>`; vLLM direct: URL :8101/v1 and an empty prefix.
    inference_base_url: str = "http://localhost:8090/v1"
    inference_api_key: SecretStr | None = None  # unset: the gateway key (llm_api_key)
    inference_model_prefix: str = "forge-"
    inference_base_model: str = "base"
    inference_backend: Literal["vllm", "llama-cpp"] = "vllm"
    inference_timeout_s: float = Field(default=60.0, gt=0)
    serve_adapters: list[str] = Field(default_factory=lambda: ["ledger"])
    # merged into every backend request, e.g. {"chat_template_kwargs": {"enable_thinking": false}} for Qwen3
    # adapters were trained with Qwen3 thinking off; the server must render the same template or they answer off-format
    inference_extra_body: dict[str, Any] = Field(
        default_factory=lambda: {"chat_template_kwargs": {"enable_thinking": False}}
    )

    # router: directory written by `forge router train`; unset or missing → every unnamed request goes to the base
    router_dir: str | None = None
    embed_base_url: str = "http://127.0.0.1:11434"

    # task checkers
    prometheus_url: str = "http://127.0.0.1:8190"
    jenkins_url: str | None = None  # optional: declarative linter of a running Jenkins
    jenkins_user: str | None = None
    jenkins_token: SecretStr | None = None

    @property
    def llm_key(self) -> str:
        return (self.llm_api_key.get_secret_value() if self.llm_api_key else "") or "none"

    @property
    def inference_key(self) -> str:
        return (self.inference_api_key.get_secret_value() if self.inference_api_key else "") or self.llm_key

    @property
    def wandb_enabled(self) -> bool:
        return self.wandb_api_key is not None and bool(self.wandb_api_key.get_secret_value())
