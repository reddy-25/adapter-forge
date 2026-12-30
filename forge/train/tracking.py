"""MLflow tracking and adapter registry behind a small interface, so trainers and evals don't import mlflow."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol

from forge.core.errors import TrackingError
from forge.core.logging import get_logger

log = get_logger(__name__)


class Tracker(Protocol):
    @contextmanager
    def run(self, name: str, tags: dict[str, str] | None = None) -> Iterator[str]: ...
    def log_params(self, params: dict[str, Any]) -> None: ...
    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None: ...
    def log_dict(self, data: dict[str, Any], artifact_file: str) -> None: ...
    def log_artifacts(self, local_dir: Path, artifact_path: str) -> None: ...
    def register_adapter(self, run_id: str, artifact_path: str, name: str, alias: str) -> int: ...


class MlflowTracker:
    def __init__(self, tracking_uri: str, experiment: str) -> None:
        import mlflow

        self._mlflow = mlflow
        try:
            mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment(experiment)
        except Exception as e:  # mlflow raises several unrelated types for an unreachable server
            raise TrackingError(f"cannot use MLflow at {tracking_uri}: {e}") from e
        self._client = mlflow.MlflowClient(tracking_uri=tracking_uri)

    @contextmanager
    def run(self, name: str, tags: dict[str, str] | None = None) -> Iterator[str]:
        with self._mlflow.start_run(run_name=name, tags=tags) as active:
            yield str(active.info.run_id)

    def log_params(self, params: dict[str, Any]) -> None:
        self._mlflow.log_params(params)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        self._mlflow.log_metrics(metrics, step=step)

    def log_dict(self, data: dict[str, Any], artifact_file: str) -> None:
        self._mlflow.log_dict(data, artifact_file)

    def log_artifacts(self, local_dir: Path, artifact_path: str) -> None:
        self._mlflow.log_artifacts(str(local_dir), artifact_path=artifact_path)

    def register_adapter(self, run_id: str, artifact_path: str, name: str, alias: str) -> int:
        """Registers the logged adapter directory as a model version and points `alias` at it.

        The source is a plain artifact directory (PEFT format), not an MLflow model flavor, because vLLM and
        llama.cpp consume the PEFT files directly.
        """
        client = self._client
        try:
            if not client.search_registered_models(filter_string=f"name = '{name}'"):
                client.create_registered_model(name, description="LoRA adapter (PEFT format)")
            source = f"{client.get_run(run_id).info.artifact_uri}/{artifact_path}"
            version = client.create_model_version(name=name, source=source, run_id=run_id)
            client.set_registered_model_alias(name, alias, version.version)
        except Exception as e:
            raise TrackingError(f"registering {name} from run {run_id} failed: {e}") from e
        log.info("adapter_registered", name=name, version=version.version, alias=alias)
        return int(version.version)
