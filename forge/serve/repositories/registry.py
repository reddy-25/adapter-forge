"""Adapters to serve, resolved from the MLflow registry: the `champion` alias of each registered adapter, downloaded
once into a local cache that vLLM's `--lora-modules` points at. Promotion or rollback moves the alias; the next
serve plan picks it up."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from forge.core.logging import get_logger
from forge.train.tracking import AdapterRegistry

log = get_logger(__name__)


@dataclass(frozen=True)
class ServedAdapter:
    name: str
    version: int
    path: Path


def resolve_champions(
    registry: AdapterRegistry, names: list[str], cache: Path, alias: str = "champion"
) -> list[ServedAdapter]:
    out = []
    for name in names:
        found = registry.version_for_alias(name, alias)
        if found is None:
            log.warning("no_champion", adapter=name, alias=alias)
            continue
        version, source = found
        dst = cache / name / str(version)
        path = dst / "adapter" if (dst / "adapter" / "adapter_config.json").exists() else registry.download(source, dst)
        out.append(ServedAdapter(name, version, path))
    return out


def vllm_command(
    base_model: str,
    adapters: list[ServedAdapter],
    port: int = 8101,
    max_lora_rank: int = 32,
    gpu_memory_utilization: float = 0.45,
    max_model_len: int = 4096,
) -> list[str]:
    cmd = [
        "vllm",
        "serve",
        base_model,
        "--served-model-name",
        "base",
        "--port",
        str(port),
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--enable-lora",
        "--max-lora-rank",
        str(max_lora_rank),
        "--max-loras",
        str(max(1, len(adapters))),
    ]
    if adapters:
        cmd += ["--lora-modules", *[f"{a.name}={a.path}" for a in adapters]]
    return cmd
