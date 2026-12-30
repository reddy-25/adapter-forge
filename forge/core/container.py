"""Composition root. Builds shared dependencies once and hands them to constructors; no module-level singletons."""

from __future__ import annotations

from dataclasses import dataclass

from opentelemetry.sdk.trace import TracerProvider

from forge.core.config import Settings
from forge.core.logging import configure_logging
from forge.core.telemetry import build_tracer_provider


@dataclass(frozen=True)
class Container:
    settings: Settings
    tracer_provider: TracerProvider


def build_container(settings: Settings | None = None) -> Container:
    settings = settings or Settings()
    configure_logging(settings.log_level, settings.log_json)
    provider = build_tracer_provider(settings.otel_service_name, settings.otel_exporter_otlp_endpoint)
    return Container(settings=settings, tracer_provider=provider)
