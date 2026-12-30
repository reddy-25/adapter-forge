"""OpenTelemetry tracing. Exports over OTLP/HTTP when an endpoint is configured, otherwise spans stay local."""

from __future__ import annotations

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from forge.core.logging import get_logger

log = get_logger(__name__)


def build_tracer_provider(service_name: str, otlp_endpoint: str | None) -> TracerProvider:
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    if otlp_endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter  # type: ignore[import-not-found,unused-ignore]
        except ImportError:
            log.warning("otlp_exporter_missing", hint="pip install opentelemetry-exporter-otlp-proto-http")
        else:
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=otlp_endpoint)))
    return provider


def get_tracer(provider: TracerProvider, name: str) -> trace.Tracer:
    return provider.get_tracer(name)
