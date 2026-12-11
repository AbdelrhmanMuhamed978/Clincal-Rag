"""OpenTelemetry wiring: API → worker → MongoDB → inference spans.

Everything is optional. When OTEL_ENABLED is false, or the `otel` extra is not
installed, the app starts normally and exports nothing.
"""
from __future__ import annotations

from typing import Any

from app.core.config import get_settings
from app.core.logging import get_logger

log = get_logger(__name__)
_configured = False


def setup_telemetry(app: Any | None = None) -> bool:
    global _configured
    settings = get_settings()
    if not settings.otel_enabled:
        return False
    if _configured:
        return True
    try:
        from opentelemetry import metrics, trace
        from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import (
            OTLPMetricExporter,
        )
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
            OTLPSpanExporter,
        )
        from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
        from opentelemetry.instrumentation.pymongo import PymongoInstrumentor
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except Exception as exc:
        log.warning("otel_unavailable", error=str(exc))
        return False

    resource = Resource.create({"service.name": settings.otel_service_name})
    provider = TracerProvider(resource=resource)
    exporter = OTLPSpanExporter(
        endpoint=settings.otel_otlp_endpoint or None, insecure=True
    )
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    metrics.set_meter_provider(
        MeterProvider(
            resource=resource,
            metric_readers=[
                PeriodicExportingMetricReader(
                    OTLPMetricExporter(
                        endpoint=settings.otel_otlp_endpoint or None, insecure=True
                    )
                )
            ],
        )
    )
    try:
        HTTPXClientInstrumentor().instrument()
        PymongoInstrumentor().instrument()
        if app is not None:
            from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

            FastAPIInstrumentor.instrument_app(app)
    except Exception as exc:
        log.warning("otel_instrumentation_failed", error=str(exc))
        return False
    _configured = True
    log.info(
        "otel_enabled",
        service=settings.otel_service_name,
        endpoint=settings.otel_otlp_endpoint or "default",
    )
    return True
