"""OTel metrics used by the pipeline. No-op until a MeterProvider is installed."""
from __future__ import annotations

from typing import Any

verifier_items: Any
semantic_rejections: Any
retrieval_candidates: Any
generation_latency: Any
generation_tokens: Any


class _Noop:
    def add(self, *args: Any, **kwargs: Any) -> None:
        return None

    def record(self, *args: Any, **kwargs: Any) -> None:
        return None


try:
    import importlib

    _otel_metrics: Any = importlib.import_module("opentelemetry.metrics")

    _meter = _otel_metrics.get_meter("clinical_rag")
    verifier_items = _meter.create_counter(
        "verifier_items", description="Verified vs rejected recommendation items"
    )
    semantic_rejections = _meter.create_counter(
        "semantic_gate_rejections", description="Items removed by the semantic gate"
    )
    retrieval_candidates = _meter.create_histogram(
        "retrieval_candidates", description="Fused retrieval candidates per analysis"
    )
    generation_latency = _meter.create_histogram(
        "generation_latency_ms", unit="ms", description="Inference generation latency"
    )
    generation_tokens = _meter.create_counter(
        "generation_tokens", description="Tokens reported by the provider"
    )
except Exception:  # otel extra not installed
    verifier_items = semantic_rejections = generation_tokens = _Noop()
    retrieval_candidates = generation_latency = _Noop()


def record_verifier(accepted: int, rejected: int) -> None:
    if accepted:
        verifier_items.add(accepted, {"outcome": "verified"})
    if rejected:
        verifier_items.add(rejected, {"outcome": "rejected"})


def record_semantic_rejection(count: int) -> None:
    if count:
        semantic_rejections.add(count)


def record_generation(
    latency_ms: float, provider: str, model: str | None, meta: dict[str, Any]
) -> None:
    generation_latency.record(latency_ms, {"provider": provider})
    tokens = meta.get("total_tokens") or meta.get("completion_tokens")
    if isinstance(tokens, int) and tokens > 0:
        generation_tokens.add(
            tokens,
            {"provider": provider, "model": model or "unknown"},
        )
