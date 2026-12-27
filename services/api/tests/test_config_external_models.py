"""External model discovery: live /models only, no hardcoded fallback models."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from app.core.config import Settings
from app.rag import model_registry


def _settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)  # type: ignore[arg-type]


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


class _FakeClient:
    def __init__(self, payload: dict | None = None, error: Exception | None = None) -> None:
        self.payload = payload or {"data": []}
        self.error = error
        self.calls = 0

    async def __aenter__(self) -> _FakeClient:
        return self

    async def __aexit__(self, *args: object) -> bool:
        return False

    async def get(self, *args: object, **kwargs: object) -> _FakeResponse:
        self.calls += 1
        if self.error:
            raise self.error
        return _FakeResponse(self.payload)


def _external_settings(**overrides: object) -> SimpleNamespace:
    values = {
        "external_configured": True,
        "external_llm_base_url": "https://example.invalid/v1",
        "external_llm_api_key": "test-key",
        "external_llm_session": "",
        "external_model_profiles": "",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_no_hardcoded_external_model_defaults() -> None:
    settings = _settings()
    assert not hasattr(settings, "external_llm_model")
    assert not hasattr(settings, "external_llm_models")
    assert not hasattr(settings, "groq_model")
    assert not hasattr(settings, "groq_models")


def test_provider_catalog_is_live_and_filters_non_chat_models(monkeypatch) -> None:
    payload = {
        "data": [
            {"id": "model-a", "object": "model", "type": "chat"},
            {"id": "text-embedding-3", "object": "model", "type": "embedding"},
            {"id": "model-b", "object": "model"},
            {"id": "model-c", "object": "model", "type": "chat"},
        ]
    }
    client = _FakeClient(payload)
    monkeypatch.setattr(model_registry.httpx, "AsyncClient", lambda *a, **k: client)
    model_registry._CACHE.clear()
    profiles = asyncio.run(model_registry.fetch_provider_models(_external_settings()))
    assert [profile.id for profile in profiles] == ["model-a", "model-b", "model-c"]
    assert model_registry.catalog_error("external") is None


def test_provider_catalog_failure_returns_empty_with_error_not_fallback(monkeypatch) -> None:
    client = _FakeClient(error=RuntimeError("GET /models DNS failed"))
    monkeypatch.setattr(model_registry.httpx, "AsyncClient", lambda *a, **k: client)
    model_registry._CACHE.clear()
    profiles = asyncio.run(model_registry.fetch_provider_models(_external_settings()))
    assert profiles == []
    assert "GET /v1/models failed" in (model_registry.catalog_error("external") or "")


def test_unconfigured_provider_returns_empty_with_honest_error() -> None:
    model_registry._CATALOG_ERRORS["external"] = None
    profiles = asyncio.run(
        model_registry.fetch_provider_models(_external_settings(external_configured=False))
    )
    assert profiles == []
    assert "not configured" in (model_registry.catalog_error("external") or "").lower()
