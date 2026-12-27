import asyncio
from types import SimpleNamespace

import pytest

from app.rag import model_registry


def _settings(**overrides):
    values = {
        "groq_base_url": "https://api.groq.com/openai/v1",
        "groq_api_key": "test-key",
        "groq_configured": True,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _item(model_id, **overrides):
    data = {
        "id": model_id,
        "object": "model",
        "active": True,
        "context_window": 131_072,
        "max_completion_tokens": 32_768,
        "input_modalities": ["text"],
        "output_modalities": ["text"],
        "pricing": {"prompt": "0.00000015", "completion": "0.0000006", "input_cache_read": "0.000000075"},
        "supported_features": ["tools", "json_mode", "reasoning"],
    }
    data.update(overrides)
    return data


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class _FakeClient:
    def __init__(self, payload=None, error=None):
        self.payload = payload
        self.error = error
        self.calls = 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return False

    async def get(self, url, headers=None):
        self.calls += 1
        if self.error:
            raise self.error
        return _FakeResponse(self.payload)


@pytest.fixture(autouse=True)
def _clear_cache():
    model_registry._GROQ_CACHE.clear()
    yield
    model_registry._GROQ_CACHE.clear()


def test_fetch_groq_models_uses_live_catalog(monkeypatch):
    payload = {
        "data": [
            _item("allam-2-7b", context_window=4096, max_completion_tokens=4096, supported_features=[]),
            _item("whisper-large-v3", input_modalities=["audio"], context_window=448),
            _item("canopylabs/orpheus-v1-english", output_modalities=["audio"], context_window=4000),
            _item("meta-llama/llama-prompt-guard-2-22m", context_window=512),
            _item("openai/gpt-oss-20b"),
            _item(
                "openai/gpt-oss-120b",
                name="GPT OSS 120B",
                max_completion_tokens=65_536,
                supported_features=["tools", "structured_outputs", "reasoning"],
            ),
        ]
    }
    client = _FakeClient(payload)
    monkeypatch.setattr(model_registry.httpx, "AsyncClient", lambda *a, **k: client)

    profiles = asyncio.run(model_registry.fetch_groq_models(_settings()))
    ids = [profile.id for profile in profiles]

    assert ids == ["allam-2-7b", "openai/gpt-oss-20b", "openai/gpt-oss-120b"]
    by_id = {profile.id: profile for profile in profiles}
    top = by_id["openai/gpt-oss-120b"]
    assert top.provider == "groq"
    assert top.name == "GPT OSS 120B"
    assert top.contextWindow == 131_072
    assert top.maxOutput == 65_536
    assert top.reasoningEfforts == ["low", "medium", "high"]
    assert top.supportsTools is True
    assert top.supportsStructuredOutput is True
    assert top.inputCostPerM == pytest.approx(0.15)
    assert top.cacheReadCostPerM == pytest.approx(0.075)
    small = by_id["allam-2-7b"]
    assert small.reasoningEfforts == []
    assert small.supportsTools is False


def test_fetch_groq_models_caches_results(monkeypatch):
    client = _FakeClient({"data": [_item("openai/gpt-oss-120b")]})
    monkeypatch.setattr(model_registry.httpx, "AsyncClient", lambda *a, **k: client)

    settings = _settings()
    asyncio.run(model_registry.fetch_groq_models(settings))
    asyncio.run(model_registry.fetch_groq_models(settings))

    assert client.calls == 1


def test_fetch_groq_models_failure_returns_empty_with_error_not_fallback(monkeypatch):
    client = _FakeClient(error=RuntimeError("network down"))
    monkeypatch.setattr(model_registry.httpx, "AsyncClient", lambda *a, **k: client)
    model_registry._CATALOG_ERRORS["groq"] = None

    profiles = asyncio.run(model_registry.fetch_groq_models(_settings()))
    assert profiles == []
    assert "GET /v1/models failed" in (model_registry.catalog_error("groq") or "")


def test_fetch_groq_models_returns_empty_when_unconfigured():
    profiles = asyncio.run(
        model_registry.fetch_groq_models(_settings(groq_configured=False))
    )
    assert profiles == []


def test_external_catalog_uses_live_models_with_configured_order(monkeypatch):
    payload = {
        "data": [
            {"id": "tiny-model", "object": "model", "type": "chat"},
            {"id": "embed-model", "object": "model", "type": "embedding"},
            {"id": "big-model", "object": "model", "type": "chat"},
            {"id": "mid-model", "object": "model", "type": "chat"},
        ]
    }
    monkeypatch.setattr(
        model_registry.httpx, "AsyncClient", lambda *a, **k: _FakeClient(payload)
    )
    settings = SimpleNamespace(
        external_configured=True,
        external_llm_base_url="https://example.invalid/v1",
        external_llm_api_key="key",
        external_llm_session="",
        external_model_profiles="",
    )
    model_registry._CACHE.clear()
    profiles = asyncio.run(model_registry.fetch_provider_models(settings))
    ids = [profile.id for profile in profiles]
    assert ids == ["tiny-model", "big-model", "mid-model"]
    model_registry._CACHE.clear()