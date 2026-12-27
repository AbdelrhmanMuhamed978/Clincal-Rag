from types import SimpleNamespace

import pytest

from app.core.errors import AppError, ServiceUnavailable
from app.services import analysis, inference
from app.services.inference import InferenceService


def _settings(**overrides):
    values = {
        "inference_mode": "hybrid",
        "llm_provider": "colab",
        "external_configured": True,
        "external_llm_model": "external-model",
        "external_llm_base_url": "https://example.invalid",
        "external_llm_api_key": "key",
        "external_llm_timeout_seconds": 10,
        "external_llm_max_tokens": 1000,
        "external_llm_session": "",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


async def test_auxiliary_provider_forces_colab_on_prem(monkeypatch):
    service = InferenceService.__new__(InferenceService)
    service.external = SimpleNamespace(configured=True)
    monkeypatch.setattr(
        inference,
        "get_settings",
        lambda: _settings(inference_mode="on_prem", llm_provider="external"),
    )
    assert service.auxiliary_provider("external") == "colab"
    assert service.auxiliary_provider(None) == "colab"


async def test_auxiliary_provider_respects_external_in_hybrid(monkeypatch):
    service = InferenceService.__new__(InferenceService)
    service.external = SimpleNamespace(configured=True)
    monkeypatch.setattr(
        inference,
        "get_settings",
        lambda: _settings(inference_mode="hybrid", llm_provider="external"),
    )
    assert service.auxiliary_provider("external") == "external"


async def test_generate_rejects_external_when_on_prem(monkeypatch):
    service = InferenceService.__new__(InferenceService)
    service.external = SimpleNamespace()
    monkeypatch.setattr(
        inference, "get_settings", lambda: _settings(inference_mode="on_prem")
    )
    with pytest.raises(ServiceUnavailable):
        await service.generate(provider="external", prompt="hi", max_tokens=10)


async def test_resolve_inference_choice_rejects_external_when_on_prem(monkeypatch):
    async def fake_workspace_settings(_db, _workspace_id):
        return {"llm": {"provider": "external", "model": "external-model"}}

    monkeypatch.setattr(
        analysis.workspaces_repo, "get_settings", fake_workspace_settings
    )
    monkeypatch.setattr(
        analysis, "get_settings", lambda: _settings(inference_mode="on_prem")
    )
    with pytest.raises(AppError, match="on-prem-only"):
        await analysis.resolve_inference_choice(None, workspace_id="ws-1")


async def test_resolve_inference_choice_allows_colab_when_on_prem(monkeypatch):
    async def fake_workspace_settings(_db, _workspace_id):
        return {"llm": {}}

    monkeypatch.setattr(
        analysis.workspaces_repo, "get_settings", fake_workspace_settings
    )
    monkeypatch.setattr(
        analysis, "get_settings", lambda: _settings(inference_mode="on_prem")
    )
    provider, model = await analysis.resolve_inference_choice(None, workspace_id="ws-1")
    assert provider == "colab"
    assert model is None


async def test_auxiliary_provider_respects_groq_in_hybrid(monkeypatch):
    service = InferenceService.__new__(InferenceService)
    service.external = SimpleNamespace(configured=True)
    service.groq = SimpleNamespace(configured=True)
    monkeypatch.setattr(
        inference,
        "get_settings",
        lambda: _settings(inference_mode="hybrid", llm_provider="groq"),
    )
    assert service.auxiliary_provider("groq") == "groq"


async def test_generate_routes_to_groq_provider(monkeypatch):
    calls = {}

    async def fake_generate(prompt, max_tokens, **kwargs):
        calls["prompt"] = prompt
        return "ok"

    service = InferenceService.__new__(InferenceService)
    service.groq = SimpleNamespace(generate=fake_generate)
    monkeypatch.setattr(
        inference, "get_settings", lambda: _settings(inference_mode="hybrid")
    )
    assert await service.generate(provider="groq", prompt="hi", max_tokens=10) == "ok"
    assert calls["prompt"] == "hi"


async def test_generate_rejects_groq_when_on_prem(monkeypatch):
    service = InferenceService.__new__(InferenceService)
    service.groq = SimpleNamespace()
    monkeypatch.setattr(
        inference, "get_settings", lambda: _settings(inference_mode="on_prem")
    )
    with pytest.raises(ServiceUnavailable, match="Groq"):
        await service.generate(provider="groq", prompt="hi", max_tokens=10)


def test_groq_profile_uses_provider_names_and_reasoning_support():
    from app.rag import model_registry

    settings = SimpleNamespace(
        groq_base_url="https://api.groq.com/openai/v1",
    )
    top = model_registry._groq_profile(
        "openai/gpt-oss-120b",
        settings,
        {"id": "openai/gpt-oss-120b", "name": "GPT OSS 120B", "supported_features": ["reasoning"]},
    )
    other = model_registry._groq_profile(
        "llama-3.3-70b-versatile", settings, {"id": "llama-3.3-70b-versatile"}
    )
    assert top.id == "openai/gpt-oss-120b"
    assert top.provider == "groq"
    assert top.name == "GPT OSS 120B"
    assert top.reasoningEfforts == ["low", "medium", "high"]
    assert other.reasoningEfforts == []
