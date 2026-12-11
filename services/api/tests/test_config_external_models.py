"""Behaviour of EXTERNAL_LLM_MODELS, including the meaning of an empty value."""
from __future__ import annotations

from app.core.config import Settings
from app.rag import model_registry


def _settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)  # type: ignore[arg-type]


def test_empty_external_models_means_provider_order() -> None:
    settings = _settings(external_llm_models="")
    assert settings.external_models == []


def test_external_models_are_parsed_and_trimmed() -> None:
    settings = _settings(external_llm_models=" gpt-4.1-mini, gpt-4o ,, ")
    assert settings.external_models == ["gpt-4.1-mini", "gpt-4o"]


def test_empty_external_models_falls_back_to_single_static_model() -> None:
    settings = _settings(
        external_llm_models="",
        external_llm_model="gpt-4.1-mini",
    )
    assert [profile.id for profile in model_registry.configured_models(settings)] == [
        "gpt-4.1-mini"
    ]


def test_configured_models_respects_preferred_order() -> None:
    settings = _settings(
        external_llm_models="gpt-4o,gpt-4.1-mini",
        external_llm_model="gpt-4.1-mini",
    )
    assert [profile.id for profile in model_registry.configured_models(settings)] == [
        "gpt-4o",
        "gpt-4.1-mini",
    ]


class _FakeResponse:
    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, list[dict[str, str]]]:
        return {"data": [{"id": "gpt-4.1"}, {"id": "gpt-4o"}, {"id": "gpt-4o-mini"}]}


class _FakeClient:
    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    async def __aenter__(self) -> _FakeClient:
        return self

    async def __aexit__(self, *args: object) -> bool:
        return False

    async def get(self, *args: object, **kwargs: object) -> _FakeResponse:
        return _FakeResponse()


async def test_empty_external_models_keeps_provider_order(monkeypatch) -> None:
    # Live provider path: an empty list means no filter and no reordering.
    settings = _settings(external_llm_models="", external_llm_api_key="test-key")
    monkeypatch.setattr(model_registry.httpx, "AsyncClient", _FakeClient)
    model_registry._CACHE.clear()
    profiles = await model_registry.fetch_provider_models(settings, refresh=True)
    assert [profile.id for profile in profiles] == ["gpt-4.1", "gpt-4o", "gpt-4o-mini"]
