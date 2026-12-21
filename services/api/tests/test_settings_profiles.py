"""Settings guard for embedder/reranker profiles and MIN_RERANK (Task E1)."""
from __future__ import annotations

import pytest

from app.core.config import Settings
from app.rag import embedder_profiles as profiles


def _settings(**overrides):
    values = {"_env_file": None}
    values.update(overrides)
    return Settings(**values)


def test_min_rerank_defaults_to_active_reranker_calibrated_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MIN_RERANK", raising=False)
    monkeypatch.delenv("RERANKER_PROFILE", raising=False)
    settings = _settings()
    assert settings.reranker_profile == "bge_reranker_large"
    assert settings.min_rerank == pytest.approx(
        profiles.get_reranker_profile().calibrated_min_score
    )
    assert settings.min_rerank == pytest.approx(0.30)


def test_explicit_env_override_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIN_RERANK", "0.44")
    monkeypatch.delenv("RERANKER_PROFILE", raising=False)
    settings = _settings()
    assert settings.min_rerank == pytest.approx(0.44)


def test_uncalibrated_profile_is_allowed_only_in_development(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MIN_RERANK", raising=False)
    monkeypatch.delenv("RERANKER_PROFILE", raising=False)
    dev = _settings(env="development", reranker_profile="bge_reranker_v2_m3")
    assert dev.min_rerank is None
    dev.validate_runtime()

    with pytest.raises(RuntimeError, match="MIN_RERANK"):
        _settings(
            env="production",
            jwt_secret="x" * 32,
            verifier_locked=True,
            reranker_profile="bge_reranker_v2_m3",
        )


def test_production_startup_fails_if_min_rerank_resolves_to_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MIN_RERANK", raising=False)
    settings = _settings(env="development", reranker_profile="bge_reranker_v2_m3")
    settings.env = "production"
    settings.jwt_secret = "x" * 32
    settings.verifier_locked = True
    with pytest.raises(RuntimeError, match="MIN_RERANK"):
        settings.validate_runtime()


def test_explicit_min_rerank_allows_uncalibrated_profile_in_production(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MIN_RERANK", raising=False)
    settings = _settings(
        env="production",
        jwt_secret="x" * 32,
        verifier_locked=True,
        reranker_profile="bge_reranker_v2_m3",
        min_rerank=0.55,
    )
    assert settings.min_rerank == pytest.approx(0.55)
    settings.validate_runtime()


def test_unknown_profile_ids_fail_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MIN_RERANK", raising=False)
    with pytest.raises(ValueError, match="Unknown embedder profile"):
        _settings(embedding_profile="nope")
    with pytest.raises(ValueError, match="Unknown reranker profile"):
        _settings(reranker_profile="nope")
