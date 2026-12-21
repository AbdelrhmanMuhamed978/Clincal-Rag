"""Synthetic tests for profile-aware Colab client behavior (Task E1)."""
from __future__ import annotations

import asyncio
import math
from typing import Any

import pytest

from app.services.inference import ColabProvider, InferenceError


def _provider() -> ColabProvider:
    provider = ColabProvider.__new__(ColabProvider)
    provider.base_url = "https://inference.test"
    provider.token = "tok"
    provider.timeout = 10.0
    provider.default_context_window = 8192
    provider.default_max_output = 2048
    provider._health_at = 0.0
    provider._health_data = None
    return provider


def test_embed_sends_mode_and_profile_id_and_checks_dimension() -> None:
    calls: list[tuple[str, str, dict[str, Any] | None]] = []

    async def fake_request(method, path, payload=None, timeout=None):
        calls.append((method, path, payload))
        assert path == "/embed"
        embedder_id = payload.get("embedder_id") or "pubmedbert_msmarco"
        dim = 768 if embedder_id in ("pubmedbert_msmarco", "medcpt") else 1024
        return {
            "vectors": [[0.25] * dim for _ in payload["texts"]],
            "embedder_id": embedder_id,
            "dim": dim,
        }

    provider = _provider()
    provider._request = fake_request
    vectors = asyncio.run(provider.embed(["a", "b"]))
    assert len(vectors) == 2 and len(vectors[0]) == 768
    assert calls[-1][2] == {"texts": ["a", "b"], "mode": "document"}

    asyncio.run(provider.embed(["q"], mode="query", embedder_id="bge_large_en_v1_5"))
    assert calls[-1][2] == {
        "texts": ["q"],
        "mode": "query",
        "embedder_id": "bge_large_en_v1_5",
    }

    asyncio.run(provider.embed(["q"], embedder_id="medcpt"))
    assert calls[-1][2]["embedder_id"] == "medcpt"


def test_embed_rejects_dimension_and_profile_mismatch() -> None:
    async def wrong_dim(method, path, payload=None, timeout=None):
        return {"vectors": [[0.0] * 1024], "dim": 1024}

    provider = _provider()
    provider._request = wrong_dim
    with pytest.raises(InferenceError, match="dimension mismatch"):
        asyncio.run(provider.embed(["a"]))

    async def wrong_profile(method, path, payload=None, timeout=None):
        return {
            "vectors": [[0.0] * 768],
            "dim": 768,
            "embedder_id": "bge_large_en_v1_5",
        }

    provider._request = wrong_profile
    with pytest.raises(InferenceError, match="profile mismatch"):
        asyncio.run(provider.embed(["a"]))


def test_rerank_honours_server_activation_and_legacy_sigmoid() -> None:
    calls: list[dict[str, Any] | None] = []

    async def activated(method, path, payload=None, timeout=None):
        calls.append(payload)
        return {
            "scores": [-3.0, 2.0],
            "score_activation": "none",
            "reranker_id": payload.get("reranker_id"),
        }

    provider = _provider()
    provider._request = activated
    scores = asyncio.run(
        provider.rerank("q", ["d1", "d2"], reranker_id="bge_reranker_v2_m3")
    )
    assert scores == [-3.0, 2.0]
    assert calls[-1] == {
        "query": "q",
        "documents": ["d1", "d2"],
        "reranker_id": "bge_reranker_v2_m3",
    }

    async def legacy(method, path, payload=None, timeout=None):
        return {"scores": [-1.0, 2.0]}

    provider._request = legacy
    scores = asyncio.run(provider.rerank("q", ["d1", "d2"]))
    assert scores == pytest.approx(
        [1 / (1 + math.exp(1)), 1 / (1 + math.exp(-2))]
    )

    async def sigmoid_named(method, path, payload=None, timeout=None):
        return {"scores": [0.25, 0.75], "score_activation": "sigmoid"}

    provider._request = sigmoid_named
    assert asyncio.run(provider.rerank("q", ["d1", "d2"])) == [0.25, 0.75]


def test_rerank_batches_at_64_and_passes_reranker_id() -> None:
    payloads: list[dict[str, Any]] = []

    async def fake_request(method, path, payload=None, timeout=None):
        payloads.append(payload)
        return {
            "scores": [0.5] * len(payload["documents"]),
            "score_activation": "sigmoid",
        }

    provider = _provider()
    provider._request = fake_request
    docs = [f"doc {index}" for index in range(130)]
    scores = asyncio.run(provider.rerank("q", docs, reranker_id="medcpt_cross_encoder"))
    assert len(scores) == 130
    assert [len(payload["documents"]) for payload in payloads] == [64, 64, 2]
    assert all(
        payload["reranker_id"] == "medcpt_cross_encoder" for payload in payloads
    )


def test_health_exposes_profile_and_vram_fields() -> None:
    async def fake_request(method, path, payload=None, timeout=None):
        assert path == "/health"
        return {
            "ok": True,
            "llm_model": "Qwen/Qwen3-4B-Instruct-2507",
            "device": "cuda",
            "max_model_len": 8192,
            "embedding_model": "pritamdeka/S-PubMedBert-MS-MARCO",
            "reranker_model": "BAAI/bge-reranker-large",
            "embedders": {"pubmedbert_msmarco": {"revision": "abc", "loaded": True}},
            "rerankers": {"bge_reranker_large": {"revision": "def", "loaded": True}},
            "active": {
                "embedder": "pubmedbert_msmarco",
                "reranker": "bge_reranker_large",
            },
            "peak_vram_mb": 1234.5,
            "max_loaded_models": 2,
            "loaded": {"embedder": True, "reranker": True, "engine": False},
        }

    provider = _provider()
    provider._request = fake_request
    health = asyncio.run(provider.health())
    assert health["ok"] is True
    assert health["embeddingModel"] == "pritamdeka/S-PubMedBert-MS-MARCO"
    assert health["embedders"]["pubmedbert_msmarco"]["loaded"] is True
    assert health["rerankers"]["bge_reranker_large"]["revision"] == "def"
    assert health["activeProfiles"] == {
        "embedder": "pubmedbert_msmarco",
        "reranker": "bge_reranker_large",
    }
    assert health["peakVramMb"] == 1234.5
    assert health["maxLoadedModels"] == 2
