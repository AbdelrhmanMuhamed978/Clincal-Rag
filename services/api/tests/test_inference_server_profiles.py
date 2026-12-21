"""Synthetic tests for services/inference/server.py profile behavior (Task E1).

No real model is loaded: model builders are replaced with fakes.  This keeps
the tests offline and fast while exercising lazy loading, LRU eviction,
prefixes, asymmetric encoders, dimension checks, health and VRAM reporting.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.rag import embedder_profiles as profiles

ROOT = Path(__file__).resolve().parents[3]
SERVER_PATH = ROOT / "services" / "inference" / "server.py"


def _load_server():
    spec = importlib.util.spec_from_file_location("inference_server_e1", SERVER_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["inference_server_e1"] = module
    spec.loader.exec_module(module)
    return module


server = _load_server()
server.INFERENCE_TOKEN = "test-token"
HEADERS = {"X-Inference-Token": "test-token"}


class FakeSTModel:
    def __init__(self, profile: profiles.EmbedderProfile) -> None:
        self.profile = profile
        self.max_seq_length: int | None = None
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def encode(self, inputs: list[str], **kwargs: Any) -> list[list[float]]:
        self.calls.append((list(inputs), dict(kwargs)))
        return [[1.0] * self.profile.dimension for _ in inputs]


class FakeCrossEncoder:
    def __init__(self, profile: profiles.RerankerProfile) -> None:
        self.profile = profile
        self.calls: list[tuple[list[tuple[str, str]], int | None]] = []

    def predict(
        self,
        pairs: list[tuple[str, str]],
        batch_size: int | None = None,
        show_progress_bar: bool | None = None,
    ) -> list[float]:
        self.calls.append((list(pairs), batch_size))
        return [0.0, 2.0][: len(pairs)] if len(pairs) <= 2 else [0.0] * len(pairs)


@pytest.fixture()
def env(monkeypatch: pytest.MonkeyPatch):
    server._loaded_models.clear()
    server._file_cache.clear()
    server._peak_vram_mb = 0.0
    monkeypatch.setattr(server, "MAX_LOADED_MODELS", 2)
    monkeypatch.setattr(server, "_device", lambda: "cpu")
    monkeypatch.setattr(server, "_weights_for", lambda *args, **kwargs: True)
    built_embedders: list[dict[str, Any]] = []
    built_rerankers: list[dict[str, Any]] = []

    def fake_build_embedder(profile, mode, device, use_safetensors):
        built_embedders.append(
            {
                "id": profile.id,
                "mode": mode,
                "model": profile.model_for(mode),
                "revision": profile.revision_for(mode),
                "use_safetensors": use_safetensors,
                "loader": profile.loader,
            }
        )
        if profile.loader == "sentence_transformers":
            return {"model": FakeSTModel(profile)}
        return {"model": object(), "tokenizer": object()}

    def fake_build_reranker(profile, device, use_safetensors):
        built_rerankers.append(
            {
                "id": profile.id,
                "model": profile.model,
                "revision": profile.revision,
                "use_safetensors": use_safetensors,
                "loader": profile.loader,
            }
        )
        if profile.loader == "cross_encoder":
            return {"model": FakeCrossEncoder(profile)}
        return {"model": object(), "tokenizer": object()}

    transform_calls: list[dict[str, Any]] = []

    def fake_encode_transformers(profile, mode, entry, inputs):
        transform_calls.append(
            {"id": profile.id, "mode": mode, "inputs": list(inputs)}
        )
        return [[0.5] * profile.dimension for _ in inputs]

    monkeypatch.setattr(server, "_build_embedder", fake_build_embedder)
    monkeypatch.setattr(server, "_build_reranker", fake_build_reranker)
    monkeypatch.setattr(server, "_encode_transformers", fake_encode_transformers)
    client = TestClient(server.app, headers=HEADERS)
    yield {
        "client": client,
        "embedders": built_embedders,
        "rerankers": built_rerankers,
        "transform_calls": transform_calls,
    }
    server._loaded_models.clear()
    server._file_cache.clear()
    server._peak_vram_mb = 0.0


def test_default_embed_is_baseline_lazy_and_reports_revision(env) -> None:
    client = env["client"]
    health = client.get("/health").json()
    assert health["active"]["embedder"] == "pubmedbert_msmarco"
    assert health["active"]["reranker"] == "bge_reranker_large"
    assert health["embedders"]["pubmedbert_msmarco"]["loaded"] is False
    assert env["embedders"] == []
    baseline = profiles.get_embedder_profile()
    assert health["embedders"]["pubmedbert_msmarco"]["query_model"] == (
        baseline.query_model
    )
    assert health["embedders"]["pubmedbert_msmarco"]["query_revision"] == (
        baseline.query_revision
    )
    assert health["rerankers"]["bge_reranker_large"]["revision"] == (
        profiles.get_reranker_profile().revision
    )

    response = client.post("/embed", json={"texts": ["hello"]})
    assert response.status_code == 200
    data = response.json()
    assert data["embedder_id"] == "pubmedbert_msmarco"
    assert data["model"] == baseline.document_model
    assert data["revision"] == baseline.document_revision
    assert data["dim"] == 768
    assert data["mode"] == "document"
    assert len(data["vectors"][0]) == 768
    assert env["embedders"][0]["model"] == baseline.document_model
    assert env["embedders"][0]["revision"] == baseline.document_revision

    health_after = client.get("/health").json()
    assert health_after["embedders"]["pubmedbert_msmarco"]["loaded"] is True
    assert health_after["loaded"]["embedder"] is True
    assert health_after["loaded_models"][0]["id"] == "pubmedbert_msmarco"


def test_prefix_is_applied_by_mode(env) -> None:
    client = env["client"]
    bge = profiles.get_embedder_profile("bge_large_en_v1_5")
    response = client.post(
        "/embed",
        json={
            "texts": ["sepsis"],
            "mode": "query",
            "embedder_id": "bge_large_en_v1_5",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["model"] == bge.query_model
    assert data["revision"] == bge.query_revision
    assert data["dim"] == 1024
    assert data["mode"] == "query"
    entry = server._loaded_models[("embedder", "bge_large_en_v1_5")]
    calls = entry["model"].calls
    assert calls[0][0] == [bge.query_prefix + "sepsis"]
    assert calls[0][1]["normalize_embeddings"] is True
    assert entry["model"].max_seq_length == 512

    response = client.post(
        "/embed",
        json={"texts": ["sepsis"], "embedder_id": "bge_large_en_v1_5"},
    )
    assert response.status_code == 200
    calls = entry["model"].calls
    assert calls[1][0] == ["sepsis"]
    assert response.json()["mode"] == "document"


def test_asymmetric_medcpt_uses_query_and_document_models(env) -> None:
    client = env["client"]
    medcpt = profiles.get_embedder_profile("medcpt")
    query = client.post(
        "/embed",
        json={"texts": ["question"], "mode": "query", "embedder_id": "medcpt"},
    )
    assert query.status_code == 200
    qdata = query.json()
    assert qdata["model"] == medcpt.query_model
    assert qdata["revision"] == medcpt.query_revision
    assert qdata["dim"] == 768

    document = client.post(
        "/embed",
        json={"texts": ["passage"], "mode": "document", "embedder_id": "medcpt"},
    )
    assert document.status_code == 200
    ddata = document.json()
    assert ddata["model"] == medcpt.document_model
    assert ddata["revision"] == medcpt.document_revision
    assert env["transform_calls"][0] == {
        "id": "medcpt",
        "mode": "query",
        "inputs": ["question"],
    }
    assert env["transform_calls"][1] == {
        "id": "medcpt",
        "mode": "document",
        "inputs": ["passage"],
    }
    # Both asymmetric halves are loaded under separate keys.
    health = client.get("/health").json()
    assert health["embedders"]["medcpt"]["loaded"] is True
    loaded_ids = {(m["id"], m["mode"]) for m in health["loaded_models"]}
    assert ("medcpt", "query") in loaded_ids
    assert ("medcpt", "document") in loaded_ids


def test_dimension_mismatch_is_rejected(env, monkeypatch: pytest.MonkeyPatch) -> None:
    client = env["client"]
    monkeypatch.setattr(
        server, "_encode_embedder", lambda profile, mode, entry, texts: [[1.0]]
    )
    response = client.post("/embed", json={"texts": ["x"]})
    assert response.status_code == 502
    assert "dimension mismatch" in response.json()["detail"]


def test_profile_switching_and_unknown_profile(env) -> None:
    client = env["client"]
    assert client.post(
        "/embed", json={"texts": ["x"], "embedder_id": "missing"}
    ).status_code == 404
    # Candidate is not loaded until requested explicitly.
    health = client.get("/health").json()
    assert health["embedders"]["medembed_large_v0_1"]["loaded"] is False
    response = client.post(
        "/embed",
        json={"texts": ["x"], "embedder_id": "medembed_large_v0_1"},
    )
    assert response.status_code == 200
    assert response.json()["embedder_id"] == "medembed_large_v0_1"
    health = client.get("/health").json()
    assert health["embedders"]["medembed_large_v0_1"]["loaded"] is True
    # Default request still uses the baseline, not the last candidate.
    default = client.post("/embed", json={"texts": ["x"]})
    assert default.json()["embedder_id"] == "pubmedbert_msmarco"


def test_lru_eviction_and_explicit_unload(env, monkeypatch: pytest.MonkeyPatch) -> None:
    client = env["client"]
    monkeypatch.setattr(server, "MAX_LOADED_MODELS", 2)
    for embedder_id in ("pubmedbert_msmarco", "bge_large_en_v1_5", "medembed_large_v0_1"):
        response = client.post(
            "/embed", json={"texts": ["x"], "embedder_id": embedder_id}
        )
        assert response.status_code == 200
    health = client.get("/health").json()
    loaded = {item["id"] for item in health["loaded_models"]}
    assert loaded == {"bge_large_en_v1_5", "medembed_large_v0_1"}
    assert health["embedders"]["pubmedbert_msmarco"]["loaded"] is False

    unload = client.post(
        "/unload", json={"kind": "embedder", "id": "bge_large_en_v1_5"}
    )
    assert unload.status_code == 200
    body = unload.json()
    assert body["unloaded"] == [
        {"kind": "embedder", "id": "bge_large_en_v1_5", "mode": None}
    ]
    assert [item["id"] for item in body["loaded"]] == ["medembed_large_v0_1"]

    unload_all = client.post("/unload", json={"kind": "all"})
    assert unload_all.json()["loaded"] == []
    assert client.get("/health").json()["loaded"]["embedder"] is False


def test_rerank_uses_profile_activation_and_revision(env) -> None:
    client = env["client"]
    baseline = profiles.get_reranker_profile()
    response = client.post(
        "/rerank", json={"query": "q", "documents": ["d1", "d2"]}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["reranker_id"] == "bge_reranker_large"
    assert data["model"] == baseline.model
    assert data["revision"] == baseline.revision
    assert data["score_activation"] == "sigmoid"
    assert data["scores"] == pytest.approx(
        [0.5, 1.0 / (1.0 + math.exp(-2.0))]
    )
    entry = server._loaded_models[("reranker", "bge_reranker_large")]
    assert entry["model"].calls[0][1] == baseline.batch_size

    candidate = client.post(
        "/rerank",
        json={
            "query": "q",
            "documents": ["d"],
            "reranker_id": "bge_reranker_v2_m3",
        },
    )
    assert candidate.status_code == 200
    cdata = candidate.json()
    assert cdata["reranker_id"] == "bge_reranker_v2_m3"
    assert cdata["model"] == "BAAI/bge-reranker-v2-m3"
    assert cdata["revision"] == profiles.get_reranker_profile(
        "bge_reranker_v2_m3"
    ).revision
    assert client.post(
        "/rerank",
        json={"query": "q", "documents": ["d"], "reranker_id": "missing"},
    ).status_code == 404


def test_health_reports_peak_vram_and_does_not_load(env, monkeypatch) -> None:
    client = env["client"]
    monkeypatch.setattr(server, "_reset_peak_vram", lambda: None)
    monkeypatch.setattr(server, "_read_peak_vram_mb", lambda: 321.5)
    monkeypatch.setattr(server, "_read_allocated_vram_mb", lambda: 100.0)
    response = client.post("/embed", json={"texts": ["x"]})
    assert response.status_code == 200
    assert response.json()["peak_vram_mb"] == 321.5
    health = client.get("/health").json()
    assert health["peak_vram_mb"] == 321.5
    assert health["vram_allocated_mb"] == 100.0
    assert health["max_loaded_models"] == 2

    # Health must never trigger a model load.
    server._loaded_models.clear()
    monkeypatch.setattr(
        server, "_build_embedder", lambda *a, **k: (_ for _ in ()).throw(AssertionError("loaded"))
    )
    assert client.get("/health").status_code == 200


def test_weights_safetensors_only_and_pickle_allowlist() -> None:
    assert server.weights_use_safetensors(
        "bge_large_en_v1_5", ["model.safetensors", "pytorch_model.bin"]
    ) is True
    with pytest.raises(HTTPException) as exc:
        server.weights_use_safetensors("bge_large_en_v1_5", ["pytorch_model.bin"])
    assert exc.value.status_code == 403
    assert "Refusing pickle weights" in exc.value.detail
    assert server.weights_use_safetensors(
        "pubmedbert_msmarco", ["pytorch_model.bin"]
    ) is False
    assert server.weights_use_safetensors("bge_m3", ["pytorch_model.bin"]) is False
    with pytest.raises(HTTPException) as no_weights:
        server.weights_use_safetensors("bge_large_en_v1_5", ["README.md"])
    assert no_weights.value.status_code == 502


def test_trust_remote_code_is_refused_unless_allowlisted(monkeypatch) -> None:
    profile = profiles.EmbedderProfile(
        id="remote_candidate",
        query_model="x",
        document_model="x",
        query_revision="0" * 40,
        document_revision="0" * 40,
        query_max_seq_length=10,
        document_max_seq_length=10,
        pooling="mean",
        dimension=4,
        trust_remote_code=True,
    )
    with pytest.raises(HTTPException) as exc:
        server.check_trust_remote_code(profile)
    assert exc.value.status_code == 403
    monkeypatch.setattr(
        server, "TRUST_REMOTE_CODE_ALLOWLIST", frozenset({"remote_candidate"})
    )
    server.check_trust_remote_code(profile)


def test_health_reports_external_llm_when_generation_is_disabled(env, monkeypatch) -> None:
    client = env["client"]
    monkeypatch.setattr(server, "USE_VLLM", False)
    monkeypatch.setattr(server, "OLLAMA_BASE_URL", "")
    assert client.get("/health").json()["llm_model"] == "external"
    monkeypatch.setattr(server, "OLLAMA_BASE_URL", "http://host.docker.internal:11434")
    monkeypatch.setattr(server, "OLLAMA_MODEL", "qwen3:4b")
    assert client.get("/health").json()["llm_model"] == "qwen3:4b"
    monkeypatch.setattr(server, "OLLAMA_BASE_URL", "")
    monkeypatch.setattr(server, "USE_VLLM", True)
    assert client.get("/health").json()["llm_model"] == server.LLM_MODEL
