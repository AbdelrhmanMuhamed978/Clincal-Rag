"""Synthetic tests for the embedder/reranker profile registry (Task E1)."""
from __future__ import annotations

from dataclasses import replace

import pytest

from app.rag import embedder_profiles as profiles


def test_baseline_is_active_and_candidates_are_opt_in() -> None:
    baseline = profiles.get_embedder_profile()
    assert baseline.id == profiles.DEFAULT_EMBEDDER_ID == "pubmedbert_msmarco"
    assert baseline.status == "active"
    assert baseline.loader == "sentence_transformers"
    assert baseline.pooling == "mean"
    assert baseline.dimension == 768
    assert baseline.query_max_seq_length == 350
    assert baseline.document_max_seq_length == 350
    assert baseline.query_prefix == ""
    assert baseline.document_prefix == ""
    reranker = profiles.get_reranker_profile()
    assert reranker.id == profiles.DEFAULT_RERANKER_ID == "bge_reranker_large"
    assert reranker.status == "active"
    assert reranker.score_activation == "sigmoid"
    assert reranker.calibrated_min_score == 0.30
    assert reranker.loader == "cross_encoder"

    candidates = profiles.candidate_embedder_ids()
    assert "bge_large_en_v1_5" in candidates
    assert "medembed_large_v0_1" in candidates
    assert "medcpt" in candidates
    assert "bge_m3" in candidates
    assert "qwen3_embedding_0_6b" in candidates
    assert "bmretriever_410m" in candidates
    assert baseline.id not in candidates
    assert profiles.get_embedder_profile("bge_large_en_v1_5").status == "candidate"
    assert profiles.candidate_reranker_ids() == [
        "bge_reranker_v2_m3",
        "medcpt_cross_encoder",
    ]


def test_all_profiles_are_pinned_and_indexes_are_unique() -> None:
    revisions = set()
    index_names = set()
    fields = set()
    for profile in profiles.EMBEDDER_PROFILES.values():
        assert len(profile.query_revision) == 40
        assert len(profile.document_revision) == 40
        assert profile.vector_index_name not in index_names
        assert profile.embedding_field not in fields
        index_names.add(profile.vector_index_name)
        fields.add(profile.embedding_field)
        revisions.update({profile.query_revision, profile.document_revision})
        assert profile.trust_remote_code is False
    for profile in profiles.RERANKER_PROFILES.values():
        assert len(profile.revision) == 40
        assert profile.trust_remote_code is False
        revisions.add(profile.revision)
    # Known pinned hashes from the Hugging Face API at E1 time.
    assert profiles.get_embedder_profile("medcpt").query_revision == (
        "d83a36cc6b8e3a5c5e9d9d6ba156808c1643dcbc"
    )
    assert profiles.get_embedder_profile("medcpt").document_revision == (
        "d05a736da4bb84ee4057b7f7999485be6ed85465"
    )


def test_loader_and_pooling_choices_follow_model_cards() -> None:
    medcpt = profiles.get_embedder_profile("medcpt")
    assert medcpt.loader == "transformers"
    assert medcpt.pooling == "cls"
    assert medcpt.asymmetric
    assert medcpt.query_max_seq_length == 64
    assert medcpt.document_max_seq_length == 512

    qwen = profiles.get_embedder_profile("qwen3_embedding_0_6b")
    assert qwen.loader == "sentence_transformers"
    assert qwen.pooling == "last_token"
    assert qwen.padding_side == "left"
    assert qwen.query_prefix.startswith("Instruct: ")
    assert qwen.document_prefix == ""

    bm = profiles.get_embedder_profile("bmretriever_410m")
    assert bm.loader == "transformers"
    assert bm.pooling == "last_token"
    assert bm.append_eos is True
    assert bm.query_prefix.endswith("Query: ")
    assert bm.document_prefix.startswith("Represent this passage")

    medcpt_reranker = profiles.get_reranker_profile("medcpt_cross_encoder")
    assert medcpt_reranker.loader == "seq_classification"
    assert medcpt_reranker.calibrated_min_score is None


def test_prefix_handling_query_vs_document() -> None:
    bge = profiles.get_embedder_profile("bge_large_en_v1_5")
    assert profiles.apply_embedding_prefix(bge, "query", "sepsis") == (
        "Represent this sentence for searching relevant passages: sepsis"
    )
    assert profiles.apply_embedding_prefix(bge, "document", "sepsis") == "sepsis"
    qwen = profiles.get_embedder_profile("qwen3_embedding_0_6b")
    assert profiles.apply_embedding_prefix(qwen, "query", "sepsis") == (
        qwen.query_prefix + "sepsis"
    )
    assert profiles.apply_embedding_prefix(qwen, "document", "sepsis") == "sepsis"
    baseline = profiles.get_embedder_profile()
    assert profiles.apply_embedding_prefix(baseline, "query", "x") == "x"
    with pytest.raises(ValueError, match="mode must be one of"):
        profiles.apply_embedding_prefix(baseline, "other", "x")


def test_asymmetric_encoder_uses_query_and_document_models() -> None:
    medcpt = profiles.get_embedder_profile("medcpt")
    assert medcpt.model_for("query") == "ncbi/MedCPT-Query-Encoder"
    assert medcpt.model_for("document") == "ncbi/MedCPT-Article-Encoder"
    assert medcpt.revision_for("query") == medcpt.query_revision
    assert medcpt.revision_for("document") == medcpt.document_revision
    assert medcpt.max_length_for("query") == 64
    assert medcpt.max_length_for("document") == 512
    assert profiles.embedding_cache_key(medcpt, "query", "same text") != (
        profiles.embedding_cache_key(medcpt, "document", "same text")
    )


def test_embedding_cache_key_changes_for_every_component() -> None:
    profile = profiles.get_embedder_profile("bge_large_en_v1_5")
    base = profiles.embedding_cache_key(profile, "document", "sepsis")
    assert base == profiles.embedding_cache_key(profile, "document", "sepsis")
    variants = [
        replace(profile, document_model="other/model"),
        replace(profile, document_revision="0" * 40),
        profiles.embedding_cache_key(profile, "query", "sepsis"),
        replace(profile, document_prefix="prefix "),
        replace(profile, document_max_seq_length=256),
        replace(profile, dtype="fp32"),
        profiles.embedding_cache_key(profile, "document", "other text"),
        replace(profile, pooling="mean"),
        replace(profile, normalize=False),
    ]
    for variant in variants:
        key = variant if isinstance(variant, str) else profiles.embedding_cache_key(
            variant, "document", "sepsis"
        )
        assert key != base


def test_rerank_cache_key_changes_for_every_component() -> None:
    profile = profiles.get_reranker_profile("bge_reranker_large")
    base = profiles.rerank_cache_key(profile, "query", "document")
    assert base == profiles.rerank_cache_key(profile, "query", "document")
    variants = [
        profiles.rerank_cache_key(replace(profile, model="other/model"), "query", "document"),
        profiles.rerank_cache_key(replace(profile, revision="0" * 40), "query", "document"),
        profiles.rerank_cache_key(replace(profile, max_length=256), "query", "document"),
        profiles.rerank_cache_key(replace(profile, dtype="fp32"), "query", "document"),
        profiles.rerank_cache_key(
            replace(profile, input_format="{query}\n{document}"), "query", "document"
        ),
        profiles.rerank_cache_key(
            replace(profile, score_activation="none"), "query", "document"
        ),
        profiles.rerank_cache_key(profile, "other query", "document"),
        profiles.rerank_cache_key(profile, "query", "other document"),
    ]
    assert all(key != base for key in variants)


def test_rerank_input_format_pair_and_template() -> None:
    pair_profile = profiles.get_reranker_profile("bge_reranker_large")
    assert profiles.format_rerank_input(pair_profile, "q", "d") == ("q", "d")
    template = replace(pair_profile, input_format="{query}\n{document}")
    assert profiles.format_rerank_input(template, "q", "d") == "q\nd"


def test_pickle_allowlist_is_explicit() -> None:
    assert profiles.PICKLE_WEIGHT_ALLOWLIST == frozenset(
        {"pubmedbert_msmarco", "bge_m3", "medcpt_cross_encoder"}
    )
    assert "bge_large_en_v1_5" not in profiles.PICKLE_WEIGHT_ALLOWLIST
    assert profiles.TRUST_REMOTE_CODE_ALLOWLIST == frozenset()


def test_unknown_profile_raises() -> None:
    with pytest.raises(KeyError, match="Unknown embedder profile"):
        profiles.get_embedder_profile("does_not_exist")
    with pytest.raises(KeyError, match="Unknown reranker profile"):
        profiles.get_reranker_profile("does_not_exist")


def test_inference_image_copies_the_canonical_registry() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    canonical = root / "services" / "api" / "app" / "rag" / "embedder_profiles.py"
    copies = sorted(
        path
        for path in root.rglob("embedder_profiles.py")
        if ".venv" not in path.parts and "node_modules" not in path.parts
    )
    assert copies == [canonical], f"duplicate registry copies found: {copies}"
    dockerfile = (
        root / "services" / "inference" / "Dockerfile"
    ).read_text(encoding="utf-8")
    assert (
        "COPY services/api/app/rag/embedder_profiles.py "
        "/app/api/app/rag/embedder_profiles.py" in dockerfile
    )
    dockerignore = (
        root / "services" / "inference" / "Dockerfile.dockerignore"
    ).read_text(encoding="utf-8")
    assert "!services/api/app/rag/embedder_profiles.py" in dockerignore
    compose = (root / "infra" / "docker-compose.gpu.yml").read_text(encoding="utf-8")
    assert "dockerfile: services/inference/Dockerfile" in compose
    assert "context: .." in compose
