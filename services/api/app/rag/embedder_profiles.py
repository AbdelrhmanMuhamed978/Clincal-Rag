"""Embedder and reranker profile registry (Task E1).

Single source of truth for model identity, loading path, pooling, prefixes,
precision and cache keys.  This module is pure standard library on purpose:
``services/inference/server.py`` imports it directly (the Docker image copies
this exact file, and a test asserts there is no divergent copy) so the API and
the inference server can never disagree about a profile.

Profiles are immutable and pinned to an exact Hugging Face commit revision.
``status="active"`` marks the baseline profile used when a request does not
name a profile; ``status="candidate"`` profiles load only when explicitly
requested by id (bake-off / evaluation).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Literal

EmbedderLoader = Literal["sentence_transformers", "transformers"]
RerankerLoader = Literal["cross_encoder", "seq_classification"]
Pooling = Literal["mean", "cls", "last_token"]
Dtype = Literal["fp16", "bf16", "fp32"]
Status = Literal["active", "candidate"]
ScoreActivation = Literal["none", "sigmoid"]
PaddingSide = Literal["left", "right"]

EMBED_MODES = ("query", "document")

# Profiles whose repositories only publish pickle (.bin/.pt) weights.  Loading
# pickle weights is refused unless the profile id is listed here.  These are
# the two pre-existing/required official repositories without safetensors:
# the baseline embedder, BAAI/bge-m3, and the official NCBI MedCPT reranker.
PICKLE_WEIGHT_ALLOWLIST: frozenset[str] = frozenset(
    {"pubmedbert_msmarco", "bge_m3", "medcpt_cross_encoder"}
)

# No current candidate requires remote code; anything that did would be
# skipped unless explicitly listed here.
TRUST_REMOTE_CODE_ALLOWLIST: frozenset[str] = frozenset()


@dataclass(frozen=True)
class EmbedderProfile:
    id: str
    query_model: str
    document_model: str
    query_revision: str
    document_revision: str
    query_max_seq_length: int
    document_max_seq_length: int
    pooling: Pooling
    dimension: int
    query_prefix: str = ""
    document_prefix: str = ""
    dtype: Dtype = "fp16"
    normalize: bool = True
    vector_index_name: str = ""
    embedding_field: str = "embedding"
    loader: EmbedderLoader = "sentence_transformers"
    status: Status = "candidate"
    padding_side: PaddingSide = "right"
    append_eos: bool = False
    trust_remote_code: bool = False

    @property
    def asymmetric(self) -> bool:
        return (
            self.query_model != self.document_model
            or self.query_revision != self.document_revision
        )

    def model_for(self, mode: str) -> str:
        return self.query_model if mode == "query" else self.document_model

    def revision_for(self, mode: str) -> str:
        return (
            self.query_revision if mode == "query" else self.document_revision
        )

    def max_length_for(self, mode: str) -> int:
        return (
            self.query_max_seq_length
            if mode == "query"
            else self.document_max_seq_length
        )

    def prefix_for(self, mode: str) -> str:
        return self.query_prefix if mode == "query" else self.document_prefix

    def info(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "query_model": self.query_model,
            "document_model": self.document_model,
            "query_revision": self.query_revision,
            "document_revision": self.document_revision,
            "query_max_seq_length": self.query_max_seq_length,
            "document_max_seq_length": self.document_max_seq_length,
            "pooling": self.pooling,
            "dimension": self.dimension,
            "query_prefix": self.query_prefix,
            "document_prefix": self.document_prefix,
            "dtype": self.dtype,
            "normalize": self.normalize,
            "vector_index_name": self.vector_index_name,
            "embedding_field": self.embedding_field,
            "loader": self.loader,
            "status": self.status,
            "padding_side": self.padding_side,
            "append_eos": self.append_eos,
            "trust_remote_code": self.trust_remote_code,
        }


@dataclass(frozen=True)
class RerankerProfile:
    id: str
    model: str
    revision: str
    max_length: int
    score_activation: ScoreActivation
    batch_size: int
    input_format: str = "pair"
    dtype: Dtype = "fp16"
    calibrated_min_score: float | None = None
    loader: RerankerLoader = "cross_encoder"
    status: Status = "candidate"
    trust_remote_code: bool = False

    def info(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "model": self.model,
            "revision": self.revision,
            "max_length": self.max_length,
            "score_activation": self.score_activation,
            "batch_size": self.batch_size,
            "input_format": self.input_format,
            "dtype": self.dtype,
            "calibrated_min_score": self.calibrated_min_score,
            "loader": self.loader,
            "status": self.status,
            "trust_remote_code": self.trust_remote_code,
        }


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

DEFAULT_EMBEDDER_ID = "pubmedbert_msmarco"
DEFAULT_RERANKER_ID = "bge_reranker_large"

EMBEDDER_PROFILES: dict[str, EmbedderProfile] = {
    "pubmedbert_msmarco": EmbedderProfile(
        id="pubmedbert_msmarco",
        query_model="pritamdeka/S-PubMedBert-MS-MARCO",
        document_model="pritamdeka/S-PubMedBert-MS-MARCO",
        query_revision="96786c7024f95c5aac7f2b9a18086c7b97b23036",
        document_revision="96786c7024f95c5aac7f2b9a18086c7b97b23036",
        query_max_seq_length=350,
        document_max_seq_length=350,
        pooling="mean",
        dimension=768,
        query_prefix="",
        document_prefix="",
        dtype="fp16",
        normalize=True,
        vector_index_name="chunks_vector",
        embedding_field="embedding",
        loader="sentence_transformers",
        status="active",
    ),
    "bge_large_en_v1_5": EmbedderProfile(
        id="bge_large_en_v1_5",
        query_model="BAAI/bge-large-en-v1.5",
        document_model="BAAI/bge-large-en-v1.5",
        query_revision="d4aa6901d3a41ba39fb536a557fa166f842b0e09",
        document_revision="d4aa6901d3a41ba39fb536a557fa166f842b0e09",
        query_max_seq_length=512,
        document_max_seq_length=512,
        pooling="cls",
        dimension=1024,
        query_prefix="Represent this sentence for searching relevant passages: ",
        document_prefix="",
        dtype="fp16",
        normalize=True,
        vector_index_name="chunks_vector_bge_large_en_v1_5",
        embedding_field="embedding_bge_large_en_v1_5",
        loader="sentence_transformers",
        status="candidate",
    ),
    "medembed_large_v0_1": EmbedderProfile(
        id="medembed_large_v0_1",
        query_model="abhinand/MedEmbed-large-v0.1",
        document_model="abhinand/MedEmbed-large-v0.1",
        query_revision="963121bfb9c625475f65b08fb54990ce9c4e7a1a",
        document_revision="963121bfb9c625475f65b08fb54990ce9c4e7a1a",
        query_max_seq_length=512,
        document_max_seq_length=512,
        pooling="cls",
        dimension=1024,
        query_prefix="",
        document_prefix="",
        dtype="fp16",
        normalize=True,
        vector_index_name="chunks_vector_medembed_large_v0_1",
        embedding_field="embedding_medembed_large_v0_1",
        loader="sentence_transformers",
        status="candidate",
    ),
    "medcpt": EmbedderProfile(
        id="medcpt",
        query_model="ncbi/MedCPT-Query-Encoder",
        document_model="ncbi/MedCPT-Article-Encoder",
        query_revision="d83a36cc6b8e3a5c5e9d9d6ba156808c1643dcbc",
        document_revision="d05a736da4bb84ee4057b7f7999485be6ed85465",
        query_max_seq_length=64,
        document_max_seq_length=512,
        pooling="cls",
        dimension=768,
        query_prefix="",
        document_prefix="",
        dtype="fp16",
        normalize=True,
        vector_index_name="chunks_vector_medcpt",
        embedding_field="embedding_medcpt",
        loader="transformers",
        status="candidate",
        padding_side="right",
    ),
    "bge_m3": EmbedderProfile(
        id="bge_m3",
        query_model="BAAI/bge-m3",
        document_model="BAAI/bge-m3",
        query_revision="5617a9f61b028005a4858fdac845db406aefb181",
        document_revision="5617a9f61b028005a4858fdac845db406aefb181",
        query_max_seq_length=8192,
        document_max_seq_length=8192,
        pooling="cls",
        dimension=1024,
        query_prefix="",
        document_prefix="",
        dtype="fp16",
        normalize=True,
        vector_index_name="chunks_vector_bge_m3",
        embedding_field="embedding_bge_m3",
        loader="sentence_transformers",
        status="candidate",
    ),
    "qwen3_embedding_0_6b": EmbedderProfile(
        id="qwen3_embedding_0_6b",
        query_model="Qwen/Qwen3-Embedding-0.6B",
        document_model="Qwen/Qwen3-Embedding-0.6B",
        query_revision="97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        document_revision="97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        query_max_seq_length=32768,
        document_max_seq_length=32768,
        pooling="last_token",
        dimension=1024,
        query_prefix=(
            "Instruct: Given a web search query, retrieve relevant passages "
            "that answer the query\nQuery:"
        ),
        document_prefix="",
        dtype="fp16",
        normalize=True,
        vector_index_name="chunks_vector_qwen3_embedding_0_6b",
        embedding_field="embedding_qwen3_embedding_0_6b",
        loader="sentence_transformers",
        status="candidate",
        padding_side="left",
    ),
    "bmretriever_410m": EmbedderProfile(
        id="bmretriever_410m",
        query_model="BMRetriever/BMRetriever-410M",
        document_model="BMRetriever/BMRetriever-410M",
        query_revision="e3569bfbcfe3a1bc48c142e11a7b0f38e86065a3",
        document_revision="e3569bfbcfe3a1bc48c142e11a7b0f38e86065a3",
        query_max_seq_length=512,
        document_max_seq_length=512,
        pooling="last_token",
        dimension=1024,
        query_prefix=(
            "Given a clinical question, retrieve relevant clinical guideline "
            "passages that answer the question\nQuery: "
        ),
        document_prefix="Represent this passage\npassage: ",
        dtype="fp16",
        normalize=True,
        vector_index_name="chunks_vector_bmretriever_410m",
        embedding_field="embedding_bmretriever_410m",
        loader="transformers",
        status="candidate",
        padding_side="right",
        append_eos=True,
    ),
}

RERANKER_PROFILES: dict[str, RerankerProfile] = {
    "bge_reranker_large": RerankerProfile(
        id="bge_reranker_large",
        model="BAAI/bge-reranker-large",
        revision="55611d7bca2a7133960a6d3b71e083071bbfc312",
        max_length=512,
        score_activation="sigmoid",
        batch_size=8,
        input_format="pair",
        dtype="fp16",
        calibrated_min_score=0.30,
        loader="cross_encoder",
        status="active",
    ),
    "medcpt_cross_encoder": RerankerProfile(
        id="medcpt_cross_encoder",
        model="ncbi/MedCPT-Cross-Encoder",
        revision="71caf65d4927987813984f54c284405a13fcca49",
        max_length=512,
        score_activation="sigmoid",
        batch_size=8,
        input_format="pair",
        dtype="fp16",
        calibrated_min_score=None,
        loader="seq_classification",
        status="candidate",
    ),
    "bge_reranker_v2_m3": RerankerProfile(
        id="bge_reranker_v2_m3",
        model="BAAI/bge-reranker-v2-m3",
        revision="953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        max_length=512,
        score_activation="sigmoid",
        batch_size=8,
        input_format="pair",
        dtype="fp16",
        calibrated_min_score=None,
        loader="cross_encoder",
        status="candidate",
    ),
}


def _validate_registries() -> None:
    active_embedders = [
        profile.id
        for profile in EMBEDDER_PROFILES.values()
        if profile.status == "active"
    ]
    if active_embedders != [DEFAULT_EMBEDDER_ID]:
        raise ValueError(
            "exactly one active embedder must match DEFAULT_EMBEDDER_ID: "
            f"{active_embedders}"
        )
    active_rerankers = [
        profile.id
        for profile in RERANKER_PROFILES.values()
        if profile.status == "active"
    ]
    if active_rerankers != [DEFAULT_RERANKER_ID]:
        raise ValueError(
            "exactly one active reranker must match DEFAULT_RERANKER_ID: "
            f"{active_rerankers}"
        )
    index_names: set[str] = set()
    fields: set[str] = set()
    for profile in EMBEDDER_PROFILES.values():
        if profile.id not in (profile.id.strip(),):
            raise ValueError(f"invalid embedder id {profile.id!r}")
        if profile.dimension <= 0:
            raise ValueError(f"{profile.id}: dimension must be positive")
        if profile.query_max_seq_length <= 0 or profile.document_max_seq_length <= 0:
            raise ValueError(f"{profile.id}: max sequence length must be positive")
        if not profile.query_revision or not profile.document_revision:
            raise ValueError(f"{profile.id}: revisions must be pinned")
        if not profile.vector_index_name:
            raise ValueError(f"{profile.id}: vector_index_name is required")
        if not profile.embedding_field:
            raise ValueError(f"{profile.id}: embedding_field is required")
        if profile.vector_index_name in index_names:
            raise ValueError(
                f"{profile.id}: duplicate vector_index_name "
                f"{profile.vector_index_name}"
            )
        if profile.embedding_field in fields:
            raise ValueError(
                f"{profile.id}: duplicate embedding_field {profile.embedding_field}"
            )
        index_names.add(profile.vector_index_name)
        fields.add(profile.embedding_field)
        if profile.loader not in ("sentence_transformers", "transformers"):
            raise ValueError(f"{profile.id}: unsupported loader {profile.loader}")
        if profile.trust_remote_code and profile.id not in TRUST_REMOTE_CODE_ALLOWLIST:
            raise ValueError(
                f"{profile.id}: trust_remote_code requires an explicit allowlist entry"
            )
    for reranker in RERANKER_PROFILES.values():
        if reranker.max_length <= 0:
            raise ValueError(f"{reranker.id}: max_length must be positive")
        if reranker.batch_size <= 0:
            raise ValueError(f"{reranker.id}: batch_size must be positive")
        if not reranker.revision:
            raise ValueError(f"{reranker.id}: revision must be pinned")
        if reranker.loader not in ("cross_encoder", "seq_classification"):
            raise ValueError(f"{reranker.id}: unsupported loader {reranker.loader}")
        if reranker.loader == "cross_encoder" and reranker.input_format != "pair":
            raise ValueError(
                f"{reranker.id}: cross_encoder loader requires input_format='pair'"
            )
        if (
            reranker.calibrated_min_score is not None
            and not 0.0 <= reranker.calibrated_min_score <= 1.0
        ):
            raise ValueError(
                f"{reranker.id}: calibrated_min_score must be within [0, 1]"
            )
        if (
            reranker.trust_remote_code
            and reranker.id not in TRUST_REMOTE_CODE_ALLOWLIST
        ):
            raise ValueError(
                f"{reranker.id}: trust_remote_code requires an explicit allowlist entry"
            )


_validate_registries()


def get_embedder_profile(profile_id: str | None = None) -> EmbedderProfile:
    key = profile_id or DEFAULT_EMBEDDER_ID
    try:
        return EMBEDDER_PROFILES[key]
    except KeyError as exc:
        raise KeyError(f"Unknown embedder profile: {key}") from exc


def embedding_identity(profile_id: str | None = None) -> str:
    """Stable prefix for embedding hashes/caches: profile, model, revision, dim.

    Changing any of these must invalidate stored vectors so the corpus is
    re-embedded instead of reusing vectors from a different model.
    """
    profile = get_embedder_profile(profile_id)
    return (
        f"{profile.id}|{profile.document_model}"
        f"|{profile.document_revision}|{profile.dimension}|"
    )


def get_reranker_profile(profile_id: str | None = None) -> RerankerProfile:
    key = profile_id or DEFAULT_RERANKER_ID
    try:
        return RERANKER_PROFILES[key]
    except KeyError as exc:
        raise KeyError(f"Unknown reranker profile: {key}") from exc


def candidate_embedder_ids() -> list[str]:
    return sorted(
        profile.id
        for profile in EMBEDDER_PROFILES.values()
        if profile.status == "candidate"
    )


def candidate_reranker_ids() -> list[str]:
    return sorted(
        profile.id
        for profile in RERANKER_PROFILES.values()
        if profile.status == "candidate"
    )


# ---------------------------------------------------------------------------
# Input formatting and cache keys
# ---------------------------------------------------------------------------


def apply_embedding_prefix(profile: EmbedderProfile, mode: str, text: str) -> str:
    """Prepend the profile prefix for ``mode``; the raw text is never stored."""
    if mode not in EMBED_MODES:
        raise ValueError(f"mode must be one of {EMBED_MODES}, got {mode!r}")
    return f"{profile.prefix_for(mode)}{text}"


def format_rerank_input(
    profile: RerankerProfile, query: str, document: str
) -> tuple[str, str] | str:
    """Return a pair for ``pair`` profiles or a formatted string for templates."""
    if profile.input_format == "pair":
        return (query, document)
    return profile.input_format.format(query=query, document=document)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def embedding_cache_key(profile: EmbedderProfile, mode: str, text: str) -> str:
    """Cache key: model + revision + mode + prefix + max length + dtype + text.

    Pooling/normalize/loader are included as well because they also change the
    vector for the same text.  Changing any component yields a different key.
    """
    if mode not in EMBED_MODES:
        raise ValueError(f"mode must be one of {EMBED_MODES}, got {mode!r}")
    payload = {
        "kind": "embedding",
        "model": profile.model_for(mode),
        "revision": profile.revision_for(mode),
        "mode": mode,
        "prefix": profile.prefix_for(mode),
        "max_length": profile.max_length_for(mode),
        "dtype": profile.dtype,
        "pooling": profile.pooling,
        "normalize": profile.normalize,
        "loader": profile.loader,
        "append_eos": profile.append_eos,
        "text_sha256": _sha256_text(text),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def rerank_cache_key(
    profile: RerankerProfile, query: str, document: str
) -> str:
    """Cache key: model + revision + input format + max length + dtype + text.

    ``input_format`` and ``score_activation`` are included because they change
    the score; changing any component yields a different key.
    """
    payload = {
        "kind": "rerank",
        "model": profile.model,
        "revision": profile.revision,
        "mode": "rerank",
        "prefix": profile.input_format,
        "max_length": profile.max_length,
        "dtype": profile.dtype,
        "score_activation": profile.score_activation,
        "loader": profile.loader,
        "query_sha256": _sha256_text(query),
        "document_sha256": _sha256_text(document),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()
