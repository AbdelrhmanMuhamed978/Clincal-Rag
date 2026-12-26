"""Embedding + vector index lifecycle for reviewed chunks."""
from __future__ import annotations

import hashlib
from collections.abc import Awaitable, Callable
from typing import Any

from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import get_settings
from app.core.errors import AppError
from app.core.logging import get_logger
from app.db.indexes import ensure_vector_index
from app.rag import chunker, embed_tokens
from app.rag.embedder_profiles import embedding_identity, get_embedder_profile
from app.repositories import content
from app.repositories.common import now
from app.services.inference import InferenceService

log = get_logger(__name__)
Progress = Callable[[int, str], Awaitable[None]]
BATCH_SIZE = 64


def count_truncated_embeddings(
    chunks: list[dict[str, Any]],
    *,
    count_tokens: Callable[[str], int],
    limit: int,
    include_header: bool,
    include_semantic: bool = False,
) -> int:
    """Embedding inputs that exceed the embedder limit (must be 0 at index time).

    The inference server truncates silently; counting here makes any oversize
    unit visible instead of relying on that truncation.
    """
    return sum(
        1
        for chunk in chunks
        if count_tokens(
            chunker.embedding_input(
                chunk,
                include_header=include_header,
                include_semantic=include_semantic,
            )
        )
        > limit
    )

_RETRYABLE_HINTS = (
    "429",
    "http 500",
    "http 502",
    "http 503",
    "http 504",
    "timed out",
    "timeout",
    "unavailable",
    "connection",
    "temporar",
)


def is_retryable_index_error(exc: BaseException) -> bool:
    """Provider outages are worth retrying; a dimension mismatch or a bad
    response shape will fail the same way every time."""
    message = str(exc).lower()
    return any(hint in message for hint in _RETRYABLE_HINTS)


async def index_document(
    db: AsyncDatabase,
    *,
    document: dict[str, Any],
    inference: InferenceService,
    progress: Progress | None = None,
) -> int:
    settings = get_settings()
    include_semantic = bool(getattr(settings, "semantic_in_vector", False))
    profile_id = getattr(settings, "embedding_profile", None)
    embedding_model_name = inference.embedding_model
    if profile_id:
        try:
            embedding_model_name = get_embedder_profile(profile_id).document_model
        except KeyError:
            embedding_model_name = inference.embedding_model
    workspace_id = document["workspaceId"]
    document_id = document["_id"]
    current = await content.get_document(db, workspace_id, document_id)
    if current:
        document = current
    if document.get("superseded") or document.get("supersededBy"):
        raise AppError("Superseded guidelines cannot be indexed for retrieval")

    accepted = await content.accepted_chunks(db, workspace_id, document_id)
    # Parent context units are stored for parentId expansion, never embedded.
    non_parent = [
        chunk for chunk in accepted if chunk.get("unitType") != "parent"
    ]
    if not non_parent:
        raise AppError("Accept at least one chunk before indexing")
    policy = (
        str(getattr(settings, "non_evidence_policy", "exclude") or "exclude")
        .strip()
        .lower()
    )
    if policy not in {"exclude", "index_but_filter", "include"}:
        policy = "exclude"
    non_evidence_skipped = 0
    if policy == "exclude":
        non_evidence = [
            chunk for chunk in non_parent if chunk.get("evidenceEligible") is False
        ]
        embeddable = [
            chunk for chunk in non_parent if chunk.get("evidenceEligible") is not False
        ]
        non_evidence_skipped = len(non_evidence)
        if not embeddable:
            raise AppError(
                "Accept at least one evidence-eligible chunk before indexing "
                "(NON_EVIDENCE_POLICY=exclude)"
            )
        # A policy change from include/index_but_filter must not leave an
        # excluded unit searchable through a stale embedding.
        for chunk in non_evidence:
            if chunk.get("indexStatus") == "indexed":
                await content.update_chunk_index(
                    db,
                    workspace_id=workspace_id,
                    chunk_id=chunk["_id"],
                    fields={
                        "embedding": None,
                        "embeddingModel": None,
                        "embeddingDim": None,
                        "embeddingProfile": None,
                        "indexStatus": "not_indexed",
                        "indexedAt": None,
                        "embeddingHash": None,
                    },
                )
    else:
        embeddable = non_parent

    if progress:
        await progress(5, "Checking the vector index")
    if settings.auto_create_vector_index:
        await ensure_vector_index(db)

    # Skip chunks whose embedded text is already current. The context header is
    # part of the vector input, so a header change re-embeds the chunk even
    # though the verbatim text is unchanged. The LLM summary stays out of the
    # vector input; it feeds the reranker and answer prompt instead.
    def _embedding_hash(chunk: dict[str, Any]) -> str:
        # The embedder identity (profile, model, revision, dimension) is part
        # of the hash so switching embedder re-embeds instead of reusing
        # vectors from another model.
        return hashlib.sha256(
            (
                embedding_identity(getattr(settings, "embedding_profile", None))
                + chunker.embedding_input(
                    chunk,
                    include_header=settings.embedding_include_header,
                    include_semantic=include_semantic,
                )
            ).encode("utf-8")
        ).hexdigest()

    chunks = [
        chunk
        for chunk in embeddable
        if not (
            chunk.get("indexStatus") == "indexed"
            and chunk.get("embeddingHash") == _embedding_hash(chunk)
        )
    ]
    if not chunks:
        if progress:
            await progress(95, "All accepted chunks are already indexed")
        await content.clear_index_failure(
            db, workspace_id=workspace_id, document_id=document_id
        )
        log.info(
            "document_indexed",
            document_id=document_id,
            chunks=0,
            model=inference.embedding_model,
            embedding_truncated_total=0,
            non_evidence_skipped=non_evidence_skipped,
            non_evidence_policy=policy,
        )
        return 0

    counter = embed_tokens.get_token_counter(settings.embedding_model)
    truncated_total = count_truncated_embeddings(
        chunks,
        count_tokens=counter.count,
        limit=counter.max_seq_length,
        include_header=settings.embedding_include_header,
        include_semantic=include_semantic,
    )
    if truncated_total:
        log.warning(
            "embedding_truncated_total",
            document_id=document_id,
            embedding_truncated_total=truncated_total,
            embedder_limit=counter.max_seq_length,
        )

    total = len(chunks)
    indexed = 0
    try:
        for start in range(0, total, BATCH_SIZE):
            batch = chunks[start : start + BATCH_SIZE]
            texts = [
                chunker.embedding_input(
                    chunk,
                    include_header=settings.embedding_include_header,
                    include_semantic=include_semantic,
                )
                for chunk in batch
            ]
            if progress:
                await progress(
                    max(10, int(start / total * 80)),
                    f"Embedding chunks {start + 1}-{start + len(batch)} of {total}",
                )
            vectors = await inference.embed(
                texts,
                mode="document",
                embedder_id=getattr(settings, "embedding_profile", None),
            )
            for chunk, vector in zip(batch, vectors, strict=True):
                await content.update_chunk_index(
                    db,
                    workspace_id=workspace_id,
                    chunk_id=chunk["_id"],
                    fields={
                        "embedding": vector,
                        "embeddingModel": embedding_model_name,
                        "embeddingDim": len(vector),
                        "embeddingProfile": profile_id,
                        "indexStatus": "indexed",
                        "indexedAt": now(),
                        "contentHash": chunk.get("contentHash"),
                        "embeddingHash": _embedding_hash(chunk),
                    },
                )
                indexed += 1
    except Exception as exc:
        retryable = is_retryable_index_error(exc)
        status = "error" if retryable else "failed"
        for chunk in chunks:
            if chunk.get("indexStatus") != "indexed":
                await content.update_chunk_index(
                    db,
                    workspace_id=workspace_id,
                    chunk_id=chunk["_id"],
                    fields={"indexStatus": status},
                )
        await content.mark_index_failure(
            db,
            workspace_id=workspace_id,
            document_id=document_id,
            error=str(exc),
            retryable=retryable,
        )
        raise

    await content.clear_index_failure(
        db, workspace_id=workspace_id, document_id=document_id
    )
    if progress:
        await progress(95, "Vector index updated")
    log.info(
        "document_indexed",
        document_id=document_id,
        chunks=indexed,
        model=inference.embedding_model,
        embedding_truncated_total=truncated_total,
        non_evidence_skipped=non_evidence_skipped,
        non_evidence_policy=policy,
    )
    return indexed
