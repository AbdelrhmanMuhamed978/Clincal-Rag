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
from app.rag import chunker
from app.repositories import content
from app.repositories.common import now
from app.services.inference import InferenceService

log = get_logger(__name__)
Progress = Callable[[int, str], Awaitable[None]]
BATCH_SIZE = 64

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
    workspace_id = document["workspaceId"]
    document_id = document["_id"]
    current = await content.get_document(db, workspace_id, document_id)
    if current:
        document = current
    if document.get("superseded") or document.get("supersededBy"):
        raise AppError("Superseded guidelines cannot be indexed for retrieval")

    accepted = await content.accepted_chunks(db, workspace_id, document_id)
    if not accepted:
        raise AppError("Accept at least one chunk before indexing")

    if progress:
        await progress(5, "Checking the vector index")
    if settings.auto_create_vector_index:
        await ensure_vector_index(db)

    # Skip chunks whose embedded text is already current. The context header is
    # part of the vector input, so a header change re-embeds the chunk even
    # though the verbatim text is unchanged. The LLM summary stays out of the
    # vector input; it feeds the reranker and answer prompt instead.
    def _embedding_hash(chunk: dict[str, Any]) -> str:
        return hashlib.sha256(
            chunker.embedding_input(
                chunk, include_header=settings.embedding_include_header
            ).encode("utf-8")
        ).hexdigest()

    chunks = [
        chunk
        for chunk in accepted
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
        return 0

    total = len(chunks)
    indexed = 0
    try:
        for start in range(0, total, BATCH_SIZE):
            batch = chunks[start : start + BATCH_SIZE]
            texts = [
                chunker.embedding_input(
                    chunk, include_header=settings.embedding_include_header
                )
                for chunk in batch
            ]
            if progress:
                await progress(
                    max(10, int(start / total * 80)),
                    f"Embedding chunks {start + 1}-{start + len(batch)} of {total}",
                )
            vectors = await inference.embed(texts)
            for chunk, vector in zip(batch, vectors, strict=True):
                await content.update_chunk_index(
                    db,
                    workspace_id=workspace_id,
                    chunk_id=chunk["_id"],
                    fields={
                        "embedding": vector,
                        "embeddingModel": inference.embedding_model,
                        "embeddingDim": len(vector),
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
    )
    return indexed
