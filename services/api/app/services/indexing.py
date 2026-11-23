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
from app.repositories import content
from app.repositories.common import now
from app.services.inference import InferenceService

log = get_logger(__name__)
Progress = Callable[[int, str], Awaitable[None]]
BATCH_SIZE = 64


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

    accepted = await content.accepted_chunks(db, workspace_id, document_id)
    if not accepted:
        raise AppError("Accept at least one chunk before indexing")

    if progress:
        await progress(5, "Checking the vector index")
    if settings.auto_create_vector_index:
        await ensure_vector_index(db)

    # Skip chunks whose content and embedding are already current.
    chunks = [
        chunk
        for chunk in accepted
        if not (
            chunk.get("indexStatus") == "indexed"
            and chunk.get("contentHash")
            == hashlib.sha256(chunk["text"].encode("utf-8")).hexdigest()
        )
    ]
    if not chunks:
        if progress:
            await progress(95, "All accepted chunks are already indexed")
        return 0

    total = len(chunks)
    indexed = 0
    try:
        for start in range(0, total, BATCH_SIZE):
            batch = chunks[start : start + BATCH_SIZE]
            texts = [c["text"] for c in batch]
            if progress:
                await progress(
                    max(10, int(start / total * 80)),
                    f"Embedding chunks {start + 1}-{start + len(batch)} of {total}",
                )
            vectors = await inference.embed(texts)
            for chunk, vector in zip(batch, vectors, strict=True):
                await content.update_chunk_index(
                    db,
                    chunk["_id"],
                    {
                        "embedding": vector,
                        "embeddingModel": inference.embedding_model,
                        "embeddingDim": len(vector),
                        "indexStatus": "indexed",
                        "indexedAt": now(),
                        "contentHash": chunk.get("contentHash"),
                    },
                )
                indexed += 1
    except Exception:
        for chunk in chunks:
            if chunk.get("indexStatus") != "indexed":
                await content.update_chunk_index(
                    db, chunk["_id"], {"indexStatus": "failed"}
                )
        raise

    if progress:
        await progress(95, "Vector index updated")
    log.info(
        "document_indexed",
        document_id=document_id,
        chunks=indexed,
        model=inference.embedding_model,
    )
    return indexed
