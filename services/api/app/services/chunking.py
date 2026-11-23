"""Document chunking service (deterministic, page-bounded, verbatim)."""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import get_settings
from app.core.errors import AppError
from app.core.logging import get_logger
from app.rag import chunker
from app.repositories import content
from app.repositories.common import now

log = get_logger(__name__)
Progress = Callable[[int, str], Awaitable[None]]


async def chunk_document(
    db: AsyncDatabase,
    *,
    document: dict[str, Any],
    pages: list[dict[str, Any]],
    progress: Progress | None = None,
    plan: dict[str, Any] | None = None,
) -> int:
    settings = get_settings()
    if not pages:
        raise AppError("No extracted pages are available; parse the document first")

    if progress:
        await progress(10, "Splitting pages into candidate chunks")
    plan = plan or {}
    max_tokens = int(plan.get("maxTokens") or settings.chunk_max_tokens)
    # PubMedBERT and the BGE reranker are both capped at 512 tokens.
    max_tokens = max(100, min(max_tokens, 500))
    candidates = chunker.chunk_pages(pages, max_tokens=max_tokens, plan=plan)
    accepted = [c for c in candidates if c["verbatim"]]
    if not accepted:
        raise AppError("Chunker produced no verbatim chunks for this document")

    if settings.chunker_llm_enabled:
        log.info("chunker_llm_skipped", reason="deterministic mode is the default")

    if progress:
        await progress(55, "Validating chunk text against source pages")

    docs: list[dict[str, Any]] = []
    for index, chunk in enumerate(accepted):
        text = chunk["text"]
        metadata = {
            "verbatim": True,
            "chunker": "deterministic",
            "planStrategy": plan.get("strategy", "page_bounded"),
            "planSource": document.get("planSource"),
        }
        if chunk.get("table"):
            metadata.update(
                {
                    "table": True,
                    "tableBBox": chunk.get("tableBBox"),
                    "tableRows": chunk.get("tableRows"),
                }
            )
        docs.append(
            {
                "workspaceId": document["workspaceId"],
                "documentId": document["_id"],
                "page": int(chunk["page"]),
                "section": chunk.get("section"),
                "text": text,
                "chunkIndex": index,
                "status": "pending",
                "strength": "",
                "population": "",
                "society": document.get("society", ""),
                "year": document.get("year"),
                "guidelineStatus": document.get("guidelineStatus", "final"),
                "metadata": metadata,
                "contentHash": chunker.content_hash(text),
                "embeddingModel": None,
                "embeddingDim": None,
                "indexStatus": "not_indexed",
                "indexedAt": None,
                "reviewedBy": None,
                "reviewedAt": None,
                "createdAt": now(),
            }
        )

    await content.delete_chunks_for_document(
        db, document["workspaceId"], document["_id"]
    )
    await content.insert_chunks(db, docs)
    if progress:
        await progress(80, f"Stored {len(docs)} chunks for review")
    log.info(
        "document_chunked",
        document_id=document["_id"],
        candidates=len(candidates),
        accepted=len(docs),
    )
    return len(docs)
