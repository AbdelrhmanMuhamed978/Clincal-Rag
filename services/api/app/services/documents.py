"""Document parse / chunk / index services used by ARQ workers."""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import pymupdf
from pymongo.asynchronous.database import AsyncDatabase

from app.core.errors import AppError, NotFound
from app.core.logging import get_logger
from app.repositories import content
from app.services import chunking, files, indexing
from app.services.inference import InferenceService

log = get_logger(__name__)
Progress = Callable[[int, str], Awaitable[None]]


async def _document_or_404(db: AsyncDatabase, document_id: str) -> dict[str, Any]:
    document = await db.documents.find_one({"_id": document_id})
    if not document:
        raise NotFound("Document not found")
    return document


async def parse_document(
    db: AsyncDatabase,
    *,
    document_id: str,
    progress: Progress | None = None,
) -> dict[str, int]:
    document = await _document_or_404(db, document_id)
    await content.set_document_status(db, document_id, "parsing")
    if progress:
        await progress(5, "Reading PDF")

    try:
        data = await files.read_bytes(document["storageKey"])
        pdf = pymupdf.open(stream=data, filetype="pdf")
        page_count = pdf.page_count
        pages: list[dict[str, Any]] = []
        for index in range(page_count):
            page = pdf.load_page(index)
            text = (page.get_text("text") or "").strip()
            if text:
                pages.append({"page": index + 1, "text": text})
        pdf.close()

        if not pages:
            raise AppError("No selectable text was found in the PDF")

        await content.replace_pages(
            db,
            workspace_id=document["workspaceId"],
            document_id=document_id,
            pages=pages,
        )
        await content.set_document_status(
            db, document_id, "chunking", pageCount=page_count
        )
        if progress:
            await progress(40, f"Extracted {len(pages)} pages")

        await chunking.chunk_document(
            db, document=document, pages=pages, progress=progress
        )
        await content.set_document_status(db, document_id, "review")
        return {"pages": len(pages), "pageCount": page_count}
    except Exception:
        await content.set_document_status(db, document_id, "failed")
        log.exception("document_parse_failed", document_id=document_id)
        raise


async def chunk_only(
    db: AsyncDatabase,
    *,
    document_id: str,
    progress: Progress | None = None,
) -> int:
    document = await _document_or_404(db, document_id)
    await content.set_document_status(db, document_id, "chunking")
    try:
        pages = await content.list_pages(db, document["workspaceId"], document_id)
        count = await chunking.chunk_document(
            db, document=document, pages=pages, progress=progress
        )
        await content.set_document_status(db, document_id, "review")
        return count
    except Exception:
        await content.set_document_status(db, document_id, "failed")
        log.exception("document_chunk_failed", document_id=document_id)
        raise


async def index_only(
    db: AsyncDatabase,
    *,
    document_id: str,
    inference: InferenceService,
    progress: Progress | None = None,
) -> int:
    document = await _document_or_404(db, document_id)
    await content.set_document_status(db, document_id, "indexing")
    try:
        count = await indexing.index_document(
            db, document=document, inference=inference, progress=progress
        )
        await content.set_document_status(db, document_id, "indexed")
        return count
    except Exception:
        await content.set_document_status(db, document_id, "failed")
        log.exception("document_index_failed", document_id=document_id)
        raise
