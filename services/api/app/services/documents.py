"""Document parse / chunk / index services used by ARQ workers."""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import pymupdf
from pymongo.asynchronous.database import AsyncDatabase

from app.core.errors import AppError, NotFound
from app.core.logging import get_logger
from app.repositories import content
from app.services import chunk_qa, chunking, document_profile, files, indexing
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
    inference: InferenceService | None = None,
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
        plan: dict[str, Any] | None = None
        try:
            for index in range(page_count):
                page = pdf.load_page(index)
                text = (page.get_text("text") or "").strip()
                if text:
                    blocks = [
                        {
                            "bbox": [float(value) for value in block[:4]],
                            "text": str(block[4] or ""),
                        }
                        for block in page.get_text("blocks")
                        if str(block[4] or "").strip()
                    ]
                    tables: list[dict[str, Any]] = []
                    try:
                        for table in page.find_tables().tables:
                            rows = [
                                [str(cell or "").strip() for cell in row]
                                for row in table.extract()
                            ]
                            tables.append(
                                {
                                    "bbox": [float(value) for value in table.bbox],
                                    "rows": rows[:250],
                                    "rowCount": len(rows),
                                    "colCount": max(
                                        (len(row) for row in rows), default=0
                                    ),
                                }
                            )
                    except Exception:
                        log.warning(
                            "table_extraction_failed",
                            document_id=document_id,
                            page=index + 1,
                        )
                    pages.append(
                        {
                            "page": index + 1,
                            "text": text,
                            "blocks": blocks,
                            "tables": tables,
                        }
                    )

            if not pages:
                raise AppError("No selectable text was found in the PDF")

            await content.replace_pages(
                db,
                workspace_id=document["workspaceId"],
                document_id=document_id,
                pages=pages,
            )
            if progress:
                await progress(40, f"Extracted {len(pages)} pages")
                await progress(45, "Profiling document and planning chunking")

            manual_plan = (
                document.get("chunkingPlan")
                if document.get("planSource") == "manual"
                else None
            )
            if manual_plan:
                plan = manual_plan
                document["planSource"] = "manual"
            elif inference is not None:
                try:
                    profile = await document_profile.profile_document(
                        db,
                        document=document,
                        pdf=pdf,
                        pages=pages,
                        inference=inference,
                    )
                    plan = profile["plan"]
                    document["planSource"] = profile["planSource"]
                except Exception:
                    log.exception(
                        "document_profile_unexpected_failure",
                        document_id=document_id,
                    )
                    plan = None
        finally:
            pdf.close()

        await content.set_document_status(
            db, document_id, "chunking", pageCount=page_count
        )
        await chunking.chunk_document(
            db,
            document=document,
            pages=pages,
            plan=plan,
            progress=progress,
        )
        await content.set_document_status(db, document_id, "review")
        return {"pages": len(pages), "pageCount": page_count}
    except Exception:
        await content.set_document_status(db, document_id, "failed")
        log.exception("document_parse_failed", document_id=document_id)
        raise


async def profile_only(
    db: AsyncDatabase,
    *,
    document_id: str,
    inference: InferenceService,
    progress: Progress | None = None,
) -> dict[str, Any]:
    document = await _document_or_404(db, document_id)
    pages = await content.list_pages(db, document["workspaceId"], document_id)
    if not pages:
        raise AppError("Parse the document before profiling it")
    if progress:
        await progress(15, "Reading PDF")
    data = await files.read_bytes(document["storageKey"])
    pdf = pymupdf.open(stream=data, filetype="pdf")
    try:
        if progress:
            await progress(35, "Sampling pages and planning chunking")
        return await document_profile.profile_document(
            db,
            document=document,
            pdf=pdf,
            pages=pages,
            inference=inference,
        )
    finally:
        pdf.close()


async def chunk_qa_only(
    db: AsyncDatabase,
    *,
    document_id: str,
    inference: InferenceService,
    progress: Progress | None = None,
) -> dict[str, Any]:
    document = await _document_or_404(db, document_id)
    return await chunk_qa.qa_document(
        db,
        document=document,
        inference=inference,
        progress=progress,
    )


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
            db,
            document=document,
            pages=pages,
            plan=document.get("chunkingPlan"),
            progress=progress,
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
