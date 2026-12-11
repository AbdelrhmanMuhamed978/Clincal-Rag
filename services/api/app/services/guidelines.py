"""Guideline-derived glossary services (extraction, lookup, query expansion)."""
from __future__ import annotations

from typing import Any

from pymongo.asynchronous.database import AsyncDatabase

from app.core.logging import get_logger
from app.rag import guidelines
from app.repositories import content, glossaries

log = get_logger(__name__)


def _document_label(document: dict[str, Any]) -> str:
    label = f"{document.get('society') or ''} {document.get('year') or ''}".strip()
    return label or str(document.get("fileName") or "Guideline")


async def rebuild_document_glossary(
    db: AsyncDatabase,
    *,
    document: dict[str, Any],
    pages: list[dict[str, Any]] | None = None,
    rebuild_source: str = "chunking",
) -> list[dict[str, Any]]:
    workspace_id = str(document["workspaceId"])
    document_id = str(document["_id"])
    pages = pages if pages is not None else await content.list_pages(
        db, workspace_id, document_id
    )
    chunks = (
        await db.chunks.find(
            {"workspaceId": workspace_id, "documentId": document_id},
            {
                "_id": 1,
                "page": 1,
                "section": 1,
                "text": 1,
                "chunkIndex": 1,
            },
        )
        .sort("chunkIndex", 1)
        .to_list(length=None)
    )
    entries = guidelines.extract_glossary(
        pages,
        chunks,
        document_id=document_id,
        document_label=_document_label(document),
    )
    await glossaries.replace_document_glossary(
        db,
        workspace_id=workspace_id,
        document_id=document_id,
        document_label=_document_label(document),
        entries=entries,
        rebuild_source=rebuild_source,
    )
    log.info(
        "guideline_glossary_rebuilt",
        document_id=document_id,
        entries=len(entries),
        pages=len(pages),
        chunks=len(chunks),
    )
    return entries


async def workspace_entries(
    db: AsyncDatabase, workspace_id: str
) -> list[dict[str, Any]]:
    return await glossaries.get_workspace_entries(db, workspace_id)


async def glossary_documents(
    db: AsyncDatabase, workspace_id: str
) -> list[dict[str, Any]]:
    documents = await glossaries.list_documents(db, workspace_id)
    return [
        {
            "documentId": document.get("documentId"),
            "documentLabel": document.get("documentLabel"),
            "entryCount": document.get("entryCount", 0),
            "sourceHash": document.get("sourceHash"),
            "updatedAt": document.get("updatedAt"),
            "samples": [
                {
                    "abbr": entry.get("abbr"),
                    "expansion": entry.get("expansion"),
                }
                for entry in (document.get("entries") or [])[:5]
            ],
        }
        for document in documents
    ]


def expand_plan(
    plan: list[dict[str, Any]], entries: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Expand guideline abbreviations in every planned query, keeping the original."""
    return guidelines.expand_plan(plan, entries)


def abbreviations_for_text(
    entries: list[dict[str, Any]], text: str
) -> list[dict[str, Any]]:
    return guidelines.for_answer(entries, text)


async def enrich_answer(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    answer: dict[str, Any] | None,
    text: str,
    entries: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    if not isinstance(answer, dict):
        return answer
    entries = entries if entries is not None else await workspace_entries(db, workspace_id)
    answer["abbreviations"] = abbreviations_for_text(entries, text)
    return answer
