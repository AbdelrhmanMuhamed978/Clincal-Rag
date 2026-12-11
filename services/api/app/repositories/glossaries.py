"""Persistence for guideline-derived abbreviation glossaries."""
from __future__ import annotations

import hashlib
from typing import Any

from pymongo.asynchronous.database import AsyncDatabase

from app.repositories.common import now


def source_hash(entries: list[dict[str, Any]]) -> str:
    payload = "\n".join(
        f"{entry.get('abbr')}={entry.get('expansion')}|{entry.get('page')}|{entry.get('method')}"
        for entry in entries
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


async def replace_document_glossary(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    document_id: str,
    document_label: str,
    entries: list[dict[str, Any]],
    rebuild_source: str = "chunking",
) -> dict[str, Any]:
    document = {
        "_id": document_id,
        "workspaceId": workspace_id,
        "documentId": document_id,
        "documentLabel": document_label,
        "entries": entries,
        "entryCount": len(entries),
        "sourceHash": source_hash(entries),
        "rebuildSource": rebuild_source,
        "updatedAt": now(),
    }
    await db.document_glossaries.replace_one(
        {"_id": document_id, "workspaceId": workspace_id},
        document,
        upsert=True,
    )
    return document


async def delete_document_glossary(
    db: AsyncDatabase, workspace_id: str, document_id: str
) -> None:
    await db.document_glossaries.delete_one(
        {"_id": document_id, "workspaceId": workspace_id}
    )


async def list_documents(
    db: AsyncDatabase, workspace_id: str
) -> list[dict[str, Any]]:
    return (
        await db.document_glossaries.find({"workspaceId": workspace_id})
        .sort("documentLabel", 1)
        .to_list(length=None)
    )


async def get_workspace_entries(
    db: AsyncDatabase, workspace_id: str
) -> list[dict[str, Any]]:
    documents = await list_documents(db, workspace_id)
    entries: list[dict[str, Any]] = []
    for document in documents:
        for entry in document.get("entries") or []:
            if not isinstance(entry, dict):
                continue
            entries.append(
                {
                    **entry,
                    "documentId": document.get("documentId"),
                    "documentLabel": document.get("documentLabel"),
                }
            )
    return entries


async def get_entry(
    db: AsyncDatabase, workspace_id: str, document_id: str, abbr: str
) -> list[dict[str, Any]]:
    document = await db.document_glossaries.find_one(
        {"_id": document_id, "workspaceId": workspace_id}
    )
    if not document:
        return []
    wanted = abbr.upper()
    return [
        entry
        for entry in document.get("entries") or []
        if str(entry.get("abbr") or "").upper() == wanted
    ]
