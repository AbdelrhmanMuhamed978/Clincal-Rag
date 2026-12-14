"""Guideline-derived glossary endpoints."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query
from pymongo.asynchronous.database import AsyncDatabase

from app.core.deps import ensure_verified, get_current_user, require_workspace_access
from app.core.errors import NotFound
from app.db.mongo import get_db
from app.repositories import content
from app.services import audit
from app.services import guidelines as guidelines_service

router = APIRouter(prefix="/workspaces/{workspace_id}", tags=["guidelines"])


@router.get("/abbreviations")
async def list_abbreviations(
    workspace_id: str,
    q: str | None = Query(default=None, max_length=40),
    limit: int = Query(default=200, ge=1, le=800),
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> dict[str, Any]:
    await require_workspace_access(db, workspace_id, user)
    entries = await guidelines_service.workspace_entries(db, workspace_id)
    if q:
        needle = q.strip().lower()
        entries = [
            entry
            for entry in entries
            if needle in str(entry.get("abbr") or "").lower()
            or needle in str(entry.get("expansion") or "").lower()
        ]
    documents = await guidelines_service.glossary_documents(db, workspace_id)
    return {
        "documents": documents,
        "entries": entries[:limit],
        "total": len(entries),
        "source": "loaded guidelines",
    }


@router.get("/abbreviations/{document_id}")
async def document_abbreviations(
    workspace_id: str,
    document_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> dict[str, Any]:
    await require_workspace_access(db, workspace_id, user)
    document = await content.get_document(db, workspace_id, document_id)
    if not document:
        raise NotFound("Document not found")
    entries = await guidelines_service.workspace_entries(db, workspace_id)
    scoped = [
        entry for entry in entries if str(entry.get("documentId")) == document_id
    ]
    return {
        "documentId": document_id,
        "documentLabel": f"{document.get('society') or ''} {document.get('year') or ''}".strip()
        or document.get("fileName"),
        "entries": scoped,
        "total": len(scoped),
    }


@router.post("/abbreviations/rebuild")
async def rebuild_abbreviations(
    workspace_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> dict[str, Any]:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    documents = (
        await db.documents.find({"workspaceId": workspace_id})
        .sort("createdAt", 1)
        .to_list(length=None)
    )
    results = []
    for document in documents:
        entries = await guidelines_service.rebuild_document_glossary(
            db,
            document=document,
            rebuild_source="manual",
        )
        results.append(
            {
                "documentId": str(document["_id"]),
                "fileName": document.get("fileName"),
                "entries": len(entries),
            }
        )
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="abbreviations.rebuilt",
        entity="workspace",
        entity_id=workspace_id,
        details={"documentsProcessed": len(results)},
    )
    return {"documents": results, "documentsProcessed": len(results)}
