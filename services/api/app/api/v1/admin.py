"""Workspace data health for Compass / RedisInsight-based operations."""
from __future__ import annotations

from typing import Any

import redis.asyncio as redis
from fastapi import APIRouter, Depends
from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import get_settings
from app.core.deps import get_current_user, require_workspace_access
from app.db.indexes import _list_search_indexes
from app.db.mongo import get_db

router = APIRouter(prefix="/workspaces/{workspace_id}/admin", tags=["admin"])


@router.get("/data-health")
async def data_health(
    workspace_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> dict[str, Any]:
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    settings = get_settings()
    base = {"workspaceId": workspace_id}
    documents_total = await db.documents.count_documents(base)
    documents_indexed = await db.documents.count_documents(
        {**base, "status": "indexed"}
    )
    chunks_total = await db.chunks.count_documents(base)
    chunks_indexed = await db.chunks.count_documents(
        {**base, "indexStatus": "indexed"}
    )
    active_jobs = await db.jobs.count_documents(
        {**base, "status": {"$in": ["queued", "running"]}}
    )

    vector: dict[str, Any] | None = None
    text: dict[str, Any] | None = None
    try:
        indexes = await _list_search_indexes(db.chunks)
    except Exception:
        indexes = []
    for index in indexes:
        summary = {
            "name": index.get("name"),
            "status": index.get("status"),
            "queryable": bool(
                index.get("queryable") or index.get("status") == "READY"
            ),
        }
        if index.get("name") == settings.vector_index_name:
            vector = summary
        if index.get("name") == settings.text_index_name:
            text = summary

    queue_length: int | None = None
    client = redis.from_url(settings.redis_url)
    try:
        queue_length = int(await client.zcard("arq:queue"))
    except Exception:
        queue_length = None
    finally:
        await client.aclose()

    return {
        "documents": {"total": documents_total, "indexed": documents_indexed},
        "chunks": {"total": chunks_total, "indexed": chunks_indexed},
        "jobs": {"active": active_jobs},
        "vectorIndex": vector
        or {
            "name": settings.vector_index_name,
            "status": "missing",
            "queryable": False,
        },
        "textIndex": text
        or {
            "name": settings.text_index_name,
            "status": "missing",
            "queryable": False,
        },
        "hybridSearch": settings.hybrid_search_enabled,
        "redis": {"queueLength": queue_length},
    }
