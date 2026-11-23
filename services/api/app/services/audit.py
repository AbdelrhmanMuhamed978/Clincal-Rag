"""Minimal append-only audit events for corpus and configuration changes."""
from __future__ import annotations

from typing import Any

from pymongo.asynchronous.database import AsyncDatabase

from app.repositories.common import new_id, now


async def log_event(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    user_id: str | None,
    action: str,
    entity: str,
    entity_id: str | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    await db.audit_events.insert_one(
        {
            "_id": new_id(),
            "workspaceId": workspace_id,
            "userId": user_id,
            "action": action,
            "entity": entity,
            "entityId": entity_id,
            "details": details or {},
            "createdAt": now(),
        }
    )
