"""Minimal append-only audit events for corpus and configuration changes.

Every audit record is written through :func:`log_event`; nothing else in the
application inserts into ``audit_events``. Details must stay content-free (ids,
counts, enum values) because audit records outlive the records they describe.
"""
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
    retention_protected: bool = False,
) -> None:
    event: dict[str, Any] = {
        "_id": new_id(),
        "workspaceId": workspace_id,
        "userId": user_id,
        "action": action,
        "entity": entity,
        "entityId": entity_id,
        "details": details or {},
        "createdAt": now(),
    }
    if retention_protected:
        event["retentionProtected"] = True
    await db.audit_events.insert_one(event)
