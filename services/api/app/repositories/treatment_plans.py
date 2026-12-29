"""Workspace-scoped storage for deterministic treatment-plan drafts."""
from __future__ import annotations

from typing import Any

from app.repositories.common import now


async def create_plan(
    db: Any,
    *,
    workspace_id: str,
    plan: dict[str, Any],
    user_id: str,
) -> dict[str, Any]:
    """Insert a plan draft; the plan id doubles as the document ``_id``."""
    doc = {
        **plan,
        "_id": str(plan["planId"]),
        "workspaceId": workspace_id,
        "createdBy": user_id,
        "createdAt": now(),
    }
    await db.treatment_plans.insert_one(doc)
    return doc


async def get_plan(db: Any, *, workspace_id: str, plan_id: str) -> dict[str, Any] | None:
    return await db.treatment_plans.find_one(
        {"_id": plan_id, "workspaceId": workspace_id}
    )


async def list_plans(
    db: Any, *, workspace_id: str, limit: int = 50
) -> list[dict[str, Any]]:
    limit = max(1, min(int(limit), 200))
    cursor = (
        db.treatment_plans.find({"workspaceId": workspace_id})
        .sort([("createdAt", -1)])
        .limit(limit)
    )
    return await cursor.to_list(length=limit)
