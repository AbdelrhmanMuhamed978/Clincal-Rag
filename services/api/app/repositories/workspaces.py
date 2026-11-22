"""Workspace, membership and workspace-settings persistence."""
from __future__ import annotations

from typing import Any

from pymongo.asynchronous.database import AsyncDatabase

from app.repositories.common import new_id, now


async def create_workspace(
    db: AsyncDatabase,
    *,
    name: str,
    owner_id: str,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    workspace = {
        "_id": new_id(),
        "name": name.strip(),
        "ownerId": owner_id,
        "createdAt": now(),
    }
    await db.workspaces.insert_one(workspace)
    try:
        await db.memberships.insert_one(
            {
                "_id": new_id(),
                "workspaceId": workspace["_id"],
                "userId": owner_id,
                "role": "owner",
                "createdAt": now(),
            }
        )
        await db.workspace_settings.update_one(
            {"workspaceId": workspace["_id"]},
            {
                "$setOnInsert": {
                    "_id": new_id(),
                    "workspaceId": workspace["_id"],
                    "llm": {
                        "provider": (settings or {}).get("llm_provider", "colab"),
                        "model": (settings or {}).get("llm_model"),
                    },
                    "updatedBy": owner_id,
                    "updatedAt": now(),
                }
            },
            upsert=True,
        )
    except Exception:
        await db.workspaces.delete_one({"_id": workspace["_id"]})
        raise
    return workspace


async def get_workspace(db: AsyncDatabase, workspace_id: str) -> dict[str, Any] | None:
    return await db.workspaces.find_one({"_id": workspace_id})


async def list_for_user(db: AsyncDatabase, user_id: str) -> list[dict[str, Any]]:
    memberships = await db.memberships.find({"userId": user_id}).to_list(length=None)
    if not memberships:
        return []
    by_ws = {m["workspaceId"]: m for m in memberships}
    workspaces = (
        await db.workspaces.find({"_id": {"$in": list(by_ws)}})
        .sort("createdAt", 1)
        .to_list(length=None)
    )
    out: list[dict[str, Any]] = []
    for workspace in workspaces:
        item = dict(workspace)
        item["role"] = by_ws[workspace["_id"]]["role"]
        out.append(item)
    return out


async def update_workspace(db: AsyncDatabase, workspace_id: str, name: str) -> None:
    await db.workspaces.update_one(
        {"_id": workspace_id},
        {"$set": {"name": name.strip(), "updatedAt": now()}},
    )


async def delete_workspace(db: AsyncDatabase, workspace_id: str) -> None:
    for collection in (
        db.chunks,
        db.document_pages,
        db.documents,
        db.configs,
        db.rules,
        db.test_cases,
        db.runs,
        db.jobs,
        db.workspace_settings,
        db.memberships,
    ):
        await collection.delete_many({"workspaceId": workspace_id})
    await db.workspaces.delete_one({"_id": workspace_id})


async def get_membership(
    db: AsyncDatabase, workspace_id: str, user_id: str
) -> dict[str, Any] | None:
    return await db.memberships.find_one(
        {"workspaceId": workspace_id, "userId": user_id}
    )


async def list_members(db: AsyncDatabase, workspace_id: str) -> list[dict[str, Any]]:
    memberships = await db.memberships.find({"workspaceId": workspace_id}).to_list(length=None)
    user_ids = [m["userId"] for m in memberships]
    users = await db.users.find({"_id": {"$in": user_ids}}).to_list(length=None)
    by_user = {u["_id"]: u for u in users}
    out = []
    for membership in memberships:
        user = by_user.get(membership["userId"], {})
        out.append(
            {
                "userId": membership["userId"],
                "email": user.get("email"),
                "displayName": user.get("displayName"),
                "role": membership["role"],
                "joinedAt": membership.get("createdAt"),
            }
        )
    return out


async def add_member(
    db: AsyncDatabase, *, workspace_id: str, user_id: str, role: str
) -> dict[str, Any]:
    membership = {
        "_id": new_id(),
        "workspaceId": workspace_id,
        "userId": user_id,
        "role": role,
        "createdAt": now(),
    }
    await db.memberships.insert_one(membership)
    return membership


async def update_member_role(
    db: AsyncDatabase, *, workspace_id: str, user_id: str, role: str
) -> None:
    await db.memberships.update_one(
        {"workspaceId": workspace_id, "userId": user_id},
        {"$set": {"role": role}},
    )


async def remove_member(db: AsyncDatabase, *, workspace_id: str, user_id: str) -> None:
    await db.memberships.delete_one({"workspaceId": workspace_id, "userId": user_id})


async def count_owners(db: AsyncDatabase, workspace_id: str) -> int:
    return await db.memberships.count_documents(
        {"workspaceId": workspace_id, "role": "owner"}
    )


async def get_settings(db: AsyncDatabase, workspace_id: str) -> dict[str, Any] | None:
    return await db.workspace_settings.find_one({"workspaceId": workspace_id})


async def upsert_llm_settings(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    user_id: str,
    provider: str,
    model: str | None,
) -> dict[str, Any]:
    await db.workspace_settings.update_one(
        {"workspaceId": workspace_id},
        {
            "$set": {
                "llm.provider": provider,
                "llm.model": model,
                "updatedBy": user_id,
                "updatedAt": now(),
            },
            "$setOnInsert": {
                "_id": new_id(),
                "workspaceId": workspace_id,
                "createdAt": now(),
            },
        },
        upsert=True,
    )
    settings = await get_settings(db, workspace_id)
    assert settings is not None
    return settings
