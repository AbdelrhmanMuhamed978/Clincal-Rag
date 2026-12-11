"""Pinned structured memory for assistant conversations."""
from __future__ import annotations

from typing import Any

from pymongo.asynchronous.database import AsyncDatabase

from app.rag import memory
from app.repositories.common import now


async def get_memory(
    db: AsyncDatabase, *, workspace_id: str, conversation_id: str
) -> dict[str, Any]:
    document = await db.conversation_memory.find_one(
        {"workspaceId": workspace_id, "conversationId": conversation_id}
    )
    if document:
        return document
    return {
        "_id": conversation_id,
        "workspaceId": workspace_id,
        "conversationId": conversation_id,
        "facts": [],
        "updatedAt": None,
    }


async def add_extracted_facts(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    conversation_id: str,
    user_id: str,
    facts: list[dict[str, Any]],
) -> dict[str, Any]:
    current = await get_memory(
        db, workspace_id=workspace_id, conversation_id=conversation_id
    )
    merged = memory.merge_facts(current.get("facts") or [], facts, timestamp=now())
    await db.conversation_memory.update_one(
        {"workspaceId": workspace_id, "conversationId": conversation_id},
        {
            "$set": {
                "workspaceId": workspace_id,
                "conversationId": conversation_id,
                "userId": user_id,
                "facts": merged,
                "updatedAt": now(),
            },
            "$setOnInsert": {"createdAt": now()},
        },
        upsert=True,
    )
    return {**current, "facts": merged}


async def upsert_fact(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    conversation_id: str,
    user_id: str,
    fact: dict[str, Any],
) -> dict[str, Any]:
    current = await get_memory(
        db, workspace_id=workspace_id, conversation_id=conversation_id
    )
    fact = dict(fact)
    fact.setdefault("pinnedBy", "user")
    fact.setdefault("status", "active")
    fact.setdefault("confidence", "user")
    fact["updatedAt"] = now()
    facts = [dict(item) for item in current.get("facts") or [] if isinstance(item, dict)]
    key = str(fact.get("key") or "").strip()
    if not key:
        raise ValueError("Memory fact needs a key")
    for item in facts:
        if str(item.get("key") or "") == key and item.get("status", "active") == "active":
            item["status"] = "superseded"
            item["supersededAt"] = now()
    facts.append(fact)
    await db.conversation_memory.update_one(
        {"workspaceId": workspace_id, "conversationId": conversation_id},
        {
            "$set": {
                "workspaceId": workspace_id,
                "conversationId": conversation_id,
                "userId": user_id,
                "facts": facts,
                "updatedAt": now(),
            },
            "$setOnInsert": {"createdAt": now()},
        },
        upsert=True,
    )
    return {**current, "facts": facts}


async def delete_fact(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    conversation_id: str,
    key: str,
) -> dict[str, Any]:
    current = await get_memory(
        db, workspace_id=workspace_id, conversation_id=conversation_id
    )
    facts = [
        item
        for item in current.get("facts") or []
        if not (
            isinstance(item, dict)
            and str(item.get("key") or "") == key
            and item.get("status", "active") == "active"
        )
    ]
    await db.conversation_memory.update_one(
        {"workspaceId": workspace_id, "conversationId": conversation_id},
        {"$set": {"facts": facts, "updatedAt": now()}},
        upsert=True,
    )
    return {**current, "facts": facts}


async def clear(
    db: AsyncDatabase, *, workspace_id: str, conversation_id: str
) -> None:
    await db.conversation_memory.delete_one(
        {"workspaceId": workspace_id, "conversationId": conversation_id}
    )


def context(document: dict[str, Any]) -> str:
    return memory.memory_context(document.get("facts") or [])
