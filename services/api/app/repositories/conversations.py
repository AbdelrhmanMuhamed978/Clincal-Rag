"""Conversation and message persistence for assistant mode."""
from __future__ import annotations

from typing import Any

from pymongo.asynchronous.database import AsyncDatabase

from app.repositories.common import new_id, now


async def create_conversation(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    user_id: str,
    title: str,
    model: str | None,
    speed_mode: str,
    reasoning_effort: str | None,
) -> dict[str, Any]:
    conversation = {
        "_id": new_id(),
        "workspaceId": workspace_id,
        "userId": user_id,
        "title": title[:160] or "New conversation",
        "model": model,
        "speedMode": speed_mode,
        "reasoningEffort": reasoning_effort,
        "summary": "",
        "tokenCount": 0,
        "messageCount": 0,
        "createdAt": now(),
        "updatedAt": now(),
    }
    await db.conversations.insert_one(conversation)
    return conversation


async def list_conversations(
    db: AsyncDatabase, workspace_id: str, user_id: str, *, limit: int = 30
) -> list[dict[str, Any]]:
    return (
        await db.conversations.find(
            {"workspaceId": workspace_id, "userId": user_id}
        )
        .sort("updatedAt", -1)
        .limit(limit)
        .to_list(length=limit)
    )


async def get_conversation(
    db: AsyncDatabase, workspace_id: str, conversation_id: str, user_id: str | None = None
) -> dict[str, Any] | None:
    query: dict[str, Any] = {
        "_id": conversation_id,
        "workspaceId": workspace_id,
    }
    if user_id:
        query["userId"] = user_id
    return await db.conversations.find_one(query)


async def update_conversation(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    conversation_id: str,
    fields: dict[str, Any],
) -> None:
    await db.conversations.update_one(
        {"_id": conversation_id, "workspaceId": workspace_id},
        {"$set": {**fields, "updatedAt": now()}},
    )


async def delete_conversation(
    db: AsyncDatabase, workspace_id: str, conversation_id: str, user_id: str
) -> bool:
    result = await db.conversations.delete_one(
        {"_id": conversation_id, "workspaceId": workspace_id, "userId": user_id}
    )
    await db.messages.delete_many(
        {
            "_id": {"$exists": True},
            "conversationId": conversation_id,
            "workspaceId": workspace_id,
        }
    )
    return bool(result.deleted_count)


async def add_message(
    db: AsyncDatabase,
    *,
    conversation_id: str,
    workspace_id: str,
    role: str,
    content: str,
    citations: list[dict[str, Any]] | None = None,
    answer: dict[str, Any] | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    usage: dict[str, Any] | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    message = {
        "_id": new_id(),
        "conversationId": conversation_id,
        "workspaceId": workspace_id,
        "role": role,
        "content": content,
        "citations": citations or [],
        "answer": answer,
        "toolCalls": tool_calls or [],
        "usage": usage or {},
        "meta": meta or {},
        "createdAt": now(),
    }
    await db.messages.insert_one(message)
    await db.conversations.update_one(
        {"_id": conversation_id, "workspaceId": workspace_id},
        {"$inc": {"messageCount": 1}, "$set": {"updatedAt": now()}},
    )
    return message


async def list_messages(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    conversation_id: str,
    limit: int = 100,
) -> list[dict[str, Any]]:
    items = (
        await db.messages.find(
            {
                "conversationId": conversation_id,
                "workspaceId": workspace_id,
            }
        )
        .sort("createdAt", 1)
        .to_list(length=None)
    )
    return items[-limit:]


async def recent_messages(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    conversation_id: str,
    limit: int = 10,
) -> list[dict[str, Any]]:
    items = (
        await db.messages.find(
            {
                "conversationId": conversation_id,
                "workspaceId": workspace_id,
            }
        )
        .sort("createdAt", -1)
        .limit(limit)
        .to_list(length=limit)
    )
    return list(reversed(items))
