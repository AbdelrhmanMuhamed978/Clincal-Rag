"""Assistant-mode conversations, streaming chat, and reviewable proposals."""
from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse
from pymongo.asynchronous.database import AsyncDatabase

from app.core.deps import ensure_verified, get_current_user, require_workspace_access
from app.core.errors import NotFound
from app.core.rate_limit import limiter
from app.db.mongo import get_db
from app.models.schemas import AssistantChatIn, ConversationCreateIn
from app.repositories import conversations as conversations_repo
from app.services import assistant, proposals
from app.services.inference import get_inference_service

router = APIRouter(prefix="/workspaces/{workspace_id}", tags=["assistant"])


def _conversation_out(doc: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(doc["_id"]),
        "workspaceId": doc["workspaceId"],
        "title": doc.get("title"),
        "model": doc.get("model"),
        "speedMode": doc.get("speedMode"),
        "reasoningEffort": doc.get("reasoningEffort"),
        "summary": doc.get("summary"),
        "tokenCount": doc.get("tokenCount", 0),
        "messageCount": doc.get("messageCount", 0),
        "createdAt": doc.get("createdAt"),
        "updatedAt": doc.get("updatedAt"),
    }


def _message_out(doc: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(doc["_id"]),
        "conversationId": doc.get("conversationId"),
        "role": doc.get("role"),
        "content": doc.get("content"),
        "citations": doc.get("citations") or [],
        "answer": doc.get("answer"),
        "toolCalls": doc.get("toolCalls") or [],
        "usage": doc.get("usage") or {},
        "meta": doc.get("meta") or {},
        "createdAt": doc.get("createdAt"),
    }


@router.get("/conversations")
async def list_conversations(
    workspace_id: str,
    limit: int = Query(default=30, ge=1, le=100),
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> list[dict[str, Any]]:
    await require_workspace_access(db, workspace_id, user)
    items = await conversations_repo.list_conversations(
        db, workspace_id, str(user["_id"]), limit=limit
    )
    return [_conversation_out(item) for item in items]


@router.post("/conversations", status_code=201)
async def create_conversation(
    workspace_id: str,
    body: ConversationCreateIn,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> dict[str, Any]:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    conversation = await conversations_repo.create_conversation(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        title=body.title,
        model=body.model,
        speed_mode=body.speedMode,
        reasoning_effort=body.reasoningEffort,
    )
    return _conversation_out(conversation)


@router.get("/conversations/{conversation_id}")
async def get_conversation(
    workspace_id: str,
    conversation_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> dict[str, Any]:
    await require_workspace_access(db, workspace_id, user)
    conversation = await conversations_repo.get_conversation(
        db, workspace_id, conversation_id, str(user["_id"])
    )
    if not conversation:
        raise NotFound("Conversation not found")
    messages = await conversations_repo.list_messages(db, conversation_id)
    return {
        "conversation": _conversation_out(conversation),
        "messages": [_message_out(message) for message in messages],
    }


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(
    workspace_id: str,
    conversation_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> dict[str, str]:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    deleted = await conversations_repo.delete_conversation(
        db, workspace_id, conversation_id, str(user["_id"])
    )
    if not deleted:
        raise NotFound("Conversation not found")
    return {"message": "Conversation deleted"}


@router.post("/assistant/chat")
@limiter.limit("20/minute")
async def chat(
    request: Request,
    workspace_id: str,
    body: AssistantChatIn,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> StreamingResponse:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    inference = get_inference_service()
    return StreamingResponse(
        assistant.stream_chat(
            db,
            inference=inference,
            workspace_id=workspace_id,
            user=user,
            body=body.model_dump(),
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/proposals")
async def list_proposals(
    workspace_id: str,
    status: Literal["pending", "applied", "rejected"] | None = None,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> list[dict[str, Any]]:
    await require_workspace_access(db, workspace_id, user)
    items = await proposals.list_proposals(db, workspace_id, status=status)
    return [
        {
            "id": str(item["_id"]),
            "type": item.get("type"),
            "status": item.get("status"),
            "summary": item.get("summary"),
            "payload": item.get("payload"),
            "result": item.get("result"),
            "conversationId": item.get("conversationId"),
            "createdAt": item.get("createdAt"),
            "resolvedAt": item.get("resolvedAt"),
        }
        for item in items
    ]


@router.post("/proposals/{proposal_id}/approve")
async def approve_proposal(
    workspace_id: str,
    proposal_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> dict[str, Any]:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    return await proposals.resolve_proposal(
        db,
        workspace_id=workspace_id,
        proposal_id=proposal_id,
        user_id=str(user["_id"]),
        approve=True,
    )


@router.post("/proposals/{proposal_id}/reject")
async def reject_proposal(
    workspace_id: str,
    proposal_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> dict[str, Any]:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    return await proposals.resolve_proposal(
        db,
        workspace_id=workspace_id,
        proposal_id=proposal_id,
        user_id=str(user["_id"]),
        approve=False,
    )
