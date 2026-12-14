"""Reviewable proposals for assistant-initiated corpus changes."""
from __future__ import annotations

import hashlib
from typing import Any

from pymongo.asynchronous.database import AsyncDatabase

from app.core.errors import AppError, NotFound
from app.rag import chunker
from app.repositories import content
from app.repositories.common import new_id, now
from app.services import audit, jobs


async def create_proposal(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    conversation_id: str | None,
    user_id: str,
    proposal_type: str,
    payload: dict[str, Any],
    summary: str,
) -> dict[str, Any]:
    proposal = {
        "_id": new_id(),
        "workspaceId": workspace_id,
        "conversationId": conversation_id,
        "createdBy": user_id,
        "type": proposal_type,
        "payload": payload,
        "summary": summary,
        "status": "pending",
        "createdAt": now(),
        "resolvedAt": None,
        "resolvedBy": None,
        "result": None,
    }
    await db.proposals.insert_one(proposal)
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=user_id,
        action="proposal.created",
        entity="proposal",
        entity_id=str(proposal["_id"]),
        details={"type": proposal_type},
    )
    return proposal


async def list_proposals(
    db: AsyncDatabase, workspace_id: str, *, status: str | None = None
) -> list[dict[str, Any]]:
    query: dict[str, Any] = {"workspaceId": workspace_id}
    if status:
        query["status"] = status
    return (
        await db.proposals.find(query).sort("createdAt", -1).limit(100).to_list(length=100)
    )


async def _apply(
    db: AsyncDatabase,
    proposal: dict[str, Any],
    *,
    user_id: str,
) -> dict[str, Any]:
    payload = proposal.get("payload") or {}
    kind = proposal.get("type")
    if kind == "chunk_edit":
        chunk = await content.get_chunk(
            db, proposal["workspaceId"], str(payload.get("chunkId"))
        )
        if not chunk:
            raise NotFound("Chunk not found")
        text = str(payload.get("text") or "").strip()
        if not text:
            raise AppError("Edited chunk text is empty")
        document = await content.get_document(
            db, proposal["workspaceId"], str(chunk["documentId"])
        )
        edited = {**chunk, "text": text, "semantic": ""}
        await content.update_chunk(
            db,
            proposal["workspaceId"],
            str(chunk["_id"]),
            {
                "text": text,
                "contextHeader": chunker.context_header(document or {}, edited),
                "semantic": "",
                "embeddingText": chunker.embedding_text(edited),
                "status": "pending",
                "indexStatus": "not_indexed",
                "contentHash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "embedding": None,
                "embeddingModel": None,
                "embeddingDim": None,
                "embeddingHash": None,
            },
            reviewed_by=user_id,
        )
        return {"chunkId": str(chunk["_id"]), "status": "pending"}
    if kind == "merge":
        ids = [str(value) for value in payload.get("ids") or []]
        merged = await content.merge_chunks(db, proposal["workspaceId"], ids, user_id)
        if not merged:
            raise AppError("Select at least two chunks from the same document")
        return {"chunkId": str(merged["_id"])}
    if kind == "split":
        chunk = await content.get_chunk(
            db, proposal["workspaceId"], str(payload.get("chunkId"))
        )
        if not chunk:
            raise NotFound("Chunk not found")
        texts = [str(value).strip() for value in payload.get("texts") or [] if str(value).strip()]
        if len(texts) < 2:
            raise AppError("A split proposal needs at least two text parts")
        document_id = chunk["documentId"]
        document = await content.get_document(
            db, proposal["workspaceId"], str(document_id)
        )
        base_index = int(chunk.get("chunkIndex") or 0)
        docs = []
        for offset, text in enumerate(texts):
            part = {**chunk, "text": text, "semantic": ""}
            docs.append(
                {
                    **chunk,
                    "_id": new_id(),
                    "text": text,
                    "contextHeader": chunker.context_header(document or {}, part),
                    "semantic": "",
                    "embeddingText": chunker.embedding_text(part),
                    "chunkIndex": base_index + offset,
                    "status": "pending",
                    "indexStatus": "not_indexed",
                    "contentHash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    "embedding": None,
                    "embeddingModel": None,
                    "embeddingDim": None,
                    "embeddingHash": None,
                    "reviewedBy": user_id,
                    "reviewedAt": now(),
                    "createdAt": now(),
                }
            )
        await content.soft_delete_chunk(
            db, proposal["workspaceId"], str(chunk["_id"]), user_id
        )
        await content.insert_chunks(db, docs)
        return {"chunkIds": [str(doc["_id"]) for doc in docs], "documentId": document_id}
    if kind == "archive":
        chunk_id = str(payload.get("chunkId"))
        deleted = await content.soft_delete_chunk(
            db, proposal["workspaceId"], chunk_id, user_id
        )
        if not deleted:
            raise NotFound("Chunk not found")
        return {"chunkId": chunk_id, "status": "deleted"}
    if kind in {"reparse", "rechunk"}:
        document_id = str(payload.get("documentId"))
        function = "parse_document_task" if kind == "reparse" else "chunk_document_task"
        job = await jobs.enqueue(
            db,
            workspace_id=proposal["workspaceId"],
            job_type=kind,
            function=function,
            payload={"documentId": document_id},
            document_id=document_id,
        )
        return {"jobId": str(job["_id"]), "documentId": document_id}
    raise AppError("Unknown proposal type")


async def resolve_proposal(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    proposal_id: str,
    user_id: str,
    approve: bool,
) -> dict[str, Any]:
    proposal = await db.proposals.find_one(
        {"_id": proposal_id, "workspaceId": workspace_id}
    )
    if not proposal:
        raise NotFound("Proposal not found")
    if proposal.get("status") != "pending":
        raise AppError("Proposal is already resolved")
    if not approve:
        await db.proposals.update_one(
            {"_id": proposal_id, "workspaceId": workspace_id},
            {
                "$set": {
                    "status": "rejected",
                    "resolvedAt": now(),
                    "resolvedBy": user_id,
                }
            },
        )
        await audit.log_event(
            db,
            workspace_id=workspace_id,
            user_id=user_id,
            action="proposal.rejected",
            entity="proposal",
            entity_id=proposal_id,
            details={"type": proposal.get("type")},
        )
        return {"id": proposal_id, "status": "rejected"}
    result = await _apply(db, proposal, user_id=user_id)
    await db.proposals.update_one(
        {"_id": proposal_id, "workspaceId": workspace_id},
        {
            "$set": {
                "status": "applied",
                "resolvedAt": now(),
                "resolvedBy": user_id,
                "result": result,
            }
        },
    )
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=user_id,
        action="proposal.applied",
        entity="proposal",
        entity_id=proposal_id,
        details={"type": proposal.get("type"), "result": result},
    )
    return {"id": proposal_id, "status": "applied", "result": result}
