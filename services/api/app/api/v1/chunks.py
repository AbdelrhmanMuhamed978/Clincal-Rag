"""Chunk review, bulk acceptance and merging."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from pymongo.asynchronous.database import AsyncDatabase

from app.api.v1.serializers import chunk_out
from app.core.deps import ensure_verified, get_current_user, require_workspace_access
from app.core.errors import AppError, NotFound
from app.db.mongo import get_db
from app.models.schemas import (
    BulkAcceptIn,
    ChunkOut,
    ChunkUpdate,
    HighlightOut,
    MergeIn,
    MessageOut,
    Page,
)
from app.repositories import content
from app.services import audit, files, highlights

router = APIRouter(prefix="/workspaces/{workspace_id}/chunks", tags=["chunks"])


@router.get("", response_model=Page[ChunkOut])
async def list_chunks(
    workspace_id: str,
    documentId: str | None = Query(default=None),
    status: str | None = Query(default=None),
    indexStatus: str | None = Query(default=None),
    page: int | None = Query(default=None, ge=1),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> Page[ChunkOut]:
    await require_workspace_access(db, workspace_id, user)
    chunks, total = await content.list_chunks(
        db,
        workspace_id,
        document_id=documentId,
        status=status,
        index_status=indexStatus,
        page=page,
        limit=limit,
        offset=offset,
    )
    return Page[ChunkOut](
        items=[ChunkOut(**chunk_out(c)) for c in chunks],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{chunk_id}/highlight", response_model=HighlightOut)
async def chunk_highlight(
    workspace_id: str,
    chunk_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> HighlightOut:
    await require_workspace_access(db, workspace_id, user)
    chunk = await content.get_chunk(db, workspace_id, chunk_id)
    if not chunk:
        raise NotFound("Chunk not found")
    document = await content.get_document(db, workspace_id, chunk["documentId"])
    if not document or not document.get("storageKey"):
        raise NotFound("Document file not found")
    path = files.storage_path(document["storageKey"])
    metadata = chunk.get("metadata") or {}
    if metadata.get("table") and metadata.get("tableBBox"):
        payload = highlights.highlight_table(
            path,
            int(chunk["page"]),
            metadata["tableBBox"],
        )
    else:
        bboxes = None
        if chunk.get("pageStart") in (None, chunk.get("page")) and chunk.get("pageEnd") in (
            None,
            chunk.get("page"),
        ):
            bboxes = chunk.get("bboxes") or None
        payload = highlights.highlight_chunk(
            path,
            int(chunk["page"]),
            chunk["text"],
            bboxes=bboxes,
        )
    return HighlightOut(**payload)


@router.get("/{chunk_id}", response_model=ChunkOut)
async def get_chunk(
    workspace_id: str,
    chunk_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> ChunkOut:
    await require_workspace_access(db, workspace_id, user)
    chunk = await content.get_chunk(db, workspace_id, chunk_id)
    if not chunk or chunk.get("status") == "deleted":
        raise NotFound("Chunk not found")
    return ChunkOut(**chunk_out(chunk))


@router.patch("/{chunk_id}", response_model=ChunkOut)
async def review_chunk(
    workspace_id: str,
    chunk_id: str,
    body: ChunkUpdate,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> ChunkOut:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    chunk = await content.get_chunk(db, workspace_id, chunk_id)
    if not chunk:
        raise NotFound("Chunk not found")
    fields = body.model_dump(exclude_none=True)
    if not fields:
        return ChunkOut(**chunk_out(chunk))
    if "text" in fields and fields["text"] != chunk.get("text"):
        from app.rag import chunker

        document = await content.get_document(
            db, workspace_id, str(chunk["documentId"])
        )
        edited = {**chunk, "text": fields["text"], "semantic": ""}
        if fields.get("section") is not None:
            edited["section"] = fields["section"]
        fields.update(
            {
                "contextHeader": chunker.context_header(document or {}, edited),
                "semantic": "",
                "embeddingText": chunker.embedding_text(edited),
                "indexStatus": "not_indexed",
                "embedding": None,
                "embeddingModel": None,
                "embeddingDim": None,
                "embeddingHash": None,
                "contentHash": chunker.content_hash(fields["text"]),
            }
        )
    await content.update_chunk(
        db, workspace_id, chunk_id, fields, reviewed_by=str(user["_id"])
    )
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="chunk.updated",
        entity="chunk",
        entity_id=chunk_id,
        details={"fields": list(fields.keys())},
    )
    updated = await content.get_chunk(db, workspace_id, chunk_id)
    assert updated is not None
    return ChunkOut(**chunk_out(updated))


@router.delete("/{chunk_id}", response_model=MessageOut)
async def delete_chunk(
    workspace_id: str,
    chunk_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> MessageOut:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    chunk = await content.get_chunk(db, workspace_id, chunk_id)
    if not chunk:
        raise NotFound("Chunk not found")
    deleted = await content.soft_delete_chunk(
        db, workspace_id, chunk_id, str(user["_id"])
    )
    if not deleted:
        raise NotFound("Chunk not found")
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="chunk.archived",
        entity="chunk",
        entity_id=chunk_id,
    )
    return MessageOut(message="Chunk archived")


@router.post("/bulk-accept", response_model=MessageOut)
async def bulk_accept(
    workspace_id: str,
    body: BulkAcceptIn,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> MessageOut:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    count = await content.bulk_accept(
        db,
        workspace_id,
        document_id=body.documentId,
        reviewed_by=str(user["_id"]),
    )
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="chunk.bulk_accepted",
        entity="document",
        entity_id=body.documentId,
        details={"count": count},
    )
    return MessageOut(message=f"Accepted {count} chunks")


@router.post("/merge", response_model=ChunkOut)
async def merge_chunks(
    workspace_id: str,
    body: MergeIn,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> ChunkOut:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    merged = await content.merge_chunks(
        db, workspace_id, body.ids, str(user["_id"])
    )
    if not merged:
        raise AppError("Select at least two chunks from the same document")
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="chunk.merged",
        entity="chunk",
        entity_id=str(merged["_id"]),
        details={"sourceIds": body.ids},
    )
    return ChunkOut(**chunk_out(merged))
