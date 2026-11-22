"""Document upload, page retrieval and parse/chunk/index job dispatch."""
from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from pymongo.asynchronous.database import AsyncDatabase

from app.api.v1.serializers import document_out, page_out
from app.core.deps import ensure_verified, get_current_user, require_workspace_access
from app.core.errors import AppError, NotFound
from app.db.mongo import get_db
from app.models.schemas import (
    DocumentOut,
    DocumentUpdate,
    JobRefOut,
    MessageOut,
    Page,
    PageOut,
)
from app.repositories import content
from app.repositories.common import new_id
from app.services import files, jobs

router = APIRouter(prefix="/workspaces/{workspace_id}/documents", tags=["documents"])


@router.post("", response_model=DocumentOut, status_code=201)
async def upload_document(
    workspace_id: str,
    file: UploadFile = File(...),
    society: str | None = Form(default=None),
    year: int | None = Form(default=None),
    guidelineStatus: str = Form(default="final"),
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> DocumentOut:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    if guidelineStatus not in {"final", "draft"}:
        raise AppError("guidelineStatus must be 'final' or 'draft'")
    if year is not None and not (1900 <= year <= 2200):
        raise AppError("year is outside the allowed range")

    storage_id = new_id()
    storage_key, size, display_name = await files.save_pdf(
        upload=file, workspace_id=workspace_id, document_id=storage_id
    )
    document = await content.create_document(
        db,
        workspace_id=workspace_id,
        file_name=display_name,
        storage_key=storage_key,
        mime_type=file.content_type or "application/pdf",
        size=size,
        uploaded_by=str(user["_id"]),
        society=society,
        year=year,
        guideline_status=guidelineStatus,
    )
    return DocumentOut(**document_out(document))


@router.get("", response_model=Page[DocumentOut])
async def list_documents(
    workspace_id: str,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> Page[DocumentOut]:
    await require_workspace_access(db, workspace_id, user)
    documents, total = await content.list_documents(
        db, workspace_id, limit=limit, offset=offset
    )
    return Page[DocumentOut](
        items=[DocumentOut(**document_out(d)) for d in documents],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{document_id}", response_model=DocumentOut)
async def get_document(
    workspace_id: str,
    document_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> DocumentOut:
    await require_workspace_access(db, workspace_id, user)
    document = await content.get_document(db, workspace_id, document_id)
    if not document:
        raise NotFound("Document not found")
    return DocumentOut(**document_out(document))


@router.patch("/{document_id}", response_model=DocumentOut)
async def update_document(
    workspace_id: str,
    document_id: str,
    body: DocumentUpdate,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> DocumentOut:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    document = await content.get_document(db, workspace_id, document_id)
    if not document:
        raise NotFound("Document not found")
    await content.update_document_metadata(
        db,
        workspace_id,
        document_id,
        society=body.society,
        year=body.year,
        guideline_status=body.guidelineStatus,
    )
    updated = await content.get_document(db, workspace_id, document_id)
    assert updated is not None
    return DocumentOut(**document_out(updated))


@router.delete("/{document_id}", response_model=MessageOut)
async def delete_document(
    workspace_id: str,
    document_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> MessageOut:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    document = await content.get_document(db, workspace_id, document_id)
    if not document:
        raise NotFound("Document not found")
    if document.get("storageKey"):
        files.delete_file(document["storageKey"])
    await content.delete_document(db, workspace_id, document_id)
    return MessageOut(message="Document deleted")


@router.get("/{document_id}/pages", response_model=list[PageOut])
async def list_pages(
    workspace_id: str,
    document_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> list[PageOut]:
    await require_workspace_access(db, workspace_id, user)
    document = await content.get_document(db, workspace_id, document_id)
    if not document:
        raise NotFound("Document not found")
    pages = await content.list_pages(db, workspace_id, document_id)
    return [PageOut(**page_out(page)) for page in pages]


async def _enqueue_document_job(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    document_id: str,
    job_type: str,
    function: str,
) -> JobRefOut:
    job = await jobs.enqueue(
        db,
        workspace_id=workspace_id,
        job_type=job_type,
        function=function,
        payload={"documentId": document_id},
        document_id=document_id,
    )
    return JobRefOut(jobId=str(job["_id"]), status=job["status"])


@router.post("/{document_id}/parse", response_model=JobRefOut, status_code=202)
async def parse_document(
    workspace_id: str,
    document_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> JobRefOut:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    document = await content.get_document(db, workspace_id, document_id)
    if not document:
        raise NotFound("Document not found")
    return await _enqueue_document_job(
        db,
        workspace_id=workspace_id,
        document_id=document_id,
        job_type="parse",
        function="parse_document_task",
    )


@router.post("/{document_id}/chunk", response_model=JobRefOut, status_code=202)
async def chunk_document(
    workspace_id: str,
    document_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> JobRefOut:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    document = await content.get_document(db, workspace_id, document_id)
    if not document:
        raise NotFound("Document not found")
    return await _enqueue_document_job(
        db,
        workspace_id=workspace_id,
        document_id=document_id,
        job_type="chunk",
        function="chunk_document_task",
    )


@router.post("/{document_id}/index", response_model=JobRefOut, status_code=202)
async def index_document(
    workspace_id: str,
    document_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> JobRefOut:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    document = await content.get_document(db, workspace_id, document_id)
    if not document:
        raise NotFound("Document not found")
    return await _enqueue_document_job(
        db,
        workspace_id=workspace_id,
        document_id=document_id,
        job_type="index",
        function="index_document_task",
    )
