"""Document upload, page retrieval and parse/chunk/index job dispatch."""
from __future__ import annotations

import base64
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from fastapi.responses import FileResponse
from pymongo.asynchronous.database import AsyncDatabase

from app.api.v1.serializers import document_out, page_out
from app.core.deps import ensure_verified, get_current_user, require_workspace_access
from app.core.errors import AppError, NotFound
from app.db.mongo import get_db
from app.models.schemas import (
    ChunkingPlan,
    ChunkQAFixIn,
    ChunkQAOut,
    ChunkStatsOut,
    DocumentOut,
    DocumentProfileOut,
    DocumentProfileUpdate,
    DocumentUpdate,
    JobRefOut,
    MessageOut,
    Page,
    PageOut,
)
from app.repositories import content
from app.repositories import runs as runs_repo
from app.repositories.common import new_id
from app.services import audit, chunk_qa, files, jobs

router = APIRouter(prefix="/workspaces/{workspace_id}/documents", tags=["documents"])


def _job_summary(job: dict) -> dict:
    return {
        "id": str(job["_id"]),
        "type": job.get("type", ""),
        "status": job.get("status", ""),
        "progress": int(job.get("progress") or 0),
        "message": job.get("message"),
        "error": job.get("error"),
    }


async def _document_payloads(
    db: AsyncDatabase, workspace_id: str, documents: list[dict]
) -> list[DocumentOut]:
    ids = [document["_id"] for document in documents]
    jobs = await runs_repo.active_jobs_for_documents(db, workspace_id, ids)
    semantic_jobs = await runs_repo.active_jobs_for_documents(
        db, workspace_id, ids, job_type="semantic"
    )
    stats = await content.chunk_stats(db, workspace_id, ids)
    items: list[DocumentOut] = []
    for document in documents:
        payload = document_out(document) or {}
        job = jobs.get(document["_id"])
        semantic_job = semantic_jobs.get(document["_id"])
        payload["activeJob"] = _job_summary(job) if job else None
        payload["semanticJob"] = (
            _job_summary(semantic_job) if semantic_job else None
        )
        payload["chunkStats"] = stats.get(document["_id"]) or ChunkStatsOut().model_dump()
        payload["hasPlan"] = bool(document.get("chunkingPlan"))
        payload["planSource"] = document.get("planSource")
        profile = document.get("documentProfile") or {}
        profile_metadata = profile.get("metadata") or {}
        profile_suggested = profile_metadata.get("suggested") or {}
        payload["title"] = document.get("title") or ""
        payload["profileTitle"] = profile_suggested.get("title") or ""
        payload["documentScope"] = profile.get("documentScope") or ""
        payload["hasChunkQA"] = bool(document.get("chunkQA"))
        fallback_error = next(
            (
                str(risk).removeprefix("LLM profiler fallback: ").strip()
                for risk in profile.get("risks") or []
                if str(risk).startswith("LLM profiler fallback:")
            ),
            None,
        )
        payload["planError"] = profile.get("planError") or fallback_error
        payload["profileStale"] = bool(profile.get("profileStale"))
        payload["indexError"] = document.get("indexError")
        payload["indexErrorRetryable"] = bool(document.get("indexErrorRetryable"))
        chunking_plan = document.get("chunkingPlan") or {}
        profile_plan = profile.get("plan") or {}
        payload["chunkerStrategy"] = chunking_plan.get("chunkerStrategy") or profile_plan.get(
            "chunkerStrategy"
        )
        payload["pageByPage"] = bool(
            chunking_plan.get("pageByPage") or profile_plan.get("pageByPage")
        )
        items.append(DocumentOut(**payload))
    return items


async def _document_response(
    db: AsyncDatabase, workspace_id: str, document: dict
) -> DocumentOut:
    return (await _document_payloads(db, workspace_id, [document]))[0]


@router.post("", response_model=DocumentOut, status_code=201)
async def upload_document(
    workspace_id: str,
    file: UploadFile = File(...),
    society: str | None = Form(default=None),
    year: int | None = Form(default=None),
    guidelineStatus: str = Form(default="final"),
    documentType: str = Form(default="guideline"),
    version: str | None = Form(default=None),
    publicationDate: datetime | None = Form(default=None),
    supersedes: str | None = Form(default=None),
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> DocumentOut:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    if guidelineStatus not in {"final", "draft"}:
        raise AppError("guidelineStatus must be 'final' or 'draft'")
    if documentType not in {"guideline", "local_policy"}:
        raise AppError("documentType must be 'guideline' or 'local_policy'")
    if year is not None and not (1900 <= year <= 2200):
        raise AppError("year is outside the allowed range")
    if version is not None and len(version) > 60:
        raise AppError("version must be 60 characters or fewer")
    if supersedes:
        replaced = await content.get_document(db, workspace_id, supersedes)
        if not replaced:
            raise AppError("The superseded document was not found in this workspace")
        if replaced.get("supersededBy"):
            raise AppError("The superseded document is already superseded")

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
        document_type=documentType,
        version=version,
        publication_date=publicationDate,
    )
    if supersedes:
        await content.link_supersession(
            db,
            workspace_id,
            document_id=document["_id"],
            supersedes_id=supersedes,
        )
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="document.uploaded",
        entity="document",
        entity_id=str(document["_id"]),
        details={
            "fileName": display_name,
            "size": size,
            "guidelineStatus": guidelineStatus,
            "version": version,
            "publicationDate": publicationDate.isoformat() if publicationDate else None,
            "supersedes": supersedes,
        },
    )
    refreshed = await content.get_document(db, workspace_id, document["_id"])
    return await _document_response(db, workspace_id, refreshed or document)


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
        items=await _document_payloads(db, workspace_id, documents),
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
    return await _document_response(db, workspace_id, document)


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
    if body.version is not None and len(body.version) > 60:
        raise AppError("version must be 60 characters or fewer")
    if body.supersedes:
        if body.supersedes == document_id:
            raise AppError("A document cannot supersede itself")
        replaced = await content.get_document(db, workspace_id, body.supersedes)
        if not replaced:
            raise AppError("The superseded document was not found in this workspace")
        if replaced.get("supersedes") == document_id:
            raise AppError("This supersession would create a cycle")
        if (
            replaced.get("supersededBy")
            and replaced["supersededBy"] != document_id
        ):
            raise AppError("The superseded document is already superseded")
    await content.update_document_metadata(
        db,
        workspace_id,
        document_id,
        title=body.title,
        society=body.society,
        year=body.year,
        guideline_status=body.guidelineStatus,
        document_type=body.documentType,
        version=body.version,
        publication_date=body.publicationDate,
    )
    if body.supersedes:
        await content.link_supersession(
            db,
            workspace_id,
            document_id=document_id,
            supersedes_id=body.supersedes,
        )
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="document.updated",
        entity="document",
        entity_id=document_id,
        details={
            "fields": [
                name
                for name in (
                    "title",
                    "society",
                    "year",
                    "guidelineStatus",
                    "documentType",
                    "version",
                    "publicationDate",
                    "supersedes",
                )
                if getattr(body, name) is not None
            ]
        },
    )
    updated = await content.get_document(db, workspace_id, document_id)
    assert updated is not None
    return await _document_response(db, workspace_id, updated)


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
    active = await runs_repo.find_active_document_job(db, workspace_id, document_id)
    if active:
        raise AppError("A background job is running for this document")
    if document.get("storageKey"):
        files.delete_file(document["storageKey"])
    await content.delete_document(db, workspace_id, document_id)
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="document.deleted",
        entity="document",
        entity_id=document_id,
        details={"fileName": document.get("fileName")},
    )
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


@router.get("/{document_id}/pages/{page}", response_model=PageOut)
async def get_page(
    workspace_id: str,
    document_id: str,
    page: int,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> PageOut:
    await require_workspace_access(db, workspace_id, user)
    page_doc = await content.get_page(db, workspace_id, document_id, page)
    if not page_doc:
        raise NotFound("Page not found")
    return PageOut(**page_out(page_doc))


@router.get("/{document_id}/profile", response_model=DocumentProfileOut)
async def get_document_profile(
    workspace_id: str,
    document_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> DocumentProfileOut:
    await require_workspace_access(db, workspace_id, user)
    document = await content.get_document(db, workspace_id, document_id)
    if not document or not document.get("documentProfile"):
        raise NotFound("Document profile not found")
    return DocumentProfileOut(**document["documentProfile"])


@router.post("/{document_id}/profile", response_model=JobRefOut, status_code=202)
async def profile_document(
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
        user_id=str(user["_id"]),
        job_type="profile",
        function="profile_document_task",
    )


@router.patch("/{document_id}/profile", response_model=DocumentProfileOut)
async def update_document_profile(
    workspace_id: str,
    document_id: str,
    body: DocumentProfileUpdate,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> DocumentProfileOut:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    document = await content.get_document(db, workspace_id, document_id)
    if not document:
        raise NotFound("Document not found")
    from app.services import document_profile

    profile = dict(document.get("documentProfile") or {})
    existing_plan = dict(profile.get("plan") or document.get("chunkingPlan") or {})
    exclude_pages = (
        body.excludePages
        if body.excludePages is not None
        else list(existing_plan.get("excludePages") or [])
    )
    grade_system = (
        body.gradeSystem
        if body.gradeSystem is not None
        else str(existing_plan.get("gradeSystem") or "")
    )
    notes = body.notes if body.notes is not None else str(existing_plan.get("notes") or "")
    page_by_page = (
        body.pageByPage
        if body.pageByPage is not None
        else bool(existing_plan.get("pageByPage"))
    )
    method = (
        body.chunkerStrategy
        if body.chunkerStrategy is not None
        else str(existing_plan.get("chunkerStrategy") or "structure_v3")
    )
    plan = document_profile._coerce_plan(
        {"excludePages": exclude_pages, "gradeSystem": grade_system, "notes": notes},
        int(document.get("pageCount") or 0) or 10_000,
        page_by_page=page_by_page,
        chunker_strategy=method,
    )
    profile["documentId"] = document_id
    profile.setdefault("metadata", {})
    profile.setdefault("samplePages", [])
    profile["plan"] = plan.model_dump()
    profile["planSource"] = "manual"
    profile["planError"] = None
    profile["documentScope"] = (
        body.documentScope
        if body.documentScope is not None
        else str(profile.get("documentScope") or "")
    )
    profile["risks"] = list(profile.get("risks") or [])
    profile["llmMeta"] = dict(profile.get("llmMeta") or {})
    if not profile.get("createdAt"):
        profile["createdAt"] = datetime.now(UTC)
    if body.title is not None or body.society is not None or body.year is not None:
        await content.update_document_metadata(
            db,
            workspace_id,
            document_id,
            title=body.title,
            society=body.society,
            year=body.year,
        )
    await content.set_document_profile(
        db,
        workspace_id=workspace_id,
        document_id=document_id,
        profile=profile,
        plan=plan.model_dump(),
        source="manual",
    )
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="document.profile_updated",
        entity="document",
        entity_id=document_id,
        details={
            "excludePages": plan.excludePages,
            "gradeSystem": plan.gradeSystem,
            "scope": bool(profile["documentScope"]),
            "pageByPage": plan.pageByPage,
            "chunkerStrategy": plan.chunkerStrategy,
        },
    )
    return DocumentProfileOut(**profile)


@router.patch("/{document_id}/chunking-plan", response_model=DocumentProfileOut)
async def update_chunking_plan(
    workspace_id: str,
    document_id: str,
    body: ChunkingPlan,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> DocumentProfileOut:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    document = await content.get_document(db, workspace_id, document_id)
    if not document:
        raise NotFound("Document not found")
    profile = document.get("documentProfile") or {
        "documentId": document_id,
        "metadata": {},
        "samplePages": [],
        "plan": body.model_dump(),
        "planSource": "manual",
        "model": None,
        "confidence": None,
        "risks": [],
        "llmMeta": {},
        "createdAt": datetime.now(UTC),
    }
    plan_payload = body.model_dump()
    # Chunking is deterministic structure_v3; ignore any boundary overrides.
    from app.services import document_profile

    deterministic = document_profile._coerce_plan(
        {
            "excludePages": body.excludePages,
            "gradeSystem": body.gradeSystem,
            "notes": body.notes,
        },
        int(document.get("pageCount") or 0) or 10_000,
        page_by_page=bool(body.pageByPage),
        chunker_strategy=body.chunkerStrategy,
    ).model_dump()
    plan_payload.update(deterministic)
    profile["plan"] = plan_payload
    profile["planSource"] = "manual"
    await content.set_document_profile(
        db,
        workspace_id=workspace_id,
        document_id=document_id,
        profile=profile,
        plan=plan_payload,
        source="manual",
    )
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="document.plan_updated",
        entity="document",
        entity_id=document_id,
        details={
            "planSource": "manual",
            "pageByPage": bool(plan_payload.get("pageByPage")),
            "chunkerStrategy": plan_payload.get("chunkerStrategy"),
        },
    )
    return DocumentProfileOut(**profile)


@router.get("/{document_id}/chunk-qa", response_model=ChunkQAOut)
async def get_chunk_qa(
    workspace_id: str,
    document_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> ChunkQAOut:
    await require_workspace_access(db, workspace_id, user)
    document = await content.get_document(db, workspace_id, document_id)
    if not document or not document.get("chunkQA"):
        raise NotFound("Chunk QA has not been run")
    return ChunkQAOut(**document["chunkQA"])


@router.post("/{document_id}/chunk-qa", response_model=JobRefOut, status_code=202)
async def run_chunk_qa(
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
        user_id=str(user["_id"]),
        job_type="chunk_qa",
        function="chunk_qa_task",
    )


@router.post("/{document_id}/chunk-qa/fix")
async def fix_chunk_qa_issue(
    workspace_id: str,
    document_id: str,
    body: ChunkQAFixIn,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> dict:
    """Apply one QA suggestion (merge/split/reject or a rechunk job)."""
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    document = await content.get_document(db, workspace_id, document_id)
    if not document:
        raise NotFound("Document not found")
    result = await chunk_qa.apply_fix(
        db,
        workspace_id=workspace_id,
        document_id=document_id,
        issue=body.model_dump(),
        user_id=str(user["_id"]),
    )
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="chunk_qa.fix_applied",
        entity="document",
        entity_id=document_id,
        details={"type": body.type, "suggestion": body.suggestion},
    )
    return {"message": f"Applied {result.get('action')} fix", "result": result}


@router.get("/{document_id}/file")
async def get_document_file(
    workspace_id: str,
    document_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> FileResponse:
    await require_workspace_access(db, workspace_id, user)
    document = await content.get_document(db, workspace_id, document_id)
    if not document:
        raise NotFound("Document not found")
    storage_key = document.get("storageKey")
    if not storage_key:
        raise NotFound("Stored document file not found")
    path = files.storage_path(storage_key)
    if not path.exists():
        raise NotFound("Stored document file not found")
    return FileResponse(
        path,
        media_type="application/pdf",
        filename=document.get("fileName") or "document.pdf",
        content_disposition_type="inline",
    )


@router.get("/{document_id}/file-data")
async def get_document_file_data(
    workspace_id: str,
    document_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> dict[str, str]:
    """Return PDF bytes as JSON for browser viewers that intercept PDF MIME types."""
    await require_workspace_access(db, workspace_id, user)
    document = await content.get_document(db, workspace_id, document_id)
    if not document:
        raise NotFound("Document not found")
    storage_key = document.get("storageKey")
    if not storage_key:
        raise NotFound("Stored document file not found")
    data = await files.read_bytes(storage_key)
    return {
        "fileName": document.get("fileName") or "document.pdf",
        "contentType": "application/pdf",
        "data": base64.b64encode(data).decode("ascii"),
    }


async def _enqueue_document_job(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    document_id: str,
    job_type: str,
    function: str,
    user_id: str | None = None,
) -> JobRefOut:
    existing = await runs_repo.find_active_document_job(
        db, workspace_id, document_id, job_type
    )
    if existing:
        return JobRefOut(jobId=str(existing["_id"]), status=existing["status"])
    job = await jobs.enqueue(
        db,
        workspace_id=workspace_id,
        job_type=job_type,
        function=function,
        payload={"documentId": document_id},
        document_id=document_id,
    )
    if user_id:
        await audit.log_event(
            db,
            workspace_id=workspace_id,
            user_id=user_id,
            action=f"document.{job_type}_queued",
            entity="document",
            entity_id=document_id,
            details={"jobId": str(job["_id"])},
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
        user_id=str(user["_id"]),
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
        user_id=str(user["_id"]),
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
        user_id=str(user["_id"]),
        job_type="index",
        function="index_document_task",
    )
