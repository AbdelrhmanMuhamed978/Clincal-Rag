"""Job status and cancellation endpoints used by frontend polling."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from pymongo.asynchronous.database import AsyncDatabase

from app.api.v1.serializers import job_out
from app.core.deps import ensure_verified, get_current_user, require_workspace_access
from app.core.errors import NotFound
from app.db.mongo import get_db
from app.models.schemas import JobOut
from app.repositories import runs as runs_repo
from app.services import audit
from app.services import jobs as jobs_service

router = APIRouter(prefix="/workspaces/{workspace_id}/jobs", tags=["jobs"])


@router.get("/{job_id}", response_model=JobOut)
async def get_job(
    workspace_id: str,
    job_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> JobOut:
    await require_workspace_access(db, workspace_id, user)
    job = await runs_repo.get_job(db, workspace_id, job_id)
    if not job:
        raise NotFound("Job not found")
    return JobOut(**job_out(job))


@router.post("/{job_id}/cancel", response_model=JobOut)
async def cancel_job(
    workspace_id: str,
    job_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> JobOut:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    existing = await runs_repo.get_job(db, workspace_id, job_id)
    if not existing:
        raise NotFound("Job not found")
    if existing.get("status") not in {"queued", "running"}:
        return JobOut(**job_out(existing))

    updated = await jobs_service.cancel_job(
        db, workspace_id=workspace_id, job_id=job_id
    )
    job = updated or existing
    entity = "document" if job.get("documentId") else ("run" if job.get("runId") else "job")
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="job.canceled",
        entity=entity,
        entity_id=str(job.get("documentId") or job.get("runId") or job_id),
        details={"jobId": job_id, "jobType": str(job.get("type") or "")},
    )
    return JobOut(**job_out(job))
