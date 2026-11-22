"""Job status endpoint used by frontend polling."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from pymongo.asynchronous.database import AsyncDatabase

from app.api.v1.serializers import job_out
from app.core.deps import get_current_user, require_workspace_access
from app.core.errors import NotFound
from app.db.mongo import get_db
from app.models.schemas import JobOut
from app.repositories import runs as runs_repo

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
