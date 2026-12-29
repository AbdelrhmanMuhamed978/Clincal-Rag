"""Analyze endpoint, run retrieval and SSE progress."""

import asyncio
import json

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import DuplicateKeyError

from app.api.v1.serializers import run_out
from app.core.config import get_settings
from app.core.deps import ensure_verified, get_current_user, require_workspace_access
from app.core.errors import NotFound
from app.core.logging import get_logger
from app.core.rate_limit import limiter
from app.db.mongo import get_db
from app.models.schemas import (
    AnalyzeIn,
    AnalyzePlanIn,
    AnalyzeRetrieveIn,
    AnalyzeStartOut,
    CaseExtractIn,
    Page,
    RunOut,
)
from app.rag import phi
from app.rag.case_snapshot import CaseSnapshot, extract_case_snapshot
from app.repositories import runs as runs_repo
from app.services import analysis as analysis_service
from app.services import audit, jobs
from app.services.inference import get_inference_service

router = APIRouter(prefix="/workspaces/{workspace_id}", tags=["analyze"])
log = get_logger(__name__)


async def _attach_existing(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    run: dict,
) -> AnalyzeStartOut:
    """Return a usable reference for an existing run, recovering a lost job."""
    job = await runs_repo.find_job_by_run(
        db, workspace_id=workspace_id, run_id=run["_id"]
    )
    if job:
        return AnalyzeStartOut(runId=run["_id"], jobId=str(job["_id"]))
    if run.get("status") in {"queued", "running"}:
        job = await jobs.enqueue(
            db,
            workspace_id=workspace_id,
            job_type="analyze",
            function="analyze_run_task",
            payload={"runId": run["_id"]},
            run_id=run["_id"],
        )
        log.warning(
            "analyze_job_recovered",
            workspace_id=workspace_id,
            run_id=run["_id"],
            job_id=str(job["_id"]),
        )
        return AnalyzeStartOut(runId=run["_id"], jobId=str(job["_id"]))
    # Terminal run whose job record is gone: report its real state instead of
    # blocking every retry behind a 409.
    return AnalyzeStartOut(runId=run["_id"], jobId=None)


@router.post("/analyze", response_model=AnalyzeStartOut, status_code=202)
@limiter.limit("10/minute")
async def start_analysis(
    request: Request,
    workspace_id: str,
    body: AnalyzeIn,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> AnalyzeStartOut:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    idempotency_key = body.idempotencyKey
    if idempotency_key:
        existing = await runs_repo.find_run_by_idempotency(
            db, workspace_id, idempotency_key
        )
        if existing and existing.get("inputText") != body.message:
            # Clients that reuse one key for different questions must not have
            # their new submission silently answered with an old run.
            log.warning(
                "idempotency_key_reused_for_different_input",
                workspace_id=workspace_id,
                run_id=existing["_id"],
            )
            idempotency_key = None
        elif existing:
            return await _attach_existing(
                db, workspace_id=workspace_id, run=existing
            )
    try:
        run = await analysis_service.prepare_run(
            db,
            workspace_id=workspace_id,
            user_id=str(user["_id"]),
            message=body.message,
            provider=body.provider,
            model=body.model,
            include_draft=body.includeDraft,
            case_snapshot=body.caseSnapshot,
            max_queries=body.maxQueries,
            approved_plan=(
                [problem.model_dump() for problem in body.approvedPlan]
                if body.approvedPlan
                else None
            ),
            reasoning_effort=body.reasoningEffort,
            idempotency_key=idempotency_key,
        )
    except DuplicateKeyError:
        existing = (
            await runs_repo.find_run_by_idempotency(
                db, workspace_id, idempotency_key
            )
            if idempotency_key
            else None
        )
        if existing and existing.get("inputText") == body.message:
            return await _attach_existing(
                db, workspace_id=workspace_id, run=existing
            )
        # The key is held by a different or unreadable request: complete this
        # submission without deduplication rather than failing the user.
        run = await analysis_service.prepare_run(
            db,
            workspace_id=workspace_id,
            user_id=str(user["_id"]),
            message=body.message,
            provider=body.provider,
            model=body.model,
            include_draft=body.includeDraft,
            case_snapshot=body.caseSnapshot,
            max_queries=body.maxQueries,
            approved_plan=(
                [problem.model_dump() for problem in body.approvedPlan]
                if body.approvedPlan
                else None
            ),
            reasoning_effort=body.reasoningEffort,
            idempotency_key=None,
        )
    try:
        job = await jobs.enqueue(
            db,
            workspace_id=workspace_id,
            job_type="analyze",
            function="analyze_run_task",
            payload={"runId": run["_id"]},
            run_id=run["_id"],
        )
    except Exception as exc:
        await runs_repo.update_run(
            db,
            workspace_id=workspace_id,
            run_id=run["_id"],
            fields={"status": "failed", "stage": "failed", "error": str(exc)},
        )
        raise
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="analyze.started",
        entity="run",
        entity_id=run["_id"],
        details={"jobId": str(job["_id"])},
    )
    return AnalyzeStartOut(runId=run["_id"], jobId=str(job["_id"]))


@router.post("/analyze/extract", response_model=CaseSnapshot)
@limiter.limit("10/minute")
async def extract_case(
    request: Request,
    workspace_id: str,
    body: CaseExtractIn,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> CaseSnapshot:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    provider, model = await analysis_service.resolve_inference_choice(
        db, workspace_id=workspace_id, provider=body.provider, model=body.model
    )
    text = body.message
    if get_settings().phi_redaction_enabled:
        text, _ = phi.redact(text)
    inference = get_inference_service()
    backend = analysis_service.LlmOnlyBackend(inference, provider, model)
    return await extract_case_snapshot(text, backend)


@router.post("/analyze/plan")
@limiter.limit("20/minute")
async def analyze_plan_preview(
    request: Request,
    workspace_id: str,
    body: AnalyzePlanIn,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> dict:
    """Generate problems + sub-queries for doctor validation (no retrieval)."""
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    return await analysis_service.preview_plan(
        db,
        workspace_id=workspace_id,
        message=body.message,
        provider=body.provider,
        model=body.model,
        case_snapshot=body.caseSnapshot,
        max_queries=body.maxQueries,
        max_problems=body.maxProblems,
    )


@router.post("/analyze/retrieve")
@limiter.limit("30/minute")
async def analyze_retrieve_preview(
    request: Request,
    workspace_id: str,
    body: AnalyzeRetrieveIn,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> dict:
    """Retrieve chunks for each approved sub-query before the LLM step (no LLM)."""
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    return await analysis_service.preview_retrieval(
        db,
        workspace_id=workspace_id,
        problems=[problem.model_dump() for problem in body.problems],
        include_draft=body.includeDraft,
    )


@router.post("/analyze/{run_id}/cancel", response_model=RunOut)
async def cancel_analysis(
    workspace_id: str,
    run_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> RunOut:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    run = await runs_repo.get_run(db, workspace_id, run_id)
    if not run:
        raise NotFound("Analysis run not found")
    if run.get("status") not in {"queued", "running"}:
        return RunOut(**run_out(run))
    await runs_repo.update_run(
        db,
        workspace_id=workspace_id,
        run_id=run_id,
        fields={
            "status": "canceled",
            "stage": "canceled",
            "error": "Canceled by the user",
            "progress": int(run.get("progress") or 0),
        },
    )
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="analyze.canceled",
        entity="run",
        entity_id=run_id,
    )
    updated = await runs_repo.get_run(db, workspace_id, run_id)
    return RunOut(**run_out(updated or run))


@router.get("/analyze/{run_id}", response_model=RunOut)
async def get_run(
    workspace_id: str,
    run_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> RunOut:
    await require_workspace_access(db, workspace_id, user)
    run = await runs_repo.get_run(db, workspace_id, run_id)
    if not run:
        raise NotFound("Analysis run not found")
    return RunOut(**run_out(run))


@router.get("/analyze/{run_id}/events")
async def stream_run(
    workspace_id: str,
    run_id: str,
    request: Request,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> StreamingResponse:
    await require_workspace_access(db, workspace_id, user)
    run = await runs_repo.get_run(db, workspace_id, run_id)
    if not run:
        raise NotFound("Analysis run not found")

    async def event_stream():
        last_payload = None
        for _ in range(900):
            if await request.is_disconnected():
                break
            current = await runs_repo.get_run(db, workspace_id, run_id)
            if not current:
                yield "event: error\ndata: {\"detail\":\"run disappeared\"}\n\n"
                break
            payload = json.dumps(run_out(current), default=str)
            if payload != last_payload:
                yield f"event: update\ndata: {payload}\n\n"
                last_payload = payload
            if current.get("status") in {"done", "failed", "canceled"}:
                break
            await asyncio.sleep(1)
        yield "event: end\ndata: {}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/runs", response_model=Page[RunOut])
async def list_runs(
    workspace_id: str,
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> Page[RunOut]:
    await require_workspace_access(db, workspace_id, user)
    runs, total = await runs_repo.list_runs(
        db, workspace_id, limit=limit, offset=offset
    )
    return Page[RunOut](
        items=[RunOut(**run_out(run)) for run in runs],
        total=total,
        limit=limit,
        offset=offset,
    )
