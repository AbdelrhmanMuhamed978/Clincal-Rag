"""ARQ job functions. Every job loads its persisted payload from MongoDB."""
from __future__ import annotations

from typing import Any

from app.core.logging import get_logger
from app.core.telemetry import setup_telemetry
from app.db.indexes import ensure_regular_indexes
from app.db.migrations import ensure_schema
from app.db.mongo import close_client, get_db, wait_for_mongo
from app.repositories import runs as runs_repo
from app.services import analysis, audit, documents, retention
from app.services.inference import get_inference_service

log = get_logger(__name__)

# job type -> (success action, failure action, audit entity)
_JOB_AUDIT_ACTIONS: dict[str, tuple[str, str, str]] = {
    "parse": ("document.parsed", "document.parse_failed", "document"),
    "chunk": ("document.chunked", "document.chunk_failed", "document"),
    "profile": ("document.profiled", "document.profile_failed", "document"),
    "chunk_qa": (
        "document.chunk_qa_completed",
        "document.chunk_qa_failed",
        "document",
    ),
    "index": ("document.indexed", "document.index_failed", "document"),
    "analyze": ("analyze.completed", "analyze.failed", "run"),
}


async def _load_job(ctx: dict[str, Any], job_id: str) -> dict[str, Any] | None:
    job = await ctx["db"].jobs.find_one({"_id": job_id})
    if not job:
        return None
    job_workspace = str(job.get("workspaceId") or "")
    payload_workspace = str((job.get("payload") or {}).get("workspaceId") or "")
    if not job_workspace or payload_workspace != job_workspace:
        log.error(
            "job_workspace_mismatch",
            job_id=job_id,
            job_workspace=job_workspace,
            payload_workspace=payload_workspace,
        )
        raise RuntimeError(
            "Job payload workspace does not match the persisted job workspace"
        )
    return job


async def _mark_running(
    ctx: dict[str, Any], workspace_id: str, job_id: str
) -> None:
    await runs_repo.update_job(
        ctx["db"],
        workspace_id=workspace_id,
        job_id=job_id,
        fields={"status": "running", "progress": 1, "error": None},
    )


async def _progress(
    ctx: dict[str, Any],
    workspace_id: str,
    job_id: str,
    progress: int,
    message: str,
) -> None:
    await runs_repo.update_job(
        ctx["db"],
        workspace_id=workspace_id,
        job_id=job_id,
        fields={"status": "running", "progress": progress, "message": message},
    )


async def _mark_done(
    ctx: dict[str, Any],
    workspace_id: str,
    job_id: str,
    result: dict[str, Any] | None = None,
) -> None:
    await runs_repo.update_job(
        ctx["db"],
        workspace_id=workspace_id,
        job_id=job_id,
        fields={"status": "done", "progress": 100, "result": result or {}},
    )


async def _mark_failed(
    ctx: dict[str, Any], workspace_id: str, job_id: str, error: str
) -> None:
    await runs_repo.update_job(
        ctx["db"],
        workspace_id=workspace_id,
        job_id=job_id,
        fields={"status": "failed", "error": error},
    )


async def _audit_job(
    ctx: dict[str, Any],
    job: dict[str, Any],
    *,
    action: str,
    details: dict[str, Any] | None = None,
    error: BaseException | None = None,
) -> None:
    """Record a worker outcome without copying document or run content."""
    job_type = str(job.get("type") or "")
    entity = "run" if job_type == "analyze" else "document"
    entity_id = job.get("runId") if entity == "run" else job.get("documentId")
    event_details: dict[str, Any] = {"jobId": str(job["_id"])}
    if details:
        event_details.update(details)
    if error is not None:
        # Exception text may quote patient or guideline content; the type is
        # enough to investigate without duplicating PHI into the audit log.
        event_details["errorType"] = type(error).__name__
    await audit.log_event(
        ctx["db"],
        workspace_id=str(job["workspaceId"]),
        user_id=None,
        action=action,
        entity=entity,
        entity_id=str(entity_id) if entity_id else None,
        details=event_details,
    )


async def parse_document_task(ctx: dict[str, Any], job_id: str) -> None:
    job = await _load_job(ctx, job_id)
    if not job:
        return
    workspace_id = job["workspaceId"]
    await _mark_running(ctx, workspace_id, job_id)
    document_id = job["payload"]["documentId"]
    try:
        result = await documents.parse_document(
            ctx["db"],
            workspace_id=workspace_id,
            document_id=document_id,
            inference=ctx["inference"],
            progress=lambda p, m: _progress(ctx, workspace_id, job_id, p, m),
        )
        await _mark_done(ctx, workspace_id, job_id, result)
        await _audit_job(
            ctx,
            job,
            action=_JOB_AUDIT_ACTIONS["parse"][0],
            details={
                "pageCount": int(result.get("pageCount") or 0),
            },
        )
    except Exception as exc:
        await _mark_failed(ctx, workspace_id, job_id, str(exc))
        await _audit_job(
            ctx, job, action=_JOB_AUDIT_ACTIONS["parse"][1], error=exc
        )
        raise


async def chunk_document_task(ctx: dict[str, Any], job_id: str) -> None:
    job = await _load_job(ctx, job_id)
    if not job:
        return
    workspace_id = job["workspaceId"]
    await _mark_running(ctx, workspace_id, job_id)
    document_id = job["payload"]["documentId"]
    try:
        count = await documents.chunk_only(
            ctx["db"],
            workspace_id=workspace_id,
            document_id=document_id,
            inference=ctx["inference"],
            progress=lambda p, m: _progress(ctx, workspace_id, job_id, p, m),
        )
        await _mark_done(ctx, workspace_id, job_id, {"chunks": count})
        await _audit_job(
            ctx,
            job,
            action=_JOB_AUDIT_ACTIONS["chunk"][0],
            details={"chunks": count},
        )
    except Exception as exc:
        await _mark_failed(ctx, workspace_id, job_id, str(exc))
        await _audit_job(
            ctx, job, action=_JOB_AUDIT_ACTIONS["chunk"][1], error=exc
        )
        raise


async def profile_document_task(ctx: dict[str, Any], job_id: str) -> None:
    job = await _load_job(ctx, job_id)
    if not job:
        return
    workspace_id = job["workspaceId"]
    await _mark_running(ctx, workspace_id, job_id)
    document_id = job["payload"]["documentId"]
    try:
        result = await documents.profile_only(
            ctx["db"],
            workspace_id=workspace_id,
            document_id=document_id,
            inference=ctx["inference"],
            progress=lambda p, m: _progress(ctx, workspace_id, job_id, p, m),
        )
        await _mark_done(
            ctx,
            workspace_id,
            job_id,
            {
                "planSource": result.get("planSource"),
                "samplePages": result.get("samplePages", []),
            },
        )
        await _audit_job(
            ctx,
            job,
            action=_JOB_AUDIT_ACTIONS["profile"][0],
            details={"planSource": result.get("planSource")},
        )
    except Exception as exc:
        await _mark_failed(ctx, workspace_id, job_id, str(exc))
        await _audit_job(
            ctx, job, action=_JOB_AUDIT_ACTIONS["profile"][1], error=exc
        )
        raise


async def chunk_qa_task(ctx: dict[str, Any], job_id: str) -> None:
    job = await _load_job(ctx, job_id)
    if not job:
        return
    workspace_id = job["workspaceId"]
    await _mark_running(ctx, workspace_id, job_id)
    document_id = job["payload"]["documentId"]
    try:
        result = await documents.chunk_qa_only(
            ctx["db"],
            workspace_id=workspace_id,
            document_id=document_id,
            inference=ctx["inference"],
            progress=lambda p, m: _progress(ctx, workspace_id, job_id, p, m),
        )
        await _mark_done(
            ctx,
            workspace_id,
            job_id,
            {
                "issues": len(result.get("issues", [])),
                "source": result.get("source"),
            },
        )
        await _audit_job(
            ctx,
            job,
            action=_JOB_AUDIT_ACTIONS["chunk_qa"][0],
            details={"issues": len(result.get("issues", []))},
        )
    except Exception as exc:
        await _mark_failed(ctx, workspace_id, job_id, str(exc))
        await _audit_job(
            ctx, job, action=_JOB_AUDIT_ACTIONS["chunk_qa"][1], error=exc
        )
        raise


async def index_document_task(ctx: dict[str, Any], job_id: str) -> None:
    job = await _load_job(ctx, job_id)
    if not job:
        return
    workspace_id = job["workspaceId"]
    await _mark_running(ctx, workspace_id, job_id)
    document_id = job["payload"]["documentId"]
    try:
        count = await documents.index_only(
            ctx["db"],
            workspace_id=workspace_id,
            document_id=document_id,
            inference=ctx["inference"],
            progress=lambda p, m: _progress(ctx, workspace_id, job_id, p, m),
        )
        await _mark_done(ctx, workspace_id, job_id, {"indexedChunks": count})
        await _audit_job(
            ctx,
            job,
            action=_JOB_AUDIT_ACTIONS["index"][0],
            details={"indexedChunks": count},
        )
    except Exception as exc:
        await _mark_failed(ctx, workspace_id, job_id, str(exc))
        await _audit_job(
            ctx, job, action=_JOB_AUDIT_ACTIONS["index"][1], error=exc
        )
        raise


async def analyze_run_task(ctx: dict[str, Any], job_id: str) -> None:
    job = await _load_job(ctx, job_id)
    if not job:
        return
    workspace_id = job["workspaceId"]
    await _mark_running(ctx, workspace_id, job_id)
    run_id = job["payload"]["runId"]
    try:
        result = await analysis.run_analysis(
            ctx["db"],
            workspace_id=workspace_id,
            run_id=run_id,
            inference=ctx["inference"],
        )
        await _mark_done(
            ctx,
            workspace_id,
            job_id,
            {
                "problems": len(result.get("problems", [])),
                "notCovered": len(result.get("not_covered", [])),
            },
        )
        await _audit_job(
            ctx,
            job,
            action=_JOB_AUDIT_ACTIONS["analyze"][0],
            details={
                "problems": len(result.get("problems", [])),
                "notCovered": len(result.get("not_covered", [])),
            },
        )
    except Exception as exc:
        await _mark_failed(ctx, workspace_id, job_id, str(exc))
        await _audit_job(
            ctx, job, action=_JOB_AUDIT_ACTIONS["analyze"][1], error=exc
        )
        raise


async def retention_task(ctx: dict[str, Any]) -> None:
    summary = await retention.run_retention(ctx["db"])
    log.info("retention_task_done", **summary)


async def startup(ctx: dict[str, Any]) -> None:
    setup_telemetry()
    await wait_for_mongo()
    db = get_db()
    await ensure_regular_indexes(db)
    await ensure_schema(db)
    ctx["db"] = db
    ctx["inference"] = get_inference_service()
    log.info("worker_started")


async def shutdown(ctx: dict[str, Any]) -> None:
    await close_client()
    log.info("worker_stopped")
