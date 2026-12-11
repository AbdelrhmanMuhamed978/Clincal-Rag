"""ARQ job functions. Every job loads its persisted payload from MongoDB."""
from __future__ import annotations

from typing import Any

from app.core.logging import get_logger
from app.core.telemetry import setup_telemetry
from app.db.indexes import ensure_regular_indexes
from app.db.migrations import ensure_schema
from app.db.mongo import close_client, get_db, wait_for_mongo
from app.repositories import runs as runs_repo
from app.services import analysis, documents, retention
from app.services.inference import get_inference_service

log = get_logger(__name__)


async def _load_job(ctx: dict[str, Any], job_id: str) -> dict[str, Any] | None:
    return await ctx["db"].jobs.find_one({"_id": job_id})


async def _mark_running(ctx: dict[str, Any], job_id: str) -> None:
    await runs_repo.update_job(
        ctx["db"], job_id, {"status": "running", "progress": 1, "error": None}
    )


async def _progress(ctx: dict[str, Any], job_id: str, progress: int, message: str) -> None:
    await runs_repo.update_job(
        ctx["db"],
        job_id,
        {"status": "running", "progress": progress, "message": message},
    )


async def _mark_done(
    ctx: dict[str, Any], job_id: str, result: dict[str, Any] | None = None
) -> None:
    await runs_repo.update_job(
        ctx["db"],
        job_id,
        {"status": "done", "progress": 100, "result": result or {}},
    )


async def _mark_failed(ctx: dict[str, Any], job_id: str, error: str) -> None:
    await runs_repo.update_job(
        ctx["db"], job_id, {"status": "failed", "error": error}
    )


async def parse_document_task(ctx: dict[str, Any], job_id: str) -> None:
    job = await _load_job(ctx, job_id)
    if not job:
        return
    await _mark_running(ctx, job_id)
    document_id = job["payload"]["documentId"]
    try:
        result = await documents.parse_document(
            ctx["db"],
            document_id=document_id,
            inference=ctx["inference"],
            progress=lambda p, m: _progress(ctx, job_id, p, m),
        )
        await _mark_done(ctx, job_id, result)
    except Exception as exc:
        await _mark_failed(ctx, job_id, str(exc))
        raise


async def chunk_document_task(ctx: dict[str, Any], job_id: str) -> None:
    job = await _load_job(ctx, job_id)
    if not job:
        return
    await _mark_running(ctx, job_id)
    document_id = job["payload"]["documentId"]
    try:
        count = await documents.chunk_only(
            ctx["db"],
            document_id=document_id,
            inference=ctx["inference"],
            progress=lambda p, m: _progress(ctx, job_id, p, m),
        )
        await _mark_done(ctx, job_id, {"chunks": count})
    except Exception as exc:
        await _mark_failed(ctx, job_id, str(exc))
        raise


async def profile_document_task(ctx: dict[str, Any], job_id: str) -> None:
    job = await _load_job(ctx, job_id)
    if not job:
        return
    await _mark_running(ctx, job_id)
    document_id = job["payload"]["documentId"]
    try:
        result = await documents.profile_only(
            ctx["db"],
            document_id=document_id,
            inference=ctx["inference"],
            progress=lambda p, m: _progress(ctx, job_id, p, m),
        )
        await _mark_done(
            ctx,
            job_id,
            {
                "planSource": result.get("planSource"),
                "samplePages": result.get("samplePages", []),
            },
        )
    except Exception as exc:
        await _mark_failed(ctx, job_id, str(exc))
        raise


async def chunk_qa_task(ctx: dict[str, Any], job_id: str) -> None:
    job = await _load_job(ctx, job_id)
    if not job:
        return
    await _mark_running(ctx, job_id)
    document_id = job["payload"]["documentId"]
    try:
        result = await documents.chunk_qa_only(
            ctx["db"],
            document_id=document_id,
            inference=ctx["inference"],
            progress=lambda p, m: _progress(ctx, job_id, p, m),
        )
        await _mark_done(
            ctx,
            job_id,
            {
                "issues": len(result.get("issues", [])),
                "source": result.get("source"),
            },
        )
    except Exception as exc:
        await _mark_failed(ctx, job_id, str(exc))
        raise


async def index_document_task(ctx: dict[str, Any], job_id: str) -> None:
    job = await _load_job(ctx, job_id)
    if not job:
        return
    await _mark_running(ctx, job_id)
    document_id = job["payload"]["documentId"]
    try:
        count = await documents.index_only(
            ctx["db"],
            document_id=document_id,
            inference=ctx["inference"],
            progress=lambda p, m: _progress(ctx, job_id, p, m),
        )
        await _mark_done(ctx, job_id, {"indexedChunks": count})
    except Exception as exc:
        await _mark_failed(ctx, job_id, str(exc))
        raise


async def analyze_run_task(ctx: dict[str, Any], job_id: str) -> None:
    job = await _load_job(ctx, job_id)
    if not job:
        return
    await _mark_running(ctx, job_id)
    run_id = job["payload"]["runId"]
    try:
        result = await analysis.run_analysis(
            ctx["db"], run_id=run_id, inference=ctx["inference"]
        )
        await _mark_done(
            ctx,
            job_id,
            {
                "problems": len(result.get("problems", [])),
                "notCovered": len(result.get("not_covered", [])),
            },
        )
    except Exception as exc:
        await _mark_failed(ctx, job_id, str(exc))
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
