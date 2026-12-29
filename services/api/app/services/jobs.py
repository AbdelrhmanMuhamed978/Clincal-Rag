"""ARQ enqueue helpers; jobs are persisted in Mongo before dispatch."""
from __future__ import annotations

import asyncio
from typing import Any

from arq import create_pool
from arq.connections import ArqRedis, RedisSettings
from arq.constants import abort_jobs_ss, default_queue_name
from arq.utils import timestamp_ms
from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import get_settings
from app.core.errors import ServiceUnavailable
from app.core.logging import get_logger
from app.repositories import content
from app.repositories import runs as runs_repo

log = get_logger(__name__)
_pool: ArqRedis | None = None


async def init_pool() -> ArqRedis | None:
    global _pool
    if _pool is not None:
        return _pool
    settings = get_settings()
    try:
        pool = await create_pool(RedisSettings.from_dsn(settings.redis_url))
        await pool.ping()
        _pool = pool
        log.info("redis_connected")
        return _pool
    except Exception as exc:
        log.warning("redis_not_ready", error=str(exc))
        return None


async def close_pool() -> None:
    global _pool
    if _pool is not None:
        await _pool.aclose()
        _pool = None


async def enqueue(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    job_type: str,
    function: str,
    payload: dict[str, Any],
    run_id: str | None = None,
    document_id: str | None = None,
) -> dict[str, Any]:
    job = await runs_repo.create_job(
        db,
        workspace_id=workspace_id,
        job_type=job_type,
        payload={**payload, "workspaceId": workspace_id},
        run_id=run_id,
        document_id=document_id,
    )
    pool = _pool or await init_pool()
    if pool is None:
        await runs_repo.update_job(
            db,
            workspace_id=workspace_id,
            job_id=job["_id"],
            fields={"status": "failed", "error": "Redis/ARQ is unavailable"},
        )
        raise ServiceUnavailable(
            "Background worker is unavailable. Start Redis and the ARQ worker."
        )
    try:
        await pool.enqueue_job(function, job["_id"], _job_id=job["_id"])
    except Exception as exc:
        await runs_repo.update_job(
            db,
            workspace_id=workspace_id,
            job_id=job["_id"],
            fields={"status": "failed", "error": str(exc)},
        )
        raise ServiceUnavailable("Could not enqueue the background job") from exc
    return job


async def _signal_arq_abort(job_id: str) -> None:
    """Best-effort Redis abort: drop queued entry and signal running worker."""
    try:
        pool = _pool or await asyncio.wait_for(init_pool(), timeout=3.0)
        if pool is None:
            return
        await asyncio.wait_for(
            pool.zrem(default_queue_name, job_id), timeout=3.0
        )
        await asyncio.wait_for(
            pool.zadd(abort_jobs_ss, {job_id: timestamp_ms()}), timeout=3.0
        )
    except Exception as exc:  # noqa: BLE001 - DB status is already canceled
        log.warning("job_abort_signal_failed", job_id=job_id, error=str(exc))


async def restore_document_after_cancel(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    document_id: str,
    job_type: str,
) -> None:
    """Leave the document in a usable state if a busy-stage job is canceled."""
    if job_type not in {"parse", "chunk", "index"}:
        return
    document = await content.get_document(db, workspace_id, document_id)
    if not document or document.get("status") not in {"parsing", "chunking", "indexing"}:
        return
    stats = (await content.chunk_stats(db, workspace_id, [document_id])).get(document_id) or {}
    indexed = int(stats.get("acceptedIndexed") or 0)
    total = int(stats.get("total") or 0)
    status = "indexed" if indexed > 0 else ("review" if total > 0 else "uploaded")
    await content.set_document_status(
        db,
        workspace_id=workspace_id,
        document_id=document_id,
        status=status,
    )


async def cancel_job(
    db: AsyncDatabase, *, workspace_id: str, job_id: str
) -> dict[str, Any] | None:
    """Cancel a queued/running job idempotently.

    Mongo status is set to ``canceled`` first so the API reflects it immediately
    and worker ``only_if_active`` writes cannot resurrect it. Redis abort +
    cooperative ``is_canceled`` checks stop the worker task shortly after.
    """
    job = await runs_repo.get_job(db, workspace_id, job_id)
    if not job:
        return None
    if job.get("status") not in {"queued", "running"}:
        return job

    await runs_repo.update_job(
        db,
        workspace_id=workspace_id,
        job_id=job_id,
        fields={"status": "canceled", "error": None},
        only_if_active=True,
    )
    await _signal_arq_abort(job_id)

    document_id = job.get("documentId") or (job.get("payload") or {}).get("documentId")
    job_type = str(job.get("type") or "")
    try:
        if job_type == "semantic" and document_id:
            await content.clear_pending_semantics(
                db, workspace_id=workspace_id, document_id=str(document_id)
            )
        elif document_id:
            await restore_document_after_cancel(
                db,
                workspace_id=workspace_id,
                document_id=str(document_id),
                job_type=job_type,
            )
        if job_type == "analyze" and job.get("runId"):
            await runs_repo.update_run(
                db,
                workspace_id=workspace_id,
                run_id=str(job["runId"]),
                fields={
                    "status": "canceled",
                    "stage": "canceled",
                    "error": "Canceled by the user",
                },
            )
    except Exception as exc:  # noqa: BLE001 - never block cancel on cleanup
        log.warning("job_cancel_cleanup_failed", job_id=job_id, error=str(exc))

    log.info("job_canceled", job_id=job_id, job_type=job_type)
    return await runs_repo.get_job(db, workspace_id, job_id)
