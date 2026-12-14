"""ARQ enqueue helpers; jobs are persisted in Mongo before dispatch."""
from __future__ import annotations

from typing import Any

from arq import create_pool
from arq.connections import ArqRedis, RedisSettings
from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import get_settings
from app.core.errors import ServiceUnavailable
from app.core.logging import get_logger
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
