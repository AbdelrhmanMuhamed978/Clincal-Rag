"""ARQ worker configuration: `arq app.workers.settings.WorkerSettings`."""
from __future__ import annotations

from arq import cron
from arq.connections import RedisSettings

from app.core.config import get_settings
from app.workers.tasks import (
    analyze_run_task,
    chunk_document_task,
    chunk_qa_task,
    index_document_task,
    parse_document_task,
    profile_document_task,
    retention_task,
    semantic_chunk_task,
    shutdown,
    startup,
)

_settings = get_settings()


class WorkerSettings:
    functions = [
        parse_document_task,
        profile_document_task,
        chunk_document_task,
        chunk_qa_task,
        semantic_chunk_task,
        index_document_task,
        analyze_run_task,
    ]
    on_startup = startup
    on_shutdown = shutdown
    cron_jobs = [cron(retention_task, hour=3, minute=15)]
    redis_settings = RedisSettings.from_dsn(_settings.redis_url)
    max_jobs = 2
    job_timeout = 900
    keep_result = 3600
    health_check_interval = 30
    max_tries = 2
    allow_abort_jobs = True
