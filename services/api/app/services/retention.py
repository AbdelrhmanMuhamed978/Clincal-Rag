"""Retention enforcement for PHI-bearing records.

Runs from the ARQ cron `retention_task` (daily, 03:15 UTC). Only terminal
runs/jobs are deleted so work that is still queued or executing is never
removed, no matter how long it has been waiting.
"""
from __future__ import annotations

from datetime import timedelta
from typing import Any

from app.core.config import get_settings
from app.core.logging import get_logger
from app.repositories.common import now

log = get_logger(__name__)

TERMINAL_RUN_STATUSES = ["done", "failed", "canceled"]
TERMINAL_JOB_STATUSES = ["done", "failed"]


async def run_retention(db: Any) -> dict[str, int]:
    settings = get_settings()
    current = now()

    runs_cutoff = current - timedelta(days=settings.retention_runs_days)
    runs = await db.runs.delete_many(
        {"status": {"$in": TERMINAL_RUN_STATUSES}, "createdAt": {"$lt": runs_cutoff}}
    )

    jobs_cutoff = current - timedelta(days=settings.retention_jobs_days)
    jobs = await db.jobs.delete_many(
        {"status": {"$in": TERMINAL_JOB_STATUSES}, "createdAt": {"$lt": jobs_cutoff}}
    )

    conversations_cutoff = current - timedelta(
        days=settings.retention_conversations_days
    )
    stale = (
        await db.conversations.find(
            {"updatedAt": {"$lt": conversations_cutoff}}, {"_id": 1}
        ).to_list(length=None)
    )
    conversation_ids = [doc["_id"] for doc in stale]
    messages = 0
    memory = 0
    conversations = 0
    if conversation_ids:
        messages = (
            await db.messages.delete_many(
                {"conversationId": {"$in": conversation_ids}}
            )
        ).deleted_count
        memory = (
            await db.conversation_memory.delete_many(
                {"conversationId": {"$in": conversation_ids}}
            )
        ).deleted_count
        conversations = (
            await db.conversations.delete_many({"_id": {"$in": conversation_ids}})
        ).deleted_count

    audit_cutoff = current - timedelta(days=settings.retention_audit_days)
    audits = await db.audit_events.delete_many(
        {"createdAt": {"$lt": audit_cutoff}}
    )

    summary = {
        "runs": runs.deleted_count,
        "jobs": jobs.deleted_count,
        "conversations": conversations,
        "messages": messages,
        "conversation_memory": memory,
        "audit_events": audits.deleted_count,
    }
    log.info("retention_cycle", **summary)
    return summary
