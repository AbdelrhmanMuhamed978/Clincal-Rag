"""Analysis runs and background job persistence."""
from __future__ import annotations

from typing import Any

from pymongo.asynchronous.database import AsyncDatabase

from app.repositories.common import new_id, now


async def create_run(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    user_id: str,
    input_text: str,
    input_hash: str,
    provider: str,
    model: str | None,
    include_draft: bool,
    test_case_id: str | None = None,
    llm_text: str | None = None,
    phi_redactions: dict[str, int] | None = None,
    case_snapshot: dict[str, Any] | None = None,
    max_queries: int | None = None,
    approved_plan: list[dict[str, Any]] | None = None,
    reasoning_effort: str | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    run = {
        "_id": new_id(),
        "workspaceId": workspace_id,
        "userId": user_id,
        "inputText": input_text,
        "inputHash": input_hash,
        "llmText": llm_text if llm_text is not None else input_text,
        "phiRedactions": phi_redactions or {},
        "caseSnapshot": case_snapshot,
        "maxQueries": max_queries,
        "approvedPlan": approved_plan,
        "reasoningEffort": reasoning_effort,
        "configVersion": None,
        "provider": provider,
        "model": model,
        "status": "queued",
        "stage": "queued",
        "progress": 0,
        "result": None,
        "error": None,
        "timings": None,
        "includeDraft": include_draft,
        "testCaseId": test_case_id,
        "createdAt": now(),
        "updatedAt": now(),
    }
    if idempotency_key:
        run["idempotencyKey"] = idempotency_key
    await db.runs.insert_one(run)
    return run


async def find_run_by_idempotency(
    db: AsyncDatabase, workspace_id: str, idempotency_key: str
) -> dict[str, Any] | None:
    return await db.runs.find_one(
        {"workspaceId": workspace_id, "idempotencyKey": idempotency_key}
    )


async def get_run(
    db: AsyncDatabase, workspace_id: str, run_id: str
) -> dict[str, Any] | None:
    return await db.runs.find_one({"_id": run_id, "workspaceId": workspace_id})


async def list_runs(
    db: AsyncDatabase, workspace_id: str, *, limit: int = 25, offset: int = 0
) -> tuple[list[dict[str, Any]], int]:
    query = {"workspaceId": workspace_id}
    total = await db.runs.count_documents(query)
    items = (
        await db.runs.find(query)
        .sort("createdAt", -1)
        .skip(offset)
        .limit(limit)
        .to_list(length=limit)
    )
    return items, total


async def update_run(
    db: AsyncDatabase, *, workspace_id: str, run_id: str, fields: dict[str, Any]
) -> None:
    fields = {**fields, "updatedAt": now()}
    await db.runs.update_one(
        {"_id": run_id, "workspaceId": workspace_id}, {"$set": fields}
    )


async def create_job(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    job_type: str,
    payload: dict[str, Any],
    run_id: str | None = None,
    document_id: str | None = None,
) -> dict[str, Any]:
    job = {
        "_id": new_id(),
        "workspaceId": workspace_id,
        "type": job_type,
        "status": "queued",
        "progress": 0,
        "error": None,
        "payload": payload,
        "runId": run_id,
        "documentId": document_id,
        "createdAt": now(),
        "updatedAt": now(),
    }
    await db.jobs.insert_one(job)
    return job


async def get_job(
    db: AsyncDatabase, workspace_id: str, job_id: str
) -> dict[str, Any] | None:
    return await db.jobs.find_one({"_id": job_id, "workspaceId": workspace_id})


BLOCKING_DOCUMENT_JOB_TYPES = ("parse", "chunk", "profile", "index", "chunk_qa")


async def active_jobs_for_documents(
    db: AsyncDatabase,
    workspace_id: str,
    document_ids: list[str],
    *,
    job_type: str | None = None,
    include_semantic: bool = False,
) -> dict[str, dict[str, Any]]:
    """Return the newest queued/running job for each document.

    By default excludes optional non-blocking ``semantic`` jobs so an enrichment
    run never marks a document as busy. Pass ``job_type="semantic"`` to fetch the
    active semantic job separately for progress display.
    """
    if not document_ids:
        return {}
    query: dict[str, Any] = {
        "workspaceId": workspace_id,
        "documentId": {"$in": document_ids},
        "status": {"$in": ["queued", "running"]},
    }
    if job_type:
        query["type"] = job_type
    elif not include_semantic:
        query["type"] = {"$in": list(BLOCKING_DOCUMENT_JOB_TYPES)}
    jobs = (
        await db.jobs.find(query)
        .sort("createdAt", -1)
        .to_list(length=None)
    )
    result: dict[str, dict[str, Any]] = {}
    for job in jobs:
        document_id = job.get("documentId")
        if document_id and document_id not in result:
            result[document_id] = job
    return result


async def find_active_document_job(
    db: AsyncDatabase,
    workspace_id: str,
    document_id: str,
    job_type: str | None = None,
    *,
    include_semantic: bool = False,
) -> dict[str, Any] | None:
    query: dict[str, Any] = {
        "workspaceId": workspace_id,
        "documentId": document_id,
        "status": {"$in": ["queued", "running"]},
    }
    if job_type:
        query["type"] = job_type
    elif not include_semantic:
        query["type"] = {"$in": list(BLOCKING_DOCUMENT_JOB_TYPES)}
    return await db.jobs.find_one(query, sort=[("createdAt", -1)])


async def find_job_by_run(
    db: AsyncDatabase, *, workspace_id: str, run_id: str
) -> dict[str, Any] | None:
    return await db.jobs.find_one(
        {"runId": run_id, "workspaceId": workspace_id},
        sort=[("createdAt", -1)],
    )


async def list_jobs(
    db: AsyncDatabase, workspace_id: str, *, limit: int = 50
) -> list[dict[str, Any]]:
    return (
        await db.jobs.find({"workspaceId": workspace_id})
        .sort("createdAt", -1)
        .limit(limit)
        .to_list(length=limit)
    )


async def update_job(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    job_id: str,
    fields: dict[str, Any],
    only_if_active: bool = False,
) -> bool:
    """Update a job; returns True when a row matched.

    ``only_if_active=True`` guards terminal states (done/failed/canceled) so a
    late worker progress/completion write cannot overwrite a user cancellation.
    """
    values = {**fields, "updatedAt": now()}
    query: dict[str, Any] = {"_id": job_id, "workspaceId": workspace_id}
    if only_if_active:
        # Never overwrite terminal states (done/failed/canceled). ``None`` also
        # matches legacy documents missing the field (Mongo $in semantics).
        query["status"] = {"$in": ["queued", "running", None]}
    result = await db.jobs.update_one(query, {"$set": values})
    return bool(getattr(result, "matched_count", 1))
