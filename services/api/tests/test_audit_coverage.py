"""Audit-event coverage and retention purge accounting (finding P1-3 / I12).

The inventory test is a ratchet: adding a mutating route or worker stage means
adding its audit action here and in the code. The retention test pins the
content-free purge summary and the rule that the summary itself survives.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from app.services import retention
from tests.test_tenant_scoping import _FakeDB

APP_DIR = Path(__file__).resolve().parents[1] / "app"

# (relative file, function) -> exact action emitted by audit.log_event.
AUDITED_MUTATIONS: dict[tuple[str, str], str] = {
    ("app/api/v1/documents.py", "upload_document"): "document.uploaded",
    ("app/api/v1/documents.py", "update_document"): "document.updated",
    ("app/api/v1/documents.py", "delete_document"): "document.deleted",
    ("app/api/v1/documents.py", "update_chunking_plan"): "document.plan_updated",
    ("app/api/v1/documents.py", "update_document_profile"): "document.profile_updated",
    ("app/api/v1/documents.py", "fix_chunk_qa_issue"): "chunk_qa.fix_applied",
    ("app/api/v1/chunks.py", "review_chunk"): "chunk.updated",
    ("app/api/v1/chunks.py", "delete_chunk"): "chunk.archived",
    ("app/api/v1/chunks.py", "bulk_accept"): "chunk.bulk_accepted",
    ("app/api/v1/chunks.py", "merge_chunks"): "chunk.merged",
    ("app/api/v1/config.py", "create_draft"): "config.drafted",
    ("app/api/v1/config.py", "publish_config"): "config.published",
    ("app/api/v1/rules.py", "create_rule"): "rule.created",
    ("app/api/v1/rules.py", "update_rule"): "rule.updated",
    ("app/api/v1/rules.py", "delete_rule"): "rule.deleted",
    ("app/api/v1/tests.py", "create_test"): "test_case.created",
    ("app/api/v1/tests.py", "update_test"): "test_case.updated",
    ("app/api/v1/tests.py", "delete_test"): "test_case.deleted",
    ("app/api/v1/tests.py", "run_tests"): "test_case.runs_started",
    ("app/api/v1/guidelines.py", "rebuild_abbreviations"): "abbreviations.rebuilt",
    ("app/api/v1/analyze.py", "start_analysis"): "analyze.started",
    ("app/api/v1/analyze.py", "cancel_analysis"): "analyze.canceled",
    ("app/api/v1/jobs.py", "cancel_job"): "job.canceled",
    ("app/api/v1/treatment_plans.py", "create_treatment_plan"): "treatment_plan.created",
    ("app/api/v1/treatment_plans.py", "review_dose_rule"): "drug_dose_rule.reviewed",
    ("app/api/v1/assistant.py", "create_conversation"): "conversation.created",
    ("app/api/v1/assistant.py", "delete_conversation"): "conversation.deleted",
    (
        "app/api/v1/assistant.py",
        "put_conversation_memory_fact",
    ): "conversation.memory_fact_added",
    (
        "app/api/v1/assistant.py",
        "delete_conversation_memory_fact",
    ): "conversation.memory_fact_deleted",
    ("app/api/v1/assistant.py", "clear_conversation_memory"): "conversation.memory_cleared",
    ("app/api/v1/workspaces.py", "create_workspace"): "workspace.created",
    ("app/api/v1/workspaces.py", "update_workspace"): "workspace.updated",
    ("app/api/v1/workspaces.py", "delete_workspace"): "workspace.deleted",
    ("app/api/v1/workspaces.py", "add_member"): "workspace.member_added",
    ("app/api/v1/workspaces.py", "update_member"): "workspace.member_updated",
    ("app/api/v1/workspaces.py", "remove_member"): "workspace.member_removed",
    (
        "app/api/v1/inference.py",
        "update_settings_route",
    ): "inference.settings_updated",
}

WORKER_TASKS = {
    "parse_document_task",
    "chunk_document_task",
    "profile_document_task",
    "chunk_qa_task",
    "semantic_chunk_task",
    "index_document_task",
    "analyze_run_task",
}


def _function(tree: ast.AST, name: str) -> ast.FunctionDef | ast.AsyncFunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"Function {name} not found")


def _is_audit_log(call: ast.Call) -> bool:
    func = call.func
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "log_event"
        and isinstance(func.value, ast.Name)
        and func.value.id == "audit"
    )


def _keyword(call: ast.Call, name: str) -> ast.AST | None:
    for keyword in call.keywords:
        if keyword.arg == name:
            return keyword.value
    return None


def _audit_actions(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    actions: list[str] = []
    for node in ast.walk(function):
        if isinstance(node, ast.Call) and _is_audit_log(node):
            action = _keyword(node, "action")
            if isinstance(action, ast.Constant) and isinstance(action.value, str):
                actions.append(action.value)
    return actions


def _audit_event_calls() -> list[tuple[str, str, int]]:
    calls: list[tuple[str, str, int]] = []
    for path in sorted(APP_DIR.rglob("*.py")):
        relative = path.relative_to(APP_DIR.parent).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not isinstance(func, ast.Attribute):
                continue
            collection = func.value
            if (
                isinstance(collection, ast.Attribute)
                and collection.attr == "audit_events"
            ):
                calls.append((relative, func.attr, node.lineno))
    return calls


def test_every_inventoried_mutation_emits_its_audit_action():
    missing: list[str] = []
    for (relative, function_name), expected in AUDITED_MUTATIONS.items():
        path = APP_DIR.parent / relative
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        actions = _audit_actions(_function(tree, function_name))
        if expected not in actions:
            missing.append(
                f"{relative}:{function_name} must emit {expected!r}; found {actions}"
            )
    assert not missing, "\n".join(missing)


def test_enqueue_document_job_audits_with_the_job_type():
    path = APP_DIR / "api/v1/documents.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    function = _function(tree, "_enqueue_document_job")
    rendered = [
        ast.unparse(node)
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and _is_audit_log(node)
    ]
    assert rendered, "_enqueue_document_job must audit each queued corpus job"
    assert any("document.{job_type}_queued" in source for source in rendered), rendered


def test_every_worker_task_routes_through_the_job_audit_helper():
    path = APP_DIR / "workers/tasks.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    rendered = {}
    for name in WORKER_TASKS:
        rendered[name] = ast.unparse(_function(tree, name))
    missing = [name for name, source in rendered.items() if "_audit_job(" not in source]
    assert not missing, f"Worker tasks without _audit_job: {missing}"

    from app.workers import tasks

    assert set(tasks._JOB_AUDIT_ACTIONS) == {
        "parse",
        "chunk",
        "index",
        "profile",
        "chunk_qa",
        "semantic",
        "analyze",
    }
    for success, failure, entity in tasks._JOB_AUDIT_ACTIONS.values():
        assert success and failure and entity in {"document", "run"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("task_name", "service_attr", "job_type", "fake_result", "action"),
    [
        ("parse_document_task", "parse_document", "parse", {"pages": 2, "pageCount": 2}, "document.parsed"),
        ("chunk_document_task", "chunk_only", "chunk", 3, "document.chunked"),
        (
            "profile_document_task",
            "profile_only",
            "profile",
            {"planSource": "llm", "samplePages": [1]},
            "document.profiled",
        ),
        (
            "chunk_qa_task",
            "chunk_qa_only",
            "chunk_qa",
            {"issues": [], "source": "llm"},
            "document.chunk_qa_completed",
        ),
        (
            "semantic_chunk_task",
            "semantic_only",
            "semantic",
            {"total": 2, "done": 2, "failed": 0, "batches": 1, "skipped": 0},
            "document.semantic_enriched",
        ),
        ("index_document_task", "index_only", "index", 4, "document.indexed"),
        (
            "analyze_run_task",
            "run_analysis",
            "analyze",
            {"problems": [], "not_covered": []},
            "analyze.completed",
        ),
    ],
)
async def test_worker_success_emits_an_audit_event(
    monkeypatch, task_name, service_attr, job_type, fake_result, action
):
    from app.workers import tasks

    job = {
        "_id": "job-a",
        "workspaceId": "ws-a",
        "type": job_type,
        "payload": {
            "workspaceId": "ws-a",
            **({"runId": "run-a"} if job_type == "analyze" else {"documentId": "doc-a"}),
        },
        "runId": "run-a" if job_type == "analyze" else None,
        "documentId": None if job_type == "analyze" else "doc-a",
    }
    db = _FakeDB(jobs=[job])
    ctx = {"db": db, "inference": object()}

    async def fake_service(*args: Any, **kwargs: Any) -> Any:
        return fake_result

    module = tasks.analysis if job_type == "analyze" else tasks.documents
    monkeypatch.setattr(module, service_attr, fake_service)

    await getattr(tasks, task_name)(ctx, "job-a")

    events = db.audit_events.docs
    assert any(event["action"] == action for event in events), events
    event = next(event for event in events if event["action"] == action)
    assert event["workspaceId"] == "ws-a"
    assert event["entity"] in {"document", "run"}


@pytest.mark.asyncio
async def test_worker_failure_emits_a_content_free_audit_event(monkeypatch):
    from app.workers import tasks

    job = {
        "_id": "job-a",
        "workspaceId": "ws-a",
        "type": "parse",
        "payload": {"workspaceId": "ws-a", "documentId": "doc-a"},
        "documentId": "doc-a",
    }
    db = _FakeDB(jobs=[job])
    ctx = {"db": db, "inference": object()}

    async def fail(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("synthetic failure with patient text: Jane Example")

    monkeypatch.setattr(tasks.documents, "parse_document", fail)

    with pytest.raises(ValueError):
        await tasks.parse_document_task(ctx, "job-a")

    events = db.audit_events.docs
    assert any(event["action"] == "document.parse_failed" for event in events), events
    failure = next(event for event in events if event["action"] == "document.parse_failed")
    assert "Jane Example" not in str(failure["details"])
    assert failure["details"]["errorType"] == "ValueError"


def test_audit_events_are_written_only_through_the_helper():
    calls = _audit_event_calls()
    assert calls, "No audit_events calls found; check the detector"

    problems: list[str] = []
    for path, operation, line in calls:
        if operation in {"insert_one", "insert_many"}:
            if path != "app/services/audit.py":
                problems.append(
                    f"{path}:{line} writes audit_events directly; use audit.log_event"
                )
        elif operation == "delete_many":
            if path != "app/services/retention.py":
                problems.append(
                    f"{path}:{line} deletes audit_events outside retention"
                )
        elif operation == "create_index":
            # Schema setup, not a log write. Index DDL belongs to db/indexes.py.
            if path != "app/db/indexes.py":
                problems.append(
                    f"{path}:{line} creates audit_events indexes; keep DDL in db/indexes.py"
                )
        else:
            problems.append(
                f"{path}:{line} performs audit_events.{operation}; the log must be append-only"
            )
    assert not problems, "\n".join(problems)


@pytest.mark.asyncio
async def test_retention_writes_a_protected_content_free_summary_before_deleting():
    old = retention.now() - retention.timedelta(days=10_000)
    recent = retention.now()
    old_event = {
        "_id": "audit-old",
        "workspaceId": "ws-a",
        "action": "document.uploaded",
        "createdAt": old,
    }
    protected_event = {
        "_id": "audit-protected",
        "workspaceId": retention.RETENTION_WORKSPACE_ID,
        "action": "retention.purged",
        "createdAt": old,
        "retentionProtected": True,
    }
    recent_event = {
        "_id": "audit-recent",
        "workspaceId": "ws-a",
        "action": "document.updated",
        "createdAt": recent,
    }
    db = _FakeDB(
        runs=[
            {
                "_id": "run-old",
                "status": "done",
                "createdAt": old,
            },
            {
                "_id": "run-new",
                "status": "done",
                "createdAt": recent,
            },
        ],
        jobs=[
            {
                "_id": "job-old",
                "status": "done",
                "createdAt": old,
            }
        ],
        conversations=[
            {
                "_id": "conv-old",
                "updatedAt": old,
            }
        ],
        messages=[{"_id": "msg-old", "conversationId": "conv-old"}],
        conversation_memory=[{"_id": "mem-old", "conversationId": "conv-old"}],
        audit_events=[old_event, protected_event, recent_event],
    )

    summary = await retention.run_retention(db)

    events = db.audit_events.docs
    purge_events = [
        event for event in events if event["action"] == "retention.purged"
    ]
    assert len(purge_events) == 2  # the new summary plus the protected old one
    new_summary = next(
        event for event in purge_events if event["_id"] != "audit-protected"
    )
    assert new_summary["workspaceId"] == retention.RETENTION_WORKSPACE_ID
    assert new_summary["retentionProtected"] is True
    assert new_summary["userId"] is None

    details = new_summary["details"]
    assert set(details) <= {
        "runs",
        "jobs",
        "conversations",
        "messages",
        "conversation_memory",
        "auditEventsCutoff",
    }
    forbidden = ("text", "email", "phone", "mrn", "ssn", "content", "patient")
    assert not any(
        token in key.lower() for key in details for token in forbidden
    ), details
    assert all(
        isinstance(value, int)
        for key, value in details.items()
        if key != "auditEventsCutoff"
    ), details

    # Old unprotected events are purged; the protected summary and recent
    # events survive.
    assert {event["_id"] for event in events} == {
        "audit-protected",
        new_summary["_id"],
        "audit-recent",
    }
    assert summary["audit_events"] == 1

    # The summary is written before the audit delete executes.
    operations = [call[0] for call in db.audit_events.calls]
    assert "insert_one" in operations and "delete_many" in operations
    assert operations.index("insert_one") < operations.index("delete_many")
