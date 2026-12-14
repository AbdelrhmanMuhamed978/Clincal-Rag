"""Tenant scoping at the data layer (audit finding P1-2 / I11).

These tests fail if a repository query on a tenant-owned collection can run
without ``workspaceId`` in its filter, if a worker trusts a job payload whose
workspace disagrees with the persisted job, or if a route returns a resource
from another workspace.
"""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from bson import ObjectId

from app.core.errors import NotFound
from app.repositories import content, conversations, runs

# ---------------------------------------------------------------------------
# Minimal in-memory Mongo stand-ins
# ---------------------------------------------------------------------------


def _matches(doc: dict[str, Any], filt: dict[str, Any]) -> bool:
    for key, expected in filt.items():
        actual = doc.get(key)
        if isinstance(expected, dict):
            if "$in" in expected:
                if actual not in expected["$in"]:
                    return False
            elif "$exists" in expected:
                if (key in doc) != bool(expected["$exists"]):
                    return False
            elif "$ne" in expected:
                if actual == expected["$ne"]:
                    return False
            elif "$lt" in expected:
                if actual is None or not actual < expected["$lt"]:
                    return False
            elif "$gt" in expected:
                if actual is None or not actual > expected["$gt"]:
                    return False
            else:
                return False
        elif actual != expected:
            return False
    return True


class _Cursor:
    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = docs

    def sort(self, *args: Any, **kwargs: Any) -> _Cursor:
        return self

    def skip(self, *args: Any, **kwargs: Any) -> _Cursor:
        return self

    def limit(self, *args: Any, **kwargs: Any) -> _Cursor:
        return self

    async def to_list(self, length: int | None = None) -> list[dict[str, Any]]:
        items = [dict(doc) for doc in self._docs]
        return items if length is None else items[:length]


class _FakeCollection:
    def __init__(self, docs: list[dict[str, Any]] | None = None) -> None:
        self.docs = [dict(doc) for doc in (docs or [])]
        self.calls: list[tuple[Any, ...]] = []

    def _filtered(self, filt: dict[str, Any]) -> list[dict[str, Any]]:
        return [doc for doc in self.docs if _matches(doc, filt)]

    async def find_one(self, filt: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        self.calls.append(("find_one", filt, args, kwargs))
        matches = self._filtered(filt)
        return dict(matches[0]) if matches else None

    def find(self, filt: dict[str, Any], *args: Any, **kwargs: Any) -> _Cursor:
        self.calls.append(("find", filt, args, kwargs))
        return _Cursor(self._filtered(filt))

    async def update_one(
        self, filt: dict[str, Any], update: dict[str, Any], *args: Any, **kwargs: Any
    ) -> Any:
        self.calls.append(("update_one", filt, update, args, kwargs))
        matched = self._filtered(filt)
        for doc in matched:
            for key, value in (update.get("$set") or {}).items():
                doc[key] = value
            for key in update.get("$unset") or {}:
                doc.pop(key, None)
            for key, value in (update.get("$inc") or {}).items():
                doc[key] = doc.get(key, 0) + value
        return SimpleNamespace(matched_count=len(matched), modified_count=len(matched))

    async def update_many(
        self, filt: dict[str, Any], update: dict[str, Any], *args: Any, **kwargs: Any
    ) -> Any:
        self.calls.append(("update_many", filt, update, args, kwargs))
        matched = self._filtered(filt)
        return SimpleNamespace(matched_count=len(matched), modified_count=len(matched))

    async def delete_one(
        self, filt: dict[str, Any], *args: Any, **kwargs: Any
    ) -> Any:
        self.calls.append(("delete_one", filt, args, kwargs))
        matches = self._filtered(filt)
        if matches:
            self.docs.remove(matches[0])
        return SimpleNamespace(deleted_count=1 if matches else 0)

    async def delete_many(
        self, filt: dict[str, Any], *args: Any, **kwargs: Any
    ) -> Any:
        self.calls.append(("delete_many", filt, args, kwargs))
        matches = self._filtered(filt)
        for doc in matches:
            self.docs.remove(doc)
        return SimpleNamespace(deleted_count=len(matches))

    async def insert_one(self, doc: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        self.calls.append(("insert_one", doc, args, kwargs))
        self.docs.append(dict(doc))
        return SimpleNamespace(inserted_id=doc.get("_id"))

    async def insert_many(self, docs: list[dict[str, Any]], *args: Any, **kwargs: Any) -> Any:
        self.calls.append(("insert_many", docs, args, kwargs))
        self.docs.extend(dict(doc) for doc in docs)
        return SimpleNamespace(inserted_ids=[doc.get("_id") for doc in docs])

    async def count_documents(
        self, filt: dict[str, Any], *args: Any, **kwargs: Any
    ) -> int:
        self.calls.append(("count_documents", filt, args, kwargs))
        return len(self._filtered(filt))

    async def aggregate(self, pipeline: Any, *args: Any, **kwargs: Any) -> _Cursor:
        self.calls.append(("aggregate", pipeline, args, kwargs))
        return _Cursor([])

    def list_search_indexes(self) -> list[Any]:
        return []


class _FakeDB:
    def __init__(self, **collections: list[dict[str, Any]]) -> None:
        self._collections = {
            name: _FakeCollection(docs) for name, docs in collections.items()
        }

    def __getattr__(self, name: str) -> _FakeCollection:
        if name.startswith("_"):
            raise AttributeError(name)
        collections = object.__getattribute__(self, "_collections")
        if name not in collections:
            collections[name] = _FakeCollection()
        return collections[name]

    def calls(self, collection: str) -> list[tuple[Any, ...]]:
        return self._collections[collection].calls


def _filter_has_workspace(call: tuple[Any, ...]) -> bool:
    filt = call[1]
    return isinstance(filt, dict) and "workspaceId" in filt


# ---------------------------------------------------------------------------
# Repository writes must carry workspaceId in the Mongo filter
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_document_updates_are_workspace_scoped():
    db = _FakeDB(documents=[{"_id": "doc-a", "workspaceId": "ws-a", "status": "uploaded"}])

    await content.set_document_status(
        db, workspace_id="ws-a", document_id="doc-a", status="parsing"
    )
    await content.set_document_profile(
        db,
        workspace_id="ws-a",
        document_id="doc-a",
        profile={"summary": "synthetic"},
        plan={"maxTokens": 100},
        source="manual",
    )
    await content.mark_profile_stale(
        db, workspace_id="ws-a", document_id="doc-a", error="synthetic"
    )
    await content.mark_index_failure(
        db,
        workspace_id="ws-a",
        document_id="doc-a",
        error="synthetic",
        retryable=True,
    )
    await content.clear_index_failure(db, workspace_id="ws-a", document_id="doc-a")
    await content.set_chunk_qa(
        db, workspace_id="ws-a", document_id="doc-a", qa={"issues": []}
    )

    calls = [call for call in db.calls("documents") if call[0] == "update_one"]
    assert len(calls) == 6
    assert all(_filter_has_workspace(call) for call in calls), calls


@pytest.mark.asyncio
async def test_chunk_writes_are_workspace_scoped():
    chunk_id = ObjectId()
    db = _FakeDB(
        chunks=[
            {
                "_id": chunk_id,
                "workspaceId": "ws-a",
                "documentId": "doc-a",
                "chunkIndex": 0,
                "text": "synthetic chunk",
            }
        ]
    )

    await content.update_chunk_index(
        db, workspace_id="ws-a", chunk_id=str(chunk_id), fields={"indexStatus": "indexed"}
    )

    update = db.calls("chunks")[-1]
    assert update[0] == "update_one"
    assert _filter_has_workspace(update), update


@pytest.mark.asyncio
async def test_merge_chunks_scopes_the_lookup_and_rejection():
    ids = [ObjectId(), ObjectId()]
    db = _FakeDB(
        chunks=[
            {
                "_id": ids[0],
                "workspaceId": "ws-a",
                "documentId": "doc-a",
                "chunkIndex": 0,
                "text": "synthetic one",
                "page": 1,
            },
            {
                "_id": ids[1],
                "workspaceId": "ws-a",
                "documentId": "doc-a",
                "chunkIndex": 1,
                "text": "synthetic two",
                "page": 2,
            },
        ]
    )

    merged = await content.merge_chunks(
        db, "ws-a", [str(ids[0]), str(ids[1])], reviewer_id="user-1"
    )

    assert merged is not None
    queries = [call for call in db.calls("chunks") if call[0] in {"find", "update_many"}]
    assert queries
    assert all(_filter_has_workspace(call) for call in queries), queries


@pytest.mark.asyncio
async def test_run_and_job_updates_are_workspace_scoped():
    db = _FakeDB(
        runs=[{"_id": "run-a", "workspaceId": "ws-a"}],
        jobs=[{"_id": "job-a", "workspaceId": "ws-a", "runId": "run-a"}],
    )

    await runs.update_run(
        db, workspace_id="ws-a", run_id="run-a", fields={"status": "running"}
    )
    assert await runs.find_job_by_run(db, workspace_id="ws-a", run_id="run-a")
    await runs.update_job(
        db, workspace_id="ws-a", job_id="job-a", fields={"status": "running"}
    )

    run_call = db.calls("runs")[-1]
    job_calls = db.calls("jobs")
    assert _filter_has_workspace(run_call), run_call
    assert all(_filter_has_workspace(call) for call in job_calls), job_calls


@pytest.mark.asyncio
async def test_conversation_queries_are_workspace_scoped():
    db = _FakeDB(
        conversations=[
            {
                "_id": "conv-a",
                "workspaceId": "ws-a",
                "userId": "user-1",
                "messageCount": 0,
            }
        ],
        messages=[
            {
                "_id": "msg-a",
                "workspaceId": "ws-a",
                "conversationId": "conv-a",
                "role": "user",
                "content": "synthetic",
            }
        ],
    )

    await conversations.update_conversation(
        db, workspace_id="ws-a", conversation_id="conv-a", fields={"summary": "s"}
    )
    await conversations.add_message(
        db,
        conversation_id="conv-a",
        workspace_id="ws-a",
        role="assistant",
        content="synthetic reply",
    )
    await conversations.list_messages(db, workspace_id="ws-a", conversation_id="conv-a")
    await conversations.recent_messages(
        db, workspace_id="ws-a", conversation_id="conv-a"
    )
    await conversations.delete_conversation(db, "ws-a", "conv-a", "user-1")

    conversation_calls = db.calls("conversations")
    message_calls = db.calls("messages")
    assert conversation_calls and message_calls
    # find_one/delete_one filters and both message listing filters must be scoped.
    for call in conversation_calls:
        if call[0] in {"find", "find_one", "update_one", "delete_one", "delete_many"}:
            assert _filter_has_workspace(call), call
    for call in message_calls:
        if call[0] in {"find", "delete_many"}:
            assert _filter_has_workspace(call), call


@pytest.mark.asyncio
async def test_record_test_run_is_workspace_scoped():
    db = _FakeDB(test_cases=[{"_id": "case-a", "workspaceId": "ws-a"}])

    await content.record_test_run(
        db, workspace_id="ws-a", test_id="case-a", result={"passed": True}
    )

    call = db.calls("test_cases")[-1]
    assert _filter_has_workspace(call), call


# ---------------------------------------------------------------------------
# Worker jobs: the payload workspace must match the persisted job
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_worker_rejects_job_when_payload_workspace_differs():
    from app.workers import tasks

    db = _FakeDB(
        jobs=[
            {
                "_id": "job-a",
                "workspaceId": "ws-a",
                "payload": {"workspaceId": "ws-b", "documentId": "doc-a"},
            }
        ]
    )

    with pytest.raises(RuntimeError, match="workspace"):
        await tasks._load_job({"db": db}, "job-a")


@pytest.mark.asyncio
async def test_worker_rejects_job_without_payload_workspace():
    from app.workers import tasks

    db = _FakeDB(
        jobs=[
            {
                "_id": "job-a",
                "workspaceId": "ws-a",
                "payload": {"documentId": "doc-a"},
            }
        ]
    )

    with pytest.raises(RuntimeError, match="workspace"):
        await tasks._load_job({"db": db}, "job-a")


@pytest.mark.asyncio
async def test_worker_accepts_job_when_payload_workspace_matches():
    from app.workers import tasks

    job = {
        "_id": "job-a",
        "workspaceId": "ws-a",
        "payload": {"workspaceId": "ws-a", "documentId": "doc-a"},
    }
    db = _FakeDB(jobs=[job])

    loaded = await tasks._load_job({"db": db}, "job-a")
    assert loaded == job


@pytest.mark.asyncio
async def test_enqueue_embeds_workspace_in_the_job_payload(monkeypatch):
    from app.services import jobs

    captured: dict[str, Any] = {}

    async def fake_create_job(
        db: Any,
        *,
        workspace_id: str,
        job_type: str,
        payload: dict[str, Any],
        run_id: str | None = None,
        document_id: str | None = None,
    ) -> dict[str, Any]:
        captured["payload"] = dict(payload)
        return {
            "_id": "job-a",
            "workspaceId": workspace_id,
            "type": job_type,
            "status": "queued",
        }

    class _Pool:
        async def enqueue_job(self, *args: Any, **kwargs: Any) -> None:
            return None

    monkeypatch.setattr(jobs.runs_repo, "create_job", fake_create_job)
    monkeypatch.setattr(jobs, "_pool", _Pool())

    await jobs.enqueue(
        _FakeDB(),
        workspace_id="ws-a",
        job_type="parse",
        function="parse_document_task",
        payload={"documentId": "doc-a"},
        document_id="doc-a",
    )

    assert captured["payload"]["workspaceId"] == "ws-a"
    assert captured["payload"]["documentId"] == "doc-a"


# ---------------------------------------------------------------------------
# Cross-tenant route tests
# ---------------------------------------------------------------------------


async def _allow(*args: Any, **kwargs: Any) -> None:
    return None


@pytest.mark.asyncio
async def test_document_route_hides_another_workspaces_document(monkeypatch):
    from app.api.v1 import documents as documents_api

    monkeypatch.setattr(documents_api, "require_workspace_access", _allow)
    db = _FakeDB(
        documents=[
            {"_id": "doc-a", "workspaceId": "ws-a", "fileName": "synthetic.pdf"}
        ]
    )

    with pytest.raises(NotFound):
        await documents_api.get_document(
            workspace_id="ws-b",
            document_id="doc-a",
            user={"_id": "user-1", "emailVerified": True},
            db=db,
        )


@pytest.mark.asyncio
async def test_chunk_route_hides_another_workspaces_chunk(monkeypatch):
    from app.api.v1 import chunks as chunks_api

    monkeypatch.setattr(chunks_api, "require_workspace_access", _allow)
    chunk_id = ObjectId()
    db = _FakeDB(
        chunks=[
            {
                "_id": chunk_id,
                "workspaceId": "ws-a",
                "documentId": "doc-a",
                "status": "accepted",
                "text": "synthetic",
            }
        ]
    )

    with pytest.raises(NotFound):
        await chunks_api.get_chunk(
            workspace_id="ws-b",
            chunk_id=str(chunk_id),
            user={"_id": "user-1", "emailVerified": True},
            db=db,
        )


@pytest.mark.asyncio
async def test_run_route_hides_another_workspaces_run(monkeypatch):
    from app.api.v1 import analyze as analyze_api

    monkeypatch.setattr(analyze_api, "require_workspace_access", _allow)
    db = _FakeDB(runs=[{"_id": "run-a", "workspaceId": "ws-a", "status": "done"}])

    with pytest.raises(NotFound):
        await analyze_api.get_run(
            workspace_id="ws-b",
            run_id="run-a",
            user={"_id": "user-1", "emailVerified": True},
            db=db,
        )


@pytest.mark.asyncio
async def test_conversation_route_hides_another_workspaces_conversation(monkeypatch):
    from app.api.v1 import assistant as assistant_api

    monkeypatch.setattr(assistant_api, "require_workspace_access", _allow)
    db = _FakeDB(
        conversations=[
            {
                "_id": "conv-a",
                "workspaceId": "ws-a",
                "userId": "user-1",
                "title": "synthetic",
            }
        ]
    )

    with pytest.raises(NotFound):
        await assistant_api.get_conversation(
            workspace_id="ws-b",
            conversation_id="conv-a",
            user={"_id": "user-1", "emailVerified": True},
            db=db,
        )


@pytest.mark.asyncio
async def test_proposal_route_hides_another_workspaces_proposal(monkeypatch):
    from app.api.v1 import assistant as assistant_api

    monkeypatch.setattr(assistant_api, "require_workspace_access", _allow)
    db = _FakeDB(
        proposals=[
            {
                "_id": "proposal-a",
                "workspaceId": "ws-a",
                "status": "pending",
                "type": "archive_chunk",
                "payload": {"chunkId": "chunk-a"},
            }
        ]
    )

    with pytest.raises(NotFound):
        await assistant_api.reject_proposal(
            workspace_id="ws-b",
            proposal_id="proposal-a",
            user={"_id": "user-1", "emailVerified": True},
            db=db,
        )


# ---------------------------------------------------------------------------
# Static guard: every tenant query is scoped or explicitly allowlisted
# ---------------------------------------------------------------------------

APP_DIR = Path(__file__).resolve().parents[1] / "app"

TENANT_COLLECTIONS = {
    "document_pages",
    "documents",
    "chunks",
    "runs",
    "jobs",
    "conversations",
    "messages",
    "proposals",
    "document_glossaries",
    "conversation_memory",
    "configs",
    "rules",
    "test_cases",
    "audit_events",
}
QUERY_OPS = {
    "find",
    "find_one",
    "update_one",
    "update_many",
    "delete_one",
    "delete_many",
    "count_documents",
    "aggregate",
    "replace_one",
}

# Every entry needs a reason. Keys are (relative file, function qualname,
# collection, operation). The guard fails if an entry becomes stale.
ALLOWLIST: dict[tuple[str, str, str, str], str] = {
    ("app/db/indexes.py", "ensure_regular_indexes", "configs", "find"): (
        "Startup index bootstrap must inspect published configs across all "
        "workspaces to enforce one published config per workspace."
    ),
    ("app/db/indexes.py", "ensure_regular_indexes", "configs", "update_one"): (
        "Archives a duplicate published config by _id after the global startup "
        "scan; the workspace came from that scanned document."
    ),
    ("app/db/migrations.py", "_backfill_lifecycle", "documents", "update_many"): (
        "Schema backfill applies a default field to every document; it has no "
        "tenant boundary by design."
    ),
    ("app/db/migrations.py", "_backfill_lifecycle", "chunks", "update_many"): (
        "Schema backfill applies a default field to every chunk; it has no "
        "tenant boundary by design."
    ),
    ("app/services/retention.py", "run_retention", "runs", "delete_many"): (
        "Retention is a deployment-wide sweep over terminal rows."
    ),
    ("app/services/retention.py", "run_retention", "jobs", "delete_many"): (
        "Retention is a deployment-wide sweep over terminal rows."
    ),
    ("app/services/retention.py", "run_retention", "conversations", "find"): (
        "Retention finds stale conversations in every workspace before deleting "
        "their messages and memory."
    ),
    ("app/services/retention.py", "run_retention", "messages", "delete_many"): (
        "Retention deletes messages by the conversation ids it just found."
    ),
    (
        "app/services/retention.py",
        "run_retention",
        "conversation_memory",
        "delete_many",
    ): "Retention deletes pinned memory by the stale conversation ids.",
    ("app/services/retention.py", "run_retention", "conversations", "delete_many"): (
        "Retention deletes the stale conversation ids it just found."
    ),
    ("app/services/retention.py", "run_retention", "audit_events", "delete_many"): (
        "Retention trims old audit events across all workspaces."
    ),
    (
        "app/services/analysis.py",
        "AtlasRetriever._vector_search",
        "chunks",
        "aggregate",
    ): (
        "The workspace filter lives inside the Atlas $vectorSearch filter "
        "payload built by AtlasRetriever._filter (covered by retrieval tests)."
    ),
    (
        "app/services/analysis.py",
        "AtlasRetriever._text_search",
        "chunks",
        "aggregate",
    ): (
        "The workspace filter lives inside the Atlas $search compound filter "
        "list (covered by retrieval tests)."
    ),
    ("app/workers/tasks.py", "_load_job", "jobs", "find_one"): (
        "ARQ passes only the job id, so the worker loads by _id and then "
        "_load_job rejects the job unless payload.workspaceId matches the "
        "persisted job workspace (test_worker_rejects_job_*)."
    ),
}


def _is_db_node(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id in {"db", "database"}
    if isinstance(node, ast.Attribute):
        return node.attr == "db"
    if isinstance(node, ast.Subscript):
        return isinstance(node.slice, ast.Constant) and node.slice.value == "db"
    return False


def _collect_assignments(node: ast.AST) -> dict[str, ast.AST]:
    """Map simple local names to their assigned value inside one function."""
    out: dict[str, ast.AST] = {}

    def walk(current: ast.AST) -> None:
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return
        if isinstance(current, ast.Assign) and len(current.targets) == 1:
            target = current.targets[0]
            if isinstance(target, ast.Name):
                out[target.id] = current.value
        elif isinstance(current, ast.AnnAssign) and isinstance(current.target, ast.Name):
            if current.value is not None:
                out[current.target.id] = current.value
        for child in ast.iter_child_nodes(current):
            walk(child)

    for statement in getattr(node, "body", []):
        walk(statement)
    return out


def _dict_has_workspace(
    node: ast.AST | None, assignments: dict[str, ast.AST], depth: int = 0
) -> bool:
    if node is None or depth > 6:
        return False
    if isinstance(node, ast.Name):
        return _dict_has_workspace(assignments.get(node.id), assignments, depth + 1)
    if isinstance(node, ast.Dict):
        for key, value in zip(node.keys, node.values, strict=False):
            if key is None:
                if _dict_has_workspace(value, assignments, depth + 1):
                    return True
            elif isinstance(key, ast.Constant) and key.value == "workspaceId":
                return True
        return False
    if isinstance(node, ast.DictComp):
        if isinstance(node.key, ast.Constant) and node.key.value == "workspaceId":
            return True
        return False
    return False


def _pipeline_has_workspace_match(
    node: ast.AST | None, assignments: dict[str, ast.AST], depth: int = 0
) -> bool:
    if node is None or depth > 6:
        return False
    if isinstance(node, ast.Name):
        return _pipeline_has_workspace_match(
            assignments.get(node.id), assignments, depth + 1
        )
    if isinstance(node, (ast.List, ast.Tuple)):
        for element in node.elts:
            if isinstance(element, ast.Dict):
                for key, value in zip(element.keys, element.values, strict=False):
                    if isinstance(key, ast.Constant) and key.value == "$match":
                        if _dict_has_workspace(value, assignments, depth + 1):
                            return True
        return False
    return False


class _TenantCallCollector(ast.NodeVisitor):
    def __init__(self, relative_path: str) -> None:
        self.relative_path = relative_path
        self.stack: list[str] = []
        self.assignments: list[dict[str, ast.AST]] = [{}]
        self.found: list[tuple[str, str, str, str, int, bool]] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.stack.append(node.name)
        self.assignments.append(_collect_assignments(node))
        self.generic_visit(node)
        self.assignments.pop()
        self.stack.pop()

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in QUERY_OPS:
            collection = func.value
            if (
                isinstance(collection, ast.Attribute)
                and collection.attr in TENANT_COLLECTIONS
                and _is_db_node(collection.value)
            ):
                workspace_scope = self.assignments[-1]
                first = node.args[0] if node.args else None
                if func.attr == "aggregate":
                    scoped = _pipeline_has_workspace_match(first, workspace_scope)
                else:
                    scoped = _dict_has_workspace(first, workspace_scope)
                self.found.append(
                    (
                        self.relative_path,
                        ".".join(self.stack),
                        collection.attr,
                        func.attr,
                        node.lineno,
                        scoped,
                    )
                )
        self.generic_visit(node)


def _tenant_calls() -> list[tuple[str, str, str, str, int, bool]]:
    collector: list[tuple[str, str, str, str, int, bool]] = []
    for path in sorted(APP_DIR.rglob("*.py")):
        relative = path.relative_to(APP_DIR.parent).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        visitor = _TenantCallCollector(relative)
        visitor.visit(tree)
        collector.extend(visitor.found)
    return collector


def test_every_tenant_query_is_scoped_or_allowlisted():
    calls = _tenant_calls()
    assert calls, "AST guard found no Mongo tenant queries; check the detector"

    problems: list[str] = []
    seen: set[tuple[str, str, str, str]] = set()
    for path, function, collection, operation, line, scoped in calls:
        key = (path, function, collection, operation)
        seen.add(key)
        if scoped:
            continue
        if key in ALLOWLIST:
            continue
        problems.append(
            f"{path}:{line} {function} -> {collection}.{operation} has no "
            "workspaceId in its filter (add it or allowlist the site with a reason)"
        )

    stale = sorted(set(ALLOWLIST) - seen)
    assert not stale, f"Stale tenant allowlist entries: {stale}"
    assert not problems, "\n".join(problems)
