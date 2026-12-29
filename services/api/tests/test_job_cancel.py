"""Job cancellation, zombie-job prevention, and non-blocking semantic jobs."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from app.api.v1 import jobs as jobs_api
from app.core.errors import NotFound
from app.repositories import content
from app.repositories import runs as runs_repo
from app.services import chunk_semantics
from app.services import jobs as jobs_service
from app.workers import tasks
from tests.test_tenant_scoping import _Cursor, _FakeCollection


class _MemCollection(_FakeCollection):
    """In-memory collection with realistic sort and update_many semantics."""

    @staticmethod
    def _sort_docs(docs: list[dict[str, Any]], spec: Any) -> list[dict[str, Any]]:
        if not spec:
            return docs
        if isinstance(spec, str):
            spec = [(spec, 1)]
        for field, direction in reversed(list(spec)):
            docs.sort(
                key=lambda d: d.get(field) or "",
                reverse=int(direction) < 0,
            )
        return docs

    def find(self, filt: dict[str, Any], *args: Any, **kwargs: Any) -> _Cursor:
        docs = self._filtered(filt)
        docs = self._sort_docs(docs, kwargs.get("sort"))
        return _Cursor(docs)

    async def find_one(
        self, filt: dict[str, Any], *args: Any, **kwargs: Any
    ) -> Any:
        docs = self._filtered(filt)
        docs = self._sort_docs(docs, kwargs.get("sort"))
        return dict(docs[0]) if docs else None

    async def update_many(
        self, filt: dict[str, Any], update: dict[str, Any], *args: Any, **kwargs: Any
    ) -> Any:
        self.calls.append(("update_many", filt, update, args, kwargs))
        matched = self._filtered(filt)
        for doc in matched:
            self._apply(doc, update)
        return SimpleNamespace(
            matched_count=len(matched), modified_count=len(matched)
        )

    async def update_one(
        self, filt: dict[str, Any], update: dict[str, Any], *args: Any, **kwargs: Any
    ) -> Any:
        self.calls.append(("update_one", filt, update, args, kwargs))
        matched = self._filtered(filt)
        for doc in matched:
            self._apply(doc, update)
        return SimpleNamespace(
            matched_count=len(matched), modified_count=len(matched)
        )

    @staticmethod
    def _apply(doc: dict[str, Any], update: dict[str, Any]) -> None:
        for key, value in (update.get("$set") or {}).items():
            doc[key] = value
        for key in update.get("$unset") or {}:
            doc.pop(key, None)


class _MemDB:
    def __init__(self, **collections: list[dict[str, Any]]) -> None:
        self._collections: dict[str, _MemCollection] = {}
        for name, docs in collections.items():
            self._collections[name] = _MemCollection(docs)

    def __getattr__(self, name: str) -> _MemCollection:
        if name.startswith("_"):
            raise AttributeError(name)
        return self._collections.setdefault(name, _MemCollection())

    def collection_docs(self, name: str) -> list[dict[str, Any]]:
        return self._collections[name].docs


class _FakePool:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    async def zrem(self, key: str, member: str) -> int:
        self.calls.append(("zrem", (key, member)))
        return 1

    async def zadd(self, key: str, mapping: dict[str, float]) -> int:
        self.calls.append(("zadd", (key, dict(mapping))))
        return 1


def _job(
    job_id: str = "job-1",
    *,
    workspace_id: str = "ws-1",
    job_type: str = "semantic",
    status: str = "running",
    document_id: str | None = "doc-1",
    created_at: str = "2026-12-27T10:00:00Z",
    progress: int = 39,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"workspaceId": workspace_id}
    if document_id:
        payload["documentId"] = document_id
    return {
        "_id": job_id,
        "workspaceId": workspace_id,
        "type": job_type,
        "status": status,
        "progress": progress,
        "message": "Semantic enrichment 108/311" if job_type == "semantic" else "Running",
        "error": None,
        "documentId": document_id,
        "payload": payload,
        "createdAt": created_at,
        "updatedAt": created_at,
    }


@pytest.fixture
def fake_pool(monkeypatch) -> _FakePool:
    pool = _FakePool()
    monkeypatch.setattr(jobs_service, "_pool", pool)
    return pool


def test_semantic_job_is_not_reported_as_blocking_active_job():
    semantic = _job("sem-new", created_at="2026-12-27T10:05:00Z")
    blocking = _job(
        "chunk-old", job_type="chunk", created_at="2026-12-27T10:01:00Z"
    )
    db = _MemDB(jobs=[blocking, semantic])

    active = asyncio.run(runs_repo.active_jobs_for_documents(db, "ws-1", ["doc-1"]))
    assert list(active) == ["doc-1"]
    assert active["doc-1"]["_id"] == "chunk-old"

    sem_only = asyncio.run(
        runs_repo.active_jobs_for_documents(
            db, "ws-1", ["doc-1"], job_type="semantic"
        )
    )
    assert sem_only["doc-1"]["_id"] == "sem-new"

    # Delete/document-busy guard must ignore semantic jobs entirely.
    only_sem_db = _MemDB(jobs=[semantic])
    assert (
        asyncio.run(
            runs_repo.find_active_document_job(only_sem_db, "ws-1", "doc-1")
        )
        is None
    )
    assert (
        asyncio.run(
            runs_repo.find_active_document_job(
                only_sem_db, "ws-1", "doc-1", job_type="semantic"
            )
        )["_id"]
        == "sem-new"
    )


def test_cancel_job_marks_canceled_signals_arq_and_clears_pending_semantics(
    fake_pool,
):
    chunks = [
        {"_id": "c1", "workspaceId": "ws-1", "documentId": "doc-1", "semanticStatus": "done", "semantic": "Keep me"},
        {"_id": "c2", "workspaceId": "ws-1", "documentId": "doc-1", "semanticStatus": "pending"},
        {"_id": "c3", "workspaceId": "ws-1", "documentId": "doc-1", "semanticStatus": "pending"},
        {"_id": "other", "workspaceId": "ws-1", "documentId": "doc-2", "semanticStatus": "pending"},
    ]
    db = _MemDB(
        jobs=[_job("job-1", status="running")],
        chunks=chunks,
        documents=[{"_id": "doc-1", "workspaceId": "ws-1", "status": "review"}],
    )

    canceled = asyncio.run(
        jobs_service.cancel_job(db, workspace_id="ws-1", job_id="job-1")
    )
    assert canceled is not None
    assert canceled["status"] == "canceled"
    assert canceled["error"] is None
    assert canceled["progress"] == 39  # progress preserved for context

    # ARQ abort signal + queue removal were issued.
    ops = [c[0] for c in fake_pool.calls]
    assert "zrem" in ops and "zadd" in ops

    by_id = {c["_id"]: c for c in db.collection_docs("chunks")}
    assert by_id["c1"]["semanticStatus"] == "done"
    assert by_id["c1"]["semantic"] == "Keep me"
    assert "semanticStatus" not in by_id["c2"]
    assert "semanticStatus" not in by_id["c3"]
    assert by_id["other"]["semanticStatus"] == "pending"  # other doc untouched

    # Idempotent second call leaves job canceled.
    again = asyncio.run(
        jobs_service.cancel_job(db, workspace_id="ws-1", job_id="job-1")
    )
    assert again["status"] == "canceled"


def test_cancel_job_is_workspace_scoped_and_unknown_safe(fake_pool):
    db = _MemDB(jobs=[_job("job-1", workspace_id="ws-a")])
    assert (
        asyncio.run(
            jobs_service.cancel_job(db, workspace_id="ws-b", job_id="job-1")
        )
        is None
    )
    assert db.collection_docs("jobs")[0]["status"] == "running"
    assert (
        asyncio.run(
            jobs_service.cancel_job(db, workspace_id="ws-a", job_id="missing")
        )
        is None
    )


def test_cancel_job_restores_document_status_for_busy_blocking_job(
    fake_pool, monkeypatch
):
    db = _MemDB(
        jobs=[_job("idx-1", job_type="index", status="running")],
        documents=[{"_id": "doc-1", "workspaceId": "ws-1", "status": "indexing"}],
    )

    async def fake_stats(_db, _ws, ids):
        return {ids[0]: {"total": 20, "acceptedIndexed": 15}}

    monkeypatch.setattr(content, "chunk_stats", fake_stats)
    asyncio.run(jobs_service.cancel_job(db, workspace_id="ws-1", job_id="idx-1"))
    assert db.collection_docs("documents")[0]["status"] == "indexed"


def test_worker_updates_never_overwrite_canceled_status():
    db = _MemDB(jobs=[_job("job-1", status="canceled", progress=39)])
    ctx = {"db": db, "inference": object()}

    async def run():
        assert await tasks._mark_running(ctx, "ws-1", "job-1") is False
        await tasks._progress(ctx, "ws-1", "job-1", 75, "late progress")
        assert await tasks._mark_done(ctx, "ws-1", "job-1", {"done": 1}) is False
        assert await tasks._mark_failed(ctx, "ws-1", "job-1", "boom") is False

    asyncio.run(run())
    job = db.collection_docs("jobs")[0]
    assert job["status"] == "canceled"
    assert job["progress"] == 39
    assert job["error"] is None


def test_semantic_task_does_not_start_when_already_canceled(monkeypatch):
    db = _MemDB(jobs=[_job("job-1", status="canceled")])
    ctx = {"db": db, "inference": object()}
    calls = []

    async def fake_semantic(*args, **kwargs):
        calls.append(1)
        return {"total": 0, "done": 0, "failed": 0}

    monkeypatch.setattr(tasks.documents, "semantic_only", fake_semantic)
    asyncio.run(tasks.semantic_chunk_task(ctx, "job-1"))
    assert calls == []
    assert db.collection_docs("jobs")[0]["status"] == "canceled"


def test_semantic_task_marks_canceled_on_asyncio_cancellation(monkeypatch):
    """Reproduces the ARQ abort / worker-cancel path that left zombie jobs."""
    db = _MemDB(
        jobs=[_job("job-1", status="queued")],
        chunks=[
            {"_id": "c1", "workspaceId": "ws-1", "documentId": "doc-1", "semanticStatus": "pending"},
            {"_id": "c2", "workspaceId": "ws-1", "documentId": "doc-1", "semanticStatus": "done", "semantic": "done text"},
        ],
        audit_events=[],
    )
    ctx = {"db": db, "inference": object()}
    started = asyncio.Event()

    async def slow_semantic(*args, **kwargs):
        started.set()
        await asyncio.sleep(3600)
        return {}

    monkeypatch.setattr(tasks.documents, "semantic_only", slow_semantic)

    async def run():
        task = asyncio.create_task(tasks.semantic_chunk_task(ctx, "job-1"))
        await started.wait()
        task.cancel()  # what ARQ does on abort / timeout
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    job = db.collection_docs("jobs")[0]
    assert job["status"] == "canceled"
    assert job["error"] is None

    chunks = {c["_id"]: c for c in db.collection_docs("chunks")}
    assert "semanticStatus" not in chunks["c1"]
    assert chunks["c2"]["semanticStatus"] == "done"

    audits = db.collection_docs("audit_events")
    assert any(
        e["action"] == "document.semantic_failed"
        and e["details"].get("canceled") is True
        for e in audits
    )


def test_semantic_task_restores_canceled_on_cooperative_result(monkeypatch, fake_pool):
    """End-to-end cooperative cancel: cancel_job flips Mongo -> task stops cleanly."""
    chunks = [
        {
            "_id": f"c{i}",
            "workspaceId": "ws-1",
            "documentId": "doc-1",
            "unitType": "child",
            "evidenceEligible": True,
            "status": "pending",
            "semanticStatus": "pending",
            "text": "Passage text.",
        }
        for i in range(30)
    ]
    db = _MemDB(
        jobs=[_job("job-1", status="queued")],
        documents=[{"_id": "doc-1", "workspaceId": "ws-1", "status": "review"}],
        chunks=chunks,
        audit_events=[],
    )

    batch_calls = 0

    class _429Inference:
        async def generate(self, **kwargs):
            nonlocal batch_calls
            batch_calls += 1
            # User clicks Cancel while first batch is hitting a 429.
            await jobs_service.cancel_job(db, workspace_id="ws-1", job_id="job-1")
            raise RuntimeError("External LLM returned HTTP 429: rate limit exceeded")

    async def fake_aux(_db, _ws, _inference):
        return "external", "allam-2-7b"

    monkeypatch.setattr(chunk_semantics, "resolve_aux_provider", fake_aux)
    monkeypatch.setattr(
        chunk_semantics,
        "get_settings",
        lambda: SimpleNamespace(semantic_batch_size=10),
    )
    monkeypatch.setattr(
        content, "semantic_eligible_chunks", lambda d, w, doc: _async_val(chunks)
    )
    monkeypatch.setattr(
        content, "update_chunk_semantics", _fake_update_semantics(db)
    )

    async def run():
        task = asyncio.create_task(tasks.semantic_chunk_task(ctx, "job-1"))
        # Give the scheduled cancel_job callback a chance to execute; fake
        # sleeps are instant, so poll briefly until the task completes.
        for _ in range(500):
            if task.done():
                break
            await asyncio.sleep(0.001)
        assert task.done(), "semantic task did not stop after cancel"
        await task

    ctx = {"db": db, "inference": _429Inference()}

    asyncio.run(run())
    job = db.collection_docs("jobs")[0]
    assert job["status"] == "canceled"
    # Rate-limited batch never marked failed and never retried 4x.
    assert batch_calls == 1
    assert not any(c.get("semanticStatus") == "failed" for c in chunks)


def _fake_update_semantics(db: _MemDB):
    async def update(
        _db,
        *,
        workspace_id,
        chunk_id,
        status,
        semantic=None,
        population=None,
        error=None,
    ):
        target = next(c for c in db.collection_docs("chunks") if c["_id"] == chunk_id)
        target["semanticStatus"] = status
        if semantic is not None:
            target["semantic"] = semantic
        if error is not None:
            target["semanticError"] = error
    return update


async def _async_val(value):
    return value


@pytest.mark.asyncio
async def test_enrich_document_cancels_between_batches_without_failing_chunks(monkeypatch):
    chunks = [
        {
            "_id": f"c{i:02d}",
            "workspaceId": "ws-1",
            "documentId": "doc-1",
            "unitType": "child",
            "evidenceEligible": True,
            "status": "pending",
            "text": f"Guideline text {i}",
        }
        for i in range(30)
    ]
    canceled = False

    class _Inference:
        def __init__(self):
            self.calls = 0

        async def generate(self, **kwargs):
            nonlocal canceled
            self.calls += 1
            if self.calls == 1:
                canceled = True  # user cancels right after first batch
            return '{"summaries": {}}'

    # Return proper summaries for batch 1 only
    inference = _Inference()

    async def fake_generate(**kwargs):
        nonlocal canceled
        inference.calls += 1
        import json
        import re
        ids = re.findall(r"^\[([^\]]+)\]", kwargs["prompt"], re.M)
        if inference.calls == 1:
            canceled = True
        return json.dumps({
            "summaries": {cid: {"semantic": "Summary.", "population": ""} for cid in ids}
        })

    inference.generate = fake_generate

    async def fake_aux(*args):
        return "external", "openai/gpt-oss-120b"

    async def fake_update(_db, *, workspace_id, chunk_id, status, semantic=None, population=None, error=None):
        target = next(c for c in chunks if c["_id"] == chunk_id)
        target["semanticStatus"] = status
        if semantic is not None:
            target["semantic"] = semantic
        if error:
            target["semanticError"] = error

    monkeypatch.setattr(chunk_semantics.content, "semantic_eligible_chunks", lambda *a: _async_val(chunks))
    monkeypatch.setattr(chunk_semantics.content, "update_chunk_semantics", fake_update)
    monkeypatch.setattr(chunk_semantics, "resolve_aux_provider", fake_aux)
    monkeypatch.setattr(chunk_semantics, "get_settings", lambda: SimpleNamespace(semantic_batch_size=10))

    async def is_canceled():
        return canceled

    summary = await chunk_semantics.enrich_document(
        None,
        document={"_id": "doc-1", "workspaceId": "ws-1"},
        inference=inference,
        is_canceled=is_canceled,
    )
    assert summary["canceled"] is True
    assert summary["done"] == 10
    assert summary["failed"] == 0
    assert inference.calls == 1
    done_chunks = [c for c in chunks if c.get("semanticStatus") == "done"]
    assert len(done_chunks) == 10
    assert not any(c.get("semanticStatus") == "failed" for c in chunks)


@pytest.mark.asyncio
async def test_jobs_api_cancel_route_audits_and_returns_job_out(monkeypatch, fake_pool):
    db = _MemDB(jobs=[_job("job-1", status="running")])

    async def allow(*args, **kwargs):
        return None

    monkeypatch.setattr(jobs_api, "ensure_verified", lambda user: None)
    monkeypatch.setattr(jobs_api, "require_workspace_access", allow)

    out = await jobs_api.cancel_job(
        workspace_id="ws-1",
        job_id="job-1",
        user={"_id": "user-1"},
        db=db,
    )
    assert out.status == "canceled"
    audits = db.collection_docs("audit_events")
    assert len(audits) == 1
    assert audits[0]["action"] == "job.canceled"
    assert audits[0]["userId"] == "user-1"

    # Unknown job raises NotFound.
    with pytest.raises(NotFound):
        await jobs_api.cancel_job(
            workspace_id="ws-1",
            job_id="missing",
            user={"_id": "user-1"},
            db=db,
        )
