from datetime import timedelta
from types import SimpleNamespace

import pytest

from app.repositories.common import now
from app.services import retention


class _Cursor:
    def __init__(self, docs):
        self._docs = docs

    async def to_list(self, length=None):  # noqa: ARG002
        return self._docs


class _Collection:
    def __init__(self, docs):
        self.docs = [dict(doc) for doc in docs]

    @staticmethod
    def _match(doc, flt):
        for key, cond in flt.items():
            if isinstance(cond, dict):
                if "$in" in cond and doc.get(key) not in cond["$in"]:
                    return False
                if "$ne" in cond and doc.get(key) == cond["$ne"]:
                    return False
                if "$lt" in cond:
                    value = doc.get(key)
                    if value is None or not value < cond["$lt"]:
                        return False
            elif doc.get(key) != cond:
                return False
        return True

    async def insert_one(self, doc):
        self.docs.append(dict(doc))
        return SimpleNamespace(inserted_id=doc.get("_id"))

    async def delete_many(self, flt):
        keep = [doc for doc in self.docs if not self._match(doc, flt)]
        deleted = len(self.docs) - len(keep)
        self.docs = keep
        return SimpleNamespace(deleted_count=deleted)

    def find(self, flt, projection=None):
        matched = [doc for doc in self.docs if self._match(doc, flt)]
        if projection:
            keys = [key for key, value in projection.items() if value]
            matched = [{key: doc[key] for key in keys} for doc in matched]
        return _Cursor(matched)


class _FakeDB:
    def __init__(self, **collections):
        for name, docs in collections.items():
            setattr(self, name, _Collection(docs))


@pytest.fixture
def fake_settings(monkeypatch):
    settings = SimpleNamespace(
        retention_runs_days=30,
        retention_jobs_days=7,
        retention_conversations_days=10,
        retention_audit_days=5,
    )
    monkeypatch.setattr(retention, "get_settings", lambda: settings)
    return settings


def _days_ago(days):
    return now() - timedelta(days=days)


@pytest.mark.asyncio
async def test_retention_deletes_only_terminal_expired_records(fake_settings):
    db = _FakeDB(
        runs=[
            {"_id": "r-old-done", "status": "done", "createdAt": _days_ago(31)},
            {"_id": "r-old-queued", "status": "queued", "createdAt": _days_ago(31)},
            {"_id": "r-new-done", "status": "done", "createdAt": _days_ago(1)},
        ],
        jobs=[
            {"_id": "j-old-done", "status": "done", "createdAt": _days_ago(8)},
            {"_id": "j-old-running", "status": "running", "createdAt": _days_ago(8)},
            {"_id": "j-new-failed", "status": "failed", "createdAt": _days_ago(1)},
        ],
        conversations=[
            {"_id": "c-stale", "updatedAt": _days_ago(11)},
            {"_id": "c-fresh", "updatedAt": _days_ago(2)},
        ],
        messages=[
            {"_id": "m1", "conversationId": "c-stale", "createdAt": _days_ago(11)},
            {"_id": "m2", "conversationId": "c-fresh", "createdAt": _days_ago(2)},
        ],
        conversation_memory=[
            {"_id": "cm1", "conversationId": "c-stale"},
            {"_id": "cm2", "conversationId": "c-fresh"},
        ],
        audit_events=[
            {"_id": "a-old", "createdAt": _days_ago(6)},
            {"_id": "a-new", "createdAt": _days_ago(1)},
        ],
    )

    summary = await retention.run_retention(db)

    assert summary == {
        "runs": 1,
        "jobs": 1,
        "conversations": 1,
        "messages": 1,
        "conversation_memory": 1,
        "audit_events": 1,
    }
    assert [doc["_id"] for doc in db.runs.docs] == ["r-old-queued", "r-new-done"]
    assert [doc["_id"] for doc in db.jobs.docs] == ["j-old-running", "j-new-failed"]
    assert [doc["_id"] for doc in db.conversations.docs] == ["c-fresh"]
    assert [doc["_id"] for doc in db.messages.docs] == ["m2"]
    assert [doc["_id"] for doc in db.conversation_memory.docs] == ["cm2"]
    assert [doc["_id"] for doc in db.audit_events.docs][0] == "a-new"
    purge = [
        doc for doc in db.audit_events.docs if doc.get("action") == "retention.purged"
    ]
    assert len(purge) == 1
    assert purge[0]["retentionProtected"] is True


@pytest.mark.asyncio
async def test_retention_is_noop_on_empty_database(fake_settings):
    db = _FakeDB(
        runs=[],
        jobs=[],
        conversations=[],
        messages=[],
        conversation_memory=[],
        audit_events=[],
    )
    summary = await retention.run_retention(db)
    assert all(value == 0 for value in summary.values())
