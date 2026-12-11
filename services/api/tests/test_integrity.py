from types import SimpleNamespace

import pytest

from app.db import migrations
from app.repositories import runs as runs_repo
from app.repositories.common import now


class _AsyncCursor:
    def __init__(self, docs):
        self._docs = docs

    async def to_list(self, length=None):  # noqa: ARG002
        return self._docs


def _matches(doc, flt):
    for key, cond in flt.items():
        if isinstance(cond, dict):
            if "$exists" in cond and (key in doc) != cond["$exists"]:
                return False
            if "$in" in cond and doc.get(key) not in cond["$in"]:
                return False
        elif doc.get(key) != cond:
            return False
    return True


class _Collection:
    def __init__(self, docs):
        self.docs = [dict(doc) for doc in docs]

    async def find_one(self, flt, sort=None):  # noqa: ARG002
        for doc in self.docs:
            if _matches(doc, flt):
                return doc
        return None

    async def insert_one(self, doc):
        self.docs.append(doc)

    async def update_many(self, flt, update):
        for doc in self.docs:
            if _matches(doc, flt):
                doc.update(update.get("$set", {}))
        return SimpleNamespace(modified_count=len(self.docs))

    async def update_one(self, flt, update, upsert=False):
        for doc in self.docs:
            if _matches(doc, flt):
                doc.update(update.get("$set", {}))
                return SimpleNamespace(modified_count=1, matched_count=1)
        if upsert:
            doc = {"_id": flt.get("_id")}
            doc.update(update.get("$set", {}))
            self.docs.append(doc)
            return SimpleNamespace(modified_count=1, matched_count=0, upserted_id=doc["_id"])
        return SimpleNamespace(modified_count=0, matched_count=0)


class _FakeDB:
    def __init__(self, **collections):
        for name, docs in collections.items():
            setattr(self, name, _Collection(docs))


@pytest.mark.asyncio
async def test_ensure_schema_backfills_lifecycle_fields():
    db = _FakeDB(
        schema_meta=[],
        documents=[
            {"_id": "legacy"},
            {"_id": "current", "documentType": "local_policy", "superseded": True},
        ],
        chunks=[{"_id": "c1"}],
    )
    version = await migrations.ensure_schema(db)
    assert version == migrations.SCHEMA_VERSION
    legacy = db.documents.docs[0]
    assert legacy["documentType"] == "guideline"
    assert legacy["superseded"] is False
    assert legacy["version"] is None
    current = db.documents.docs[1]
    assert current["documentType"] == "local_policy"
    assert current["superseded"] is True
    assert current["version"] is None
    assert db.chunks.docs[0]["documentType"] == "guideline"
    assert db.chunks.docs[0]["superseded"] is False
    assert db.schema_meta.docs[0]["version"] == migrations.SCHEMA_VERSION


@pytest.mark.asyncio
async def test_ensure_schema_is_idempotent():
    db = _FakeDB(
        schema_meta=[{"_id": "schema", "version": migrations.SCHEMA_VERSION}],
        documents=[{"_id": "legacy"}],
        chunks=[],
    )
    version = await migrations.ensure_schema(db)
    assert version == migrations.SCHEMA_VERSION
    assert "documentType" not in db.documents.docs[0]


@pytest.mark.asyncio
async def test_create_run_stores_and_finds_idempotency_key():
    db = _FakeDB(runs=[])
    created = await runs_repo.create_run(
        db,
        workspace_id="ws-1",
        user_id="u-1",
        input_text="question",
        input_hash="hash",
        provider="colab",
        model=None,
        include_draft=False,
        idempotency_key="retry-key-1",
    )
    assert created["idempotencyKey"] == "retry-key-1"
    found = await runs_repo.find_run_by_idempotency(db, "ws-1", "retry-key-1")
    assert found is not None and found["_id"] == created["_id"]
    assert await runs_repo.find_run_by_idempotency(db, "ws-1", "other") is None


@pytest.mark.asyncio
async def test_create_run_omits_empty_idempotency_key():
    db = _FakeDB(runs=[])
    created = await runs_repo.create_run(
        db,
        workspace_id="ws-1",
        user_id="u-1",
        input_text="question",
        input_hash="hash",
        provider="colab",
        model=None,
        include_draft=False,
    )
    assert "idempotencyKey" not in created
    assert created["createdAt"] <= now()
