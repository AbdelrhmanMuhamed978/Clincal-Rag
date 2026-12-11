"""Idempotent data migrations recorded in `schema_meta`.

API, worker and bootstrap all call `ensure_schema`; the version guard makes
extra calls cheap and safe during rolling restarts.
"""
from __future__ import annotations

from typing import Any

from app.core.logging import get_logger
from app.repositories.common import now

log = get_logger(__name__)

SCHEMA_VERSION = 2


async def _backfill_lifecycle(db: Any) -> None:
    document_defaults = {
        "documentType": "guideline",
        "version": None,
        "publicationDate": None,
        "supersedes": None,
        "supersededBy": None,
        "superseded": False,
    }
    for field, default in document_defaults.items():
        await db.documents.update_many(
            {field: {"$exists": False}}, {"$set": {field: default}}
        )
    await db.chunks.update_many(
        {"documentType": {"$exists": False}},
        {"$set": {"documentType": "guideline"}},
    )
    await db.chunks.update_many(
        {"superseded": {"$exists": False}}, {"$set": {"superseded": False}}
    )


async def ensure_schema(db: Any) -> int:
    meta = await db.schema_meta.find_one({"_id": "schema"})
    current = int((meta or {}).get("version", 0))
    if current >= SCHEMA_VERSION:
        return current
    await _backfill_lifecycle(db)
    await db.schema_meta.update_one(
        {"_id": "schema"},
        {"$set": {"version": SCHEMA_VERSION, "updatedAt": now()}},
        upsert=True,
    )
    log.info("schema_migrated", from_version=current, to_version=SCHEMA_VERSION)
    return SCHEMA_VERSION
