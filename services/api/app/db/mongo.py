"""Async MongoDB client lifecycle."""
from __future__ import annotations

import asyncio
from typing import Any

from pymongo import AsyncMongoClient
from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import get_settings
from app.core.logging import get_logger

log = get_logger(__name__)

_client: AsyncMongoClient | None = None


def get_client() -> AsyncMongoClient:
    global _client
    if _client is None:
        settings = get_settings()
        _client = AsyncMongoClient(
            settings.mongodb_uri,
            tz_aware=True,
            serverSelectionTimeoutMS=settings.mongodb_timeout_ms,
            appname="clinical-rag-v2",
        )
    return _client


def get_db() -> AsyncDatabase:
    return get_client()[get_settings().mongodb_db]


async def ping() -> bool:
    await get_client().admin.command("ping")
    return True


async def wait_for_mongo(attempts: int = 10, delay: float = 2.0) -> None:
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            await ping()
            log.info("mongo_connected", attempt=attempt)
            return
        except Exception as exc:  # pragma: no cover - depends on environment
            last = exc
            log.warning("mongo_not_ready", attempt=attempt, error=str(exc))
            await asyncio.sleep(delay)
    raise RuntimeError(f"MongoDB is not reachable: {last}")


async def close_client() -> None:
    global _client
    if _client is not None:
        await _client.close()
        _client = None


async def health() -> dict[str, Any]:
    try:
        await asyncio.wait_for(ping(), timeout=2.0)
        return {"ok": True}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
