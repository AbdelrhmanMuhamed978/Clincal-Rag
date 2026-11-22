"""Health endpoint (Mongo + Redis; inference health is workspace-scoped)."""
from __future__ import annotations

import asyncio

import redis.asyncio as redis
from fastapi import APIRouter

from app.core.config import get_settings
from app.db import mongo
from app.models.schemas import HealthOut

router = APIRouter(tags=["health"])


async def _redis_ok() -> bool:
    settings = get_settings()
    client = redis.from_url(settings.redis_url)
    try:
        await asyncio.wait_for(client.ping(), timeout=2.0)
        return True
    except Exception:
        return False
    finally:
        await client.aclose()


@router.get("/health", response_model=HealthOut)
async def health() -> HealthOut:
    mongo_health = await mongo.health()
    redis_ok = await _redis_ok()
    settings = get_settings()
    return HealthOut(
        status="ok" if mongo_health.get("ok") and redis_ok else "degraded",
        mongo=bool(mongo_health.get("ok")),
        redis=redis_ok,
        version=settings.version,
    )
