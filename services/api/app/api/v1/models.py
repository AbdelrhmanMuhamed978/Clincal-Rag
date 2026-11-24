"""Available generation models and their reasoning capabilities."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import get_settings
from app.core.deps import get_current_user, require_workspace_access
from app.db.mongo import get_db
from app.rag.model_registry import SPEED_PROFILES, get_models

router = APIRouter(prefix="/workspaces/{workspace_id}/models", tags=["models"])


@router.get("")
async def list_models(
    workspace_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> dict:
    await require_workspace_access(db, workspace_id, user)
    settings = get_settings()
    profiles = await get_models(settings)
    return {
        "models": [profile.model_dump() for profile in profiles],
        "speeds": [speed.model_dump() for speed in SPEED_PROFILES.values()],
        "defaultModel": profiles[0].id if profiles else settings.external_llm_model,
        "externalConfigured": settings.external_configured,
    }
