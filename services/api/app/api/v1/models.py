"""Available generation models and their reasoning capabilities."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import get_settings
from app.core.deps import get_current_user, require_workspace_access
from app.db.mongo import get_db
from app.rag.model_registry import (
    COLAB_MODEL_ID,
    SPEED_PROFILES,
    colab_profile,
    get_models,
    get_models_for,
)
from app.repositories import workspaces as workspaces_repo
from app.services.inference import get_inference_service

router = APIRouter(prefix="/workspaces/{workspace_id}/models", tags=["models"])


@router.get("")
async def list_models(
    workspace_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> dict:
    await require_workspace_access(db, workspace_id, user)
    settings = get_settings()
    workspace_settings = await workspaces_repo.get_settings(db, workspace_id)
    llm = (workspace_settings or {}).get("llm") or {}
    provider = llm.get("provider") or settings.llm_provider
    colab_health = await get_inference_service().colab.health()
    colab = colab_profile(
        settings, context_window=colab_health.get("contextWindow")
    )
    if colab_health.get("model"):
        colab = colab.model_copy(update={"name": colab_health["model"]})
    external = await get_models(settings)
    groq = await get_models_for(settings, "groq") if settings.groq_configured else []
    models = [colab, *external, *groq]
    if provider == "external" and external:
        default_model = external[0].id
    elif provider == "groq" and groq:
        default_model = groq[0].id
    else:
        default_model = COLAB_MODEL_ID
    return {
        "models": [profile.model_dump() for profile in models],
        "speeds": [speed.model_dump() for speed in SPEED_PROFILES.values()],
        "defaultModel": default_model,
        "provider": provider,
        "externalConfigured": settings.external_configured,
        "groqConfigured": settings.groq_configured,
        "colabHealth": colab_health,
    }
