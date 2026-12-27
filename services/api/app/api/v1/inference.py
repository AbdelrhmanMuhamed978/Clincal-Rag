"""Inference provider settings and health."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from pymongo.asynchronous.database import AsyncDatabase

from app.core.deps import ensure_verified, get_current_user, require_workspace_access
from app.db.mongo import get_db
from app.models.schemas import (
    InferenceHealthOut,
    InferenceSettingsIn,
    InferenceSettingsOut,
    ProviderHealthOut,
)
from app.services import audit
from app.services import workspaces as workspaces_service
from app.services.inference import get_inference_service

router = APIRouter(prefix="/workspaces/{workspace_id}", tags=["inference"])


@router.get("/inference/health", response_model=InferenceHealthOut)
async def inference_health(
    workspace_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> InferenceHealthOut:
    await require_workspace_access(db, workspace_id, user)
    from app.core.config import get_settings
    from app.rag import model_registry
    from app.repositories import workspaces as workspaces_repo

    settings = get_settings()
    service = get_inference_service()
    health = await service.health()
    workspace_settings = await workspaces_repo.get_settings(db, workspace_id)
    llm = (workspace_settings or {}).get("llm") or {}
    provider = llm.get("provider") or settings.llm_provider
    active_model = llm.get("model") or None

    external_models = (
        await model_registry.get_models(settings)
        if settings.external_configured
        else []
    )
    groq_models = (
        await model_registry.get_models_for(settings, "groq")
        if settings.groq_configured
        else []
    )

    external = dict(health["external"])
    external_error = model_registry.catalog_error("external")
    if not settings.external_configured:
        external.update(ok=False, configured=False, model=None, detail="Not configured")
    elif not external_models:
        external.update(
            ok=False,
            configured=True,
            model=active_model if provider == "external" else None,
            detail=external_error or "No models discovered from GET /v1/models",
        )
    elif provider == "external":
        if not active_model:
            external.update(
                ok=False, model=None, detail="No model selected for this workspace"
            )
        elif active_model not in {profile.id for profile in external_models}:
            external.update(
                ok=False,
                model=active_model,
                detail="Selected model is not in the provider's /v1/models list; refresh models",
            )
        else:
            external.update(ok=True, model=active_model, detail=None)
    else:
        external.update(
            ok=True,
            model=None,
            detail=f"Not the active provider (active: {provider})",
        )

    groq = dict(health["groq"])
    groq_error = model_registry.catalog_error("groq")
    if not settings.groq_configured:
        groq.update(ok=False, configured=False, model=None, detail="Not configured")
    elif not groq_models:
        groq.update(
            ok=False,
            configured=True,
            model=active_model if provider == "groq" else None,
            detail=groq_error or "No models discovered from GET /v1/models",
        )
    elif provider == "groq":
        if not active_model:
            groq.update(
                ok=False, model=None, detail="No model selected for this workspace"
            )
        elif active_model not in {profile.id for profile in groq_models}:
            groq.update(
                ok=False,
                model=active_model,
                detail="Selected model is not in the provider's /v1/models list; refresh models",
            )
        else:
            groq.update(ok=True, model=active_model, detail=None)
    else:
        groq.update(
            ok=True,
            model=None,
            detail=f"Not the active provider (active: {provider})",
        )

    return InferenceHealthOut(
        colab=ProviderHealthOut(**health["colab"]),
        external=ProviderHealthOut(**external),
        groq=ProviderHealthOut(**groq),
    )


@router.get("/settings/inference", response_model=InferenceSettingsOut)
async def get_settings_route(
    workspace_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> InferenceSettingsOut:
    await require_workspace_access(db, workspace_id, user)
    settings = await workspaces_service.get_inference_settings(db, workspace_id)
    return InferenceSettingsOut(**settings)


@router.patch("/settings/inference", response_model=InferenceSettingsOut)
async def update_settings_route(
    workspace_id: str,
    body: InferenceSettingsIn,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> InferenceSettingsOut:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    settings = await workspaces_service.update_inference_settings(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        provider=body.provider,
        model=body.model,
    )
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="inference.settings_updated",
        entity="workspace",
        entity_id=workspace_id,
        details={"provider": body.provider, "model": body.model},
    )
    return InferenceSettingsOut(**settings)
