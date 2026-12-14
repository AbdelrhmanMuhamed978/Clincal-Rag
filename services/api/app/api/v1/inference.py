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
    health = await get_inference_service().health()
    return InferenceHealthOut(
        colab=ProviderHealthOut(**health["colab"]),
        external=ProviderHealthOut(**health["external"]),
        groq=ProviderHealthOut(**health["groq"]),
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
