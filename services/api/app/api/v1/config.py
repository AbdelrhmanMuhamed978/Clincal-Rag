"""Prompt/retrieval configuration versions: draft -> publish -> archive."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from pymongo.asynchronous.database import AsyncDatabase

from app.api.v1.serializers import config_out
from app.core.deps import ensure_verified, get_current_user, require_workspace_access
from app.core.errors import NotFound
from app.db.mongo import get_db
from app.models.schemas import ConfigDraftIn, ConfigOut, ConfigPublishIn
from app.repositories import content
from app.services import audit
from app.services.workspaces import default_config

router = APIRouter(prefix="/workspaces/{workspace_id}/config", tags=["config"])


@router.get("/published", response_model=ConfigOut)
async def get_published(
    workspace_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> ConfigOut:
    await require_workspace_access(db, workspace_id, user)
    config = await content.get_published_config(db, workspace_id)
    if not config:
        config = await content.ensure_default_config(
            db, workspace_id, default_config(), str(user["_id"])
        )
    return ConfigOut(**config_out(config))


@router.get("", response_model=list[ConfigOut])
async def list_configs(
    workspace_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> list[ConfigOut]:
    await require_workspace_access(db, workspace_id, user)
    configs = await content.list_configs(db, workspace_id)
    return [ConfigOut(**config_out(c)) for c in configs]


@router.post("/draft", response_model=ConfigOut, status_code=201)
async def create_draft(
    workspace_id: str,
    body: ConfigDraftIn,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> ConfigOut:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    config = await content.create_config_draft(
        db, workspace_id, body.config, str(user["_id"])
    )
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="config.drafted",
        entity="config",
        entity_id=str(config["_id"]),
        details={"version": config.get("version")},
    )
    return ConfigOut(**config_out(config))


@router.post("/{config_id}/publish", response_model=ConfigOut)
async def publish_config(
    workspace_id: str,
    config_id: str,
    body: ConfigPublishIn | None = None,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> ConfigOut:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    published = await content.publish_config(
        db,
        workspace_id,
        config_id,
        expected_published_id=body.expectedPublishedId if body else None,
    )
    if not published:
        raise NotFound("Config version not found")
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="config.published",
        entity="config",
        entity_id=config_id,
        details={"version": published.get("version")},
    )
    return ConfigOut(**config_out(published))
