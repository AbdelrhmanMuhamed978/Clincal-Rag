"""Deterministic rule CRUD. Rules are consumed by the RAG pipeline."""
from __future__ import annotations

import re

from fastapi import APIRouter, Depends
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import DuplicateKeyError

from app.api.v1.serializers import rule_out
from app.core.deps import ensure_verified, get_current_user, require_workspace_access
from app.core.errors import Conflict, NotFound
from app.db.mongo import get_db
from app.models.schemas import MessageOut, RuleIn, RuleOut, RuleUpdate
from app.repositories import content
from app.services import audit

router = APIRouter(prefix="/workspaces/{workspace_id}/rules", tags=["rules"])


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")[:64] or "rule"


@router.get("", response_model=list[RuleOut])
async def list_rules(
    workspace_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> list[RuleOut]:
    await require_workspace_access(db, workspace_id, user)
    rules = await content.list_rules(db, workspace_id)
    return [RuleOut(**rule_out(rule)) for rule in rules]


@router.post("", response_model=RuleOut, status_code=201)
async def create_rule(
    workspace_id: str,
    body: RuleIn,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> RuleOut:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    payload = body.model_dump()
    payload["ruleId"] = body.ruleId or _slug(body.title)
    try:
        rule = await content.create_rule(db, workspace_id, payload)
    except DuplicateKeyError as exc:
        raise Conflict("A rule with this ruleId already exists") from exc
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="rule.created",
        entity="rule",
        entity_id=str(rule["_id"]),
    )
    return RuleOut(**rule_out(rule))


@router.patch("/{rule_id}", response_model=RuleOut)
async def update_rule(
    workspace_id: str,
    rule_id: str,
    body: RuleUpdate,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> RuleOut:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    fields = body.model_dump(exclude_unset=True)
    await content.update_rule(db, workspace_id, rule_id, fields)
    rule = await db.rules.find_one({"_id": rule_id, "workspaceId": workspace_id})
    if not rule:
        raise NotFound("Rule not found")
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="rule.updated",
        entity="rule",
        entity_id=rule_id,
    )
    return RuleOut(**rule_out(rule))


@router.delete("/{rule_id}", response_model=MessageOut)
async def delete_rule(
    workspace_id: str,
    rule_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> MessageOut:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    await content.delete_rule(db, workspace_id, rule_id)
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="rule.deleted",
        entity="rule",
        entity_id=rule_id,
    )
    return MessageOut(message="Rule deleted")
