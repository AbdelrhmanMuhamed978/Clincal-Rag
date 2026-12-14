"""Workspace and membership routes."""
from __future__ import annotations

from fastapi import APIRouter, Depends, status
from pymongo.asynchronous.database import AsyncDatabase

from app.api.v1.serializers import workspace_out
from app.core.deps import ensure_verified, get_current_user, require_workspace_access
from app.db.mongo import get_db
from app.models.schemas import (
    MemberAdd,
    MemberOut,
    MemberUpdate,
    MessageOut,
    WorkspaceCreate,
    WorkspaceOut,
    WorkspaceUpdate,
)
from app.repositories import workspaces as workspaces_repo
from app.services import audit
from app.services import workspaces as workspaces_service

router = APIRouter(prefix="/workspaces", tags=["workspaces"])


@router.get("", response_model=list[WorkspaceOut])
async def list_workspaces(
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> list[WorkspaceOut]:
    items = await workspaces_repo.list_for_user(db, str(user["_id"]))
    return [WorkspaceOut(**workspace_out(item)) for item in items]


@router.post("", response_model=WorkspaceOut, status_code=status.HTTP_201_CREATED)
async def create_workspace(
    body: WorkspaceCreate,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> WorkspaceOut:
    ensure_verified(user)
    workspace = await workspaces_service.create_workspace(
        db, name=body.name, owner=user
    )
    await audit.log_event(
        db,
        workspace_id=str(workspace["_id"]),
        user_id=str(user["_id"]),
        action="workspace.created",
        entity="workspace",
        entity_id=str(workspace["_id"]),
    )
    payload = workspace_out(workspace)
    payload["role"] = "owner"
    return WorkspaceOut(**payload)


@router.get("/{workspace_id}", response_model=WorkspaceOut)
async def get_workspace(
    workspace_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> WorkspaceOut:
    workspace, membership = await require_workspace_access(db, workspace_id, user)
    payload = workspace_out(workspace)
    payload["role"] = membership["role"]
    return WorkspaceOut(**payload)


@router.patch("/{workspace_id}", response_model=WorkspaceOut)
async def update_workspace(
    workspace_id: str,
    body: WorkspaceUpdate,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> WorkspaceOut:
    ensure_verified(user)
    workspace, membership = await require_workspace_access(
        db, workspace_id, user, roles={"owner"}
    )
    await workspaces_repo.update_workspace(db, workspace_id, body.name)
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="workspace.updated",
        entity="workspace",
        entity_id=workspace_id,
    )
    workspace["name"] = body.name
    payload = workspace_out(workspace)
    payload["role"] = membership["role"]
    return WorkspaceOut(**payload)


@router.delete("/{workspace_id}", response_model=MessageOut)
async def delete_workspace(
    workspace_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> MessageOut:
    ensure_verified(user)
    await require_workspace_access(db, workspace_id, user, roles={"owner"})
    await workspaces_service.delete_workspace(db, workspace_id)
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="workspace.deleted",
        entity="workspace",
        entity_id=workspace_id,
    )
    return MessageOut(message="Workspace deleted")


@router.get("/{workspace_id}/members", response_model=list[MemberOut])
async def list_members(
    workspace_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> list[MemberOut]:
    await require_workspace_access(db, workspace_id, user)
    members = await workspaces_repo.list_members(db, workspace_id)
    return [MemberOut(**member) for member in members]


@router.post("/{workspace_id}/members", response_model=MemberOut, status_code=201)
async def add_member(
    workspace_id: str,
    body: MemberAdd,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> MemberOut:
    ensure_verified(user)
    await require_workspace_access(db, workspace_id, user, roles={"owner"})
    member = await workspaces_service.add_member(
        db, workspace_id=workspace_id, email=str(body.email), role=body.role
    )
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="workspace.member_added",
        entity="membership",
        entity_id=member["userId"],
        details={"role": member["role"]},
    )
    return MemberOut(**member)


@router.patch("/{workspace_id}/members/{member_user_id}", response_model=MessageOut)
async def update_member(
    workspace_id: str,
    member_user_id: str,
    body: MemberUpdate,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> MessageOut:
    ensure_verified(user)
    await require_workspace_access(db, workspace_id, user, roles={"owner"})
    await workspaces_service.update_member_role(
        db, workspace_id=workspace_id, user_id=member_user_id, role=body.role
    )
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="workspace.member_updated",
        entity="membership",
        entity_id=member_user_id,
        details={"role": body.role},
    )
    return MessageOut(message="Member role updated")


@router.delete("/{workspace_id}/members/{member_user_id}", response_model=MessageOut)
async def remove_member(
    workspace_id: str,
    member_user_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> MessageOut:
    ensure_verified(user)
    await require_workspace_access(db, workspace_id, user, roles={"owner"})
    await workspaces_service.remove_member(
        db, workspace_id=workspace_id, user_id=member_user_id
    )
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="workspace.member_removed",
        entity="membership",
        entity_id=member_user_id,
    )
    return MessageOut(message="Member removed")
