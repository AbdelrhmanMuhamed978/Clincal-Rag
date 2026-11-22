"""FastAPI dependencies: database, current user, workspace access and roles."""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from fastapi import Depends, Request
from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import get_settings
from app.core.errors import Forbidden, NotFound, Unauthorized
from app.core.security import decode_access_token
from app.db.mongo import get_db
from app.repositories import users as users_repo
from app.repositories import workspaces as workspaces_repo

ROLE_RANK = {"viewer": 1, "editor": 2, "owner": 3}


def _bearer_token(request: Request) -> str | None:
    header = request.headers.get("Authorization", "")
    if header.lower().startswith("bearer "):
        return header[7:].strip()
    return None


async def get_current_user(
    request: Request,
    db: AsyncDatabase = Depends(get_db),
) -> dict[str, Any]:
    token = _bearer_token(request)
    if not token:
        raise Unauthorized("Authentication required")
    try:
        payload = decode_access_token(token)
    except Exception as exc:
        raise Unauthorized("Invalid or expired access token") from exc
    user = await users_repo.get_by_id(db, str(payload.get("sub")))
    if not user:
        raise Unauthorized("User no longer exists")
    return user


def ensure_verified(user: dict[str, Any]) -> None:
    settings = get_settings()
    if settings.require_email_verification and not user.get("emailVerified"):
        raise Forbidden("Verify your email address before performing this action")


def role_at_least(role: str, minimum: str) -> bool:
    return ROLE_RANK.get(role, 0) >= ROLE_RANK.get(minimum, 99)


async def require_workspace_access(
    db: AsyncDatabase,
    workspace_id: str,
    user: dict[str, Any],
    *,
    roles: Iterable[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    workspace = await workspaces_repo.get_workspace(db, workspace_id)
    if not workspace:
        raise NotFound("Workspace not found")
    membership = await workspaces_repo.get_membership(db, workspace_id, str(user["_id"]))
    if not membership:
        # Deliberately 404 rather than 403 to avoid leaking workspace existence.
        raise NotFound("Workspace not found")
    if roles is not None and membership.get("role") not in set(roles):
        raise Forbidden("You do not have permission to perform this action")
    return workspace, membership
