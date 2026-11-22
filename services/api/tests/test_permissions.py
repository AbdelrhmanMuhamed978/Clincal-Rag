import pytest

from app.core import deps
from app.core.errors import Forbidden, NotFound
from app.repositories import workspaces as workspaces_repo


@pytest.mark.asyncio
async def test_non_member_cannot_access_workspace(monkeypatch):
    async def get_workspace(db, workspace_id):
        return {"_id": workspace_id, "name": "Secret"}

    async def get_membership(db, workspace_id, user_id):
        return None

    monkeypatch.setattr(workspaces_repo, "get_workspace", get_workspace)
    monkeypatch.setattr(workspaces_repo, "get_membership", get_membership)

    with pytest.raises(NotFound):
        await deps.require_workspace_access(None, "ws-1", {"_id": "user-a"})


@pytest.mark.asyncio
async def test_viewer_cannot_perform_editor_action(monkeypatch):
    async def get_workspace(db, workspace_id):
        return {"_id": workspace_id, "name": "Shared"}

    async def get_membership(db, workspace_id, user_id):
        return {"workspaceId": workspace_id, "userId": user_id, "role": "viewer"}

    monkeypatch.setattr(workspaces_repo, "get_workspace", get_workspace)
    monkeypatch.setattr(workspaces_repo, "get_membership", get_membership)

    with pytest.raises(Forbidden):
        await deps.require_workspace_access(
            None, "ws-1", {"_id": "user-a"}, roles={"owner", "editor"}
        )


def test_role_ranking():
    assert deps.role_at_least("owner", "editor")
    assert deps.role_at_least("editor", "viewer")
    assert not deps.role_at_least("viewer", "editor")
