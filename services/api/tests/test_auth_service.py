from datetime import UTC, datetime

import pytest

from app.core.errors import Unauthorized
from app.repositories.common import new_id
from app.services import auth


class InMemoryUsers:
    def __init__(self):
        self.users: dict[str, dict] = {}
        self.refresh: list[dict] = []
        self.email_tokens: list[dict] = []

    async def get_by_email(self, db, email):
        return next(
            (u for u in self.users.values() if u["email"] == email.strip().lower()),
            None,
        )

    async def get_by_id(self, db, user_id):
        return self.users.get(user_id)

    async def create_user(self, db, *, email, password_hash, display_name=None, email_verified=False):
        user = {
            "_id": new_id(),
            "email": email.strip().lower(),
            "passwordHash": password_hash,
            "displayName": display_name or email.split("@")[0],
            "emailVerified": email_verified,
            "createdAt": datetime.now(UTC),
            "updatedAt": datetime.now(UTC),
        }
        self.users[user["_id"]] = user
        return user

    async def store_refresh_token(self, db, *, user_id, token_hash, expires_at):
        self.refresh.append(
            {
                "userId": user_id,
                "tokenHash": token_hash,
                "expiresAt": expires_at,
                "revokedAt": None,
            }
        )

    async def find_refresh_token(self, db, token_hash):
        now = datetime.now(UTC)
        return next(
            (
                token
                for token in self.refresh
                if token["tokenHash"] == token_hash
                and token["revokedAt"] is None
                and token["expiresAt"] > now
            ),
            None,
        )

    async def revoke_refresh_token(self, db, token_hash):
        for token in self.refresh:
            if token["tokenHash"] == token_hash and token["revokedAt"] is None:
                token["revokedAt"] = datetime.now(UTC)

    async def revoke_all_refresh_tokens(self, db, user_id):
        for token in self.refresh:
            if token["userId"] == user_id and token["revokedAt"] is None:
                token["revokedAt"] = datetime.now(UTC)

    async def store_email_token(self, db, **kwargs):
        self.email_tokens.append(kwargs)

    async def find_email_token(self, db, token_hash, token_type):
        return None

    async def consume_email_token(self, db, token_hash):
        return None

    async def set_email_verified(self, db, user_id):
        self.users[user_id]["emailVerified"] = True

    async def update_password(self, db, user_id, password_hash):
        self.users[user_id]["passwordHash"] = password_hash


@pytest.mark.asyncio
async def test_register_login_refresh_rotation_and_logout(monkeypatch):
    store = InMemoryUsers()
    monkeypatch.setattr(auth, "users", store)

    user, tokens = await auth.register(
        None,
        email="Clinician@Example.com",
        password="correct horse battery staple",
        display_name="Clinician",
    )
    assert user["email"] == "clinician@example.com"
    assert user["emailVerified"] is True
    assert tokens.access_token
    assert len(store.refresh) == 1

    logged_in, login_tokens = await auth.login(
        None, email="clinician@example.com", password="correct horse battery staple"
    )
    assert logged_in["_id"] == user["_id"]
    assert len(store.refresh) == 2

    refreshed_user, refreshed_tokens = await auth.refresh(None, login_tokens.refresh_token)
    assert refreshed_user["_id"] == user["_id"]
    assert refreshed_tokens.refresh_token != login_tokens.refresh_token

    with pytest.raises(Unauthorized):
        await auth.refresh(None, login_tokens.refresh_token)

    await auth.logout(None, refreshed_tokens.refresh_token)
    with pytest.raises(Unauthorized):
        await auth.refresh(None, refreshed_tokens.refresh_token)


@pytest.mark.asyncio
async def test_wrong_password_is_rejected(monkeypatch):
    store = InMemoryUsers()
    monkeypatch.setattr(auth, "users", store)
    await auth.register(
        None,
        email="doctor@example.com",
        password="a strong password",
        display_name=None,
    )
    with pytest.raises(Unauthorized):
        await auth.login(None, email="doctor@example.com", password="wrong")
