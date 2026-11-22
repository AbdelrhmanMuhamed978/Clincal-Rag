"""Backend-owned authentication: register, login, refresh rotation, verification."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import get_settings
from app.core.errors import AppError, Conflict, Unauthorized
from app.core.security import (
    create_access_token,
    generate_email_token,
    generate_refresh_token,
    hash_password,
    sha256_hex,
    verify_password,
)
from app.repositories import users
from app.services import email as email_service


@dataclass
class TokenPair:
    access_token: str
    refresh_token: str
    expires_in: int


async def _issue_tokens(db: AsyncDatabase, user: dict[str, Any]) -> TokenPair:
    settings = get_settings()
    access_token, _ = create_access_token(user)
    refresh_raw, refresh_hash = generate_refresh_token()
    expires_at = datetime.now(UTC) + timedelta(days=settings.refresh_token_days)
    await users.store_refresh_token(
        db,
        user_id=str(user["_id"]),
        token_hash=refresh_hash,
        expires_at=expires_at,
    )
    return TokenPair(
        access_token=access_token,
        refresh_token=refresh_raw,
        expires_in=settings.access_token_minutes * 60,
    )


async def register(
    db: AsyncDatabase,
    *,
    email: str,
    password: str,
    display_name: str | None,
) -> tuple[dict[str, Any], TokenPair]:
    settings = get_settings()
    normalized = email.strip().lower()
    if await users.get_by_email(db, normalized):
        raise Conflict("An account with this email already exists")

    user = await users.create_user(
        db,
        email=normalized,
        password_hash=hash_password(password),
        display_name=display_name,
        email_verified=settings.auto_verify_email,
    )
    tokens = await _issue_tokens(db, user)

    if not user["emailVerified"]:
        raw_token, token_hash = generate_email_token()
        await users.store_email_token(
            db,
            user_id=str(user["_id"]),
            token_type="verify_email",
            token_hash=token_hash,
            expires_at=datetime.now(UTC) + timedelta(hours=24),
        )
        await email_service.send_verification_email(to=user["email"], token=raw_token)
    return user, tokens


async def login(db: AsyncDatabase, *, email: str, password: str) -> tuple[dict[str, Any], TokenPair]:
    user = await users.get_by_email(db, email)
    if not user or not verify_password(password, user.get("passwordHash", "")):
        raise Unauthorized("Invalid email or password")
    tokens = await _issue_tokens(db, user)
    return user, tokens


async def refresh(db: AsyncDatabase, refresh_token: str) -> tuple[dict[str, Any], TokenPair]:
    token_hash = sha256_hex(refresh_token)
    stored = await users.find_refresh_token(db, token_hash)
    if not stored:
        raise Unauthorized("Refresh token is missing, expired or revoked")
    await users.revoke_refresh_token(db, token_hash)
    user = await users.get_by_id(db, str(stored["userId"]))
    if not user:
        raise Unauthorized("User no longer exists")
    tokens = await _issue_tokens(db, user)
    return user, tokens


async def logout(db: AsyncDatabase, refresh_token: str) -> None:
    await users.revoke_refresh_token(db, sha256_hex(refresh_token))


async def verify_email(db: AsyncDatabase, token: str) -> None:
    token_hash = sha256_hex(token)
    stored = await users.find_email_token(db, token_hash, "verify_email")
    if not stored:
        raise AppError("Verification link is invalid or has expired")
    await users.consume_email_token(db, token_hash)
    await users.set_email_verified(db, str(stored["userId"]))


async def resend_verification(db: AsyncDatabase, user: dict[str, Any]) -> None:
    if user.get("emailVerified"):
        return
    raw_token, token_hash = generate_email_token()
    await users.store_email_token(
        db,
        user_id=str(user["_id"]),
        token_type="verify_email",
        token_hash=token_hash,
        expires_at=datetime.now(UTC) + timedelta(hours=24),
    )
    await email_service.send_verification_email(to=user["email"], token=raw_token)


async def forgot_password(db: AsyncDatabase, email: str) -> None:
    user = await users.get_by_email(db, email)
    if not user:
        return
    raw_token, token_hash = generate_email_token()
    await users.store_email_token(
        db,
        user_id=str(user["_id"]),
        token_type="reset_password",
        token_hash=token_hash,
        expires_at=datetime.now(UTC) + timedelta(hours=1),
    )
    await email_service.send_password_reset_email(to=user["email"], token=raw_token)


async def reset_password(db: AsyncDatabase, *, token: str, new_password: str) -> None:
    token_hash = sha256_hex(token)
    stored = await users.find_email_token(db, token_hash, "reset_password")
    if not stored:
        raise AppError("Password reset link is invalid or has expired")
    await users.consume_email_token(db, token_hash)
    user_id = str(stored["userId"])
    await users.update_password(db, user_id, hash_password(new_password))
    await users.revoke_all_refresh_tokens(db, user_id)
