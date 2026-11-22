"""User, refresh-token and email-token persistence."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from pymongo.asynchronous.database import AsyncDatabase

from app.repositories.common import new_id, now


async def create_user(
    db: AsyncDatabase,
    *,
    email: str,
    password_hash: str,
    display_name: str | None = None,
    email_verified: bool = False,
) -> dict[str, Any]:
    user = {
        "_id": new_id(),
        "email": email.strip().lower(),
        "passwordHash": password_hash,
        "displayName": display_name or email.split("@")[0],
        "emailVerified": email_verified,
        "createdAt": now(),
        "updatedAt": now(),
    }
    await db.users.insert_one(user)
    return user


async def get_by_email(db: AsyncDatabase, email: str) -> dict[str, Any] | None:
    return await db.users.find_one({"email": email.strip().lower()})


async def get_by_id(db: AsyncDatabase, user_id: str) -> dict[str, Any] | None:
    return await db.users.find_one({"_id": user_id})


async def set_email_verified(db: AsyncDatabase, user_id: str) -> None:
    await db.users.update_one(
        {"_id": user_id},
        {"$set": {"emailVerified": True, "updatedAt": now()}},
    )


async def update_password(db: AsyncDatabase, user_id: str, password_hash: str) -> None:
    await db.users.update_one(
        {"_id": user_id},
        {"$set": {"passwordHash": password_hash, "updatedAt": now()}},
    )


async def store_refresh_token(
    db: AsyncDatabase,
    *,
    user_id: str,
    token_hash: str,
    expires_at: datetime,
) -> None:
    await db.refresh_tokens.insert_one(
        {
            "_id": new_id(),
            "userId": user_id,
            "tokenHash": token_hash,
            "expiresAt": expires_at,
            "revokedAt": None,
            "createdAt": now(),
        }
    )


async def find_refresh_token(db: AsyncDatabase, token_hash: str) -> dict[str, Any] | None:
    return await db.refresh_tokens.find_one(
        {"tokenHash": token_hash, "revokedAt": None, "expiresAt": {"$gt": now()}}
    )


async def revoke_refresh_token(db: AsyncDatabase, token_hash: str) -> None:
    await db.refresh_tokens.update_one(
        {"tokenHash": token_hash, "revokedAt": None},
        {"$set": {"revokedAt": now()}},
    )


async def revoke_all_refresh_tokens(db: AsyncDatabase, user_id: str) -> None:
    await db.refresh_tokens.update_many(
        {"userId": user_id, "revokedAt": None},
        {"$set": {"revokedAt": now()}},
    )


async def store_email_token(
    db: AsyncDatabase,
    *,
    user_id: str,
    token_type: str,
    token_hash: str,
    expires_at: datetime,
) -> None:
    await db.email_tokens.insert_one(
        {
            "_id": new_id(),
            "userId": user_id,
            "type": token_type,
            "tokenHash": token_hash,
            "expiresAt": expires_at,
            "usedAt": None,
            "createdAt": now(),
        }
    )


async def find_email_token(
    db: AsyncDatabase, token_hash: str, token_type: str
) -> dict[str, Any] | None:
    return await db.email_tokens.find_one(
        {
            "tokenHash": token_hash,
            "type": token_type,
            "usedAt": None,
            "expiresAt": {"$gt": now()},
        }
    )


async def consume_email_token(db: AsyncDatabase, token_hash: str) -> None:
    await db.email_tokens.update_one(
        {"tokenHash": token_hash, "usedAt": None},
        {"$set": {"usedAt": now()}},
    )
