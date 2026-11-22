from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any


def new_id() -> str:
    return uuid.uuid4().hex


def now() -> datetime:
    return datetime.now(UTC)


def to_public(doc: dict[str, Any] | None, *, drop: tuple[str, ...] = ()) -> dict[str, Any] | None:
    """Map Mongo `_id` to `id` and remove private fields."""
    if doc is None:
        return None
    out = dict(doc)
    out["id"] = str(out.pop("_id"))
    for field in drop:
        out.pop(field, None)
    return out


def to_public_many(
    docs: list[dict[str, Any]], *, drop: tuple[str, ...] = ()
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for doc in docs:
        mapped = to_public(doc, drop=drop)
        if mapped is not None:
            out.append(mapped)
    return out
