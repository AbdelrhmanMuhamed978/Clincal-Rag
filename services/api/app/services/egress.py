"""The single outbound boundary for text that may contain direct identifiers.

Every embedding, rerank, LLM, and web-search payload passes through this module.
Redaction happens on the way out, not at each call site, so a new feature cannot
silently skip it. Stored conversation history and run inputs remain raw by
design (see README "Security notes" and docs/safety-audit.md I10).
"""
from __future__ import annotations

from typing import Any

import httpx

from app.core.config import get_settings
from app.core.logging import get_logger
from app.rag import phi

log = get_logger(__name__)


def _redaction_enabled() -> bool:
    try:
        return bool(get_settings().phi_redaction_enabled)
    except Exception:
        # Fail closed: a broken settings object must not disable redaction.
        return True


def redact_text(text: str) -> str:
    """Return text safe to leave the trust boundary."""
    if not text or not _redaction_enabled():
        return text
    redacted, counts = phi.redact(text)
    if counts:
        log.debug("outbound_phi_redacted", counts=counts)
    return redacted


def redact_texts(texts: list[str]) -> list[str]:
    return [redact_text(text) for text in texts]


def redact_value(value: Any) -> Any:
    """Recursively redact strings in a JSON-compatible value."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {key: redact_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_value(item) for item in value)
    return value


async def _get(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> httpx.Response:
    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.get(
            url, params=redact_value(params), headers=headers
        )
        response.raise_for_status()
        return response


async def fetch_json(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> Any:
    """GET a JSON document; query parameters are redacted before the request."""
    return (await _get(url, params=params, headers=headers, timeout=timeout)).json()


async def fetch_text(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 20.0,
) -> str:
    """GET a text document; query parameters are redacted before the request."""
    return (await _get(url, params=params, headers=headers, timeout=timeout)).text
