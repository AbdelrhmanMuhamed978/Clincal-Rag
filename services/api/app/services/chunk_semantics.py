"""Batched, non-blocking LLM semantic summaries for evidence chunks.

Runs as a separate ARQ job after deterministic chunking has stored chunks and
set the document status to ``review``. It never rewrites chunk text and never
blocks upload or review: rate limits and provider failures only mark the
affected chunks ``semanticStatus="failed"``.

Only ``evidenceEligible=true`` non-parent chunks are processed. Requests are
keyed by ``chunkId`` and batched (``SEMANTIC_BATCH_SIZE``, default 12) so a
single request stays well under Groq's 8K tokens-per-minute cap.
"""
from __future__ import annotations

import asyncio
import json
import random
import re
from collections.abc import Awaitable, Callable
from typing import Any

from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import get_settings
from app.core.logging import get_logger
from app.repositories import content
from app.services.inference import resolve_aux_provider

log = get_logger(__name__)
Progress = Callable[[int, str], Awaitable[None]]
IsCanceled = Callable[[], Awaitable[bool]]


class SemanticCanceled(Exception):
    """Internal signal that cooperative semantic cancellation was requested."""

SEMANTIC_PROMPT = """For each numbered clinical guideline passage below (keyed by chunkId), write one short sentence (max 30 words) stating its clinical meaning: condition, drug/regimen, dose, recommendation strength when present. Also copy the population only when the passage states one (for example "adults", "children", "pregnancy", "severe disease"); otherwise use an empty string. Never invent facts and never rewrite the passage text.
Return ONLY JSON keyed by chunkId:
{{"summaries": {{"<chunkId>": {{"semantic": "...", "population": "..."}}}}}}

Passages:
{passages}
"""

_POPULATION_ALLOWED = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ,-/()+.&"
)
MAX_SEMANTIC_WORDS = 30
MAX_CHUNK_CHARS = 600
MAX_CALL_ATTEMPTS = 4
MAX_MISSING_RETRIES = 2
MAX_BACKOFF_SECONDS = 45.0
RATE_LIMIT_BASE_SECONDS = 20.0
INTER_BATCH_DELAY_SECONDS = 0.5

_TRANSIENT_HINTS = (
    "429",
    "500",
    "502",
    "503",
    "504",
    "rate limit",
    "too many requests",
    "timed out",
    "timeout",
    "unavailable",
    "connection",
    "temporar",
)
_RETRY_AFTER_RE = re.compile(
    r"(?:retry[-_ ]?after[^0-9]{0,12}|try again in\s+)(\d+(?:\.\d+)?)\s*(ms|s|sec|seconds|m|min|minutes)?",
    re.I,
)


def _clean_population(value: Any) -> str:
    text = " ".join(str(value or "").split())
    if not text or len(text) > 80 or not set(text) <= _POPULATION_ALLOWED:
        return ""
    return text


def _clean_semantic(value: Any) -> str:
    text = " ".join(str(value or "").split())
    if not text:
        return ""
    words = text.split()
    if len(words) > MAX_SEMANTIC_WORDS:
        text = " ".join(words[:MAX_SEMANTIC_WORDS])
    return text[:400]


def _extract_json(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def parse_summaries(
    raw: str, allowed_ids: set[str]
) -> dict[str, dict[str, str]]:
    """Parse keyed-by-chunkId JSON; ignore unknown IDs and invalid values."""
    data = _extract_json(raw)
    summaries = data.get("summaries")
    out: dict[str, dict[str, str]] = {}
    if isinstance(summaries, dict):
        items = list(summaries.items())
    elif isinstance(summaries, list):
        items = []
        for item in summaries:
            if isinstance(item, dict):
                cid = item.get("chunkId") or item.get("chunk_id") or item.get("id")
                if cid is not None:
                    items.append((str(cid), item))
    else:
        return out
    for raw_id, value in items:
        cid = str(raw_id)
        if cid not in allowed_ids or not isinstance(value, dict):
            continue
        semantic = _clean_semantic(value.get("semantic"))
        if not semantic:
            continue
        out[cid] = {
            "semantic": semantic,
            "population": _clean_population(value.get("population")),
        }
    return out


def _format_passages(chunks: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"[{chunk['_id']}] {str(chunk.get('text') or '')[:MAX_CHUNK_CHARS]}"
        for chunk in chunks
    )


def build_semantic_batch_prompt(chunks: list[dict[str, Any]]) -> str:
    """Render the semantic enrichment prompt for one batch (pure, no LLM call)."""
    return SEMANTIC_PROMPT.format(passages=_format_passages(chunks))


async def _sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


async def _is_canceled(is_canceled: IsCanceled | None) -> bool:
    if is_canceled is None:
        return False
    try:
        return bool(await is_canceled())
    except Exception:  # noqa: BLE001 - cancellation probe must not break job
        return False


async def _sleep_cancellable(seconds: float, is_canceled: IsCanceled | None) -> bool:
    """Sleep up to ``seconds`` seconds; return True when canceled meanwhile.

    Without a cancellation callback it delegates directly to ``_sleep`` so
    existing callers/tests keep identical timing behaviour.
    """
    if is_canceled is None:
        await _sleep(seconds)
        return False
    remaining = max(0.0, float(seconds))
    while remaining > 0:
        if await _is_canceled(is_canceled):
            return True
        step = min(remaining, 1.0)
        await _sleep(step)
        remaining -= step
    return await _is_canceled(is_canceled)


def _retry_after_seconds(message: str) -> float | None:
    match = _RETRY_AFTER_RE.search(message or "")
    if not match:
        return None
    try:
        value = max(0.0, float(match.group(1)))
    except ValueError:
        return None
    unit = (match.group(2) or "s").lower()
    if unit == "ms":
        value /= 1000.0
    elif unit in {"m", "min", "minutes"}:
        value *= 60.0
    return value


def _is_rate_limit(message: str) -> bool:
    lowered = (message or "").lower()
    return "429" in lowered or "rate limit" in lowered or "too many requests" in lowered


def _backoff_delay(attempt: int, message: str = "") -> float:
    """Retry-after when present, else exponential; capped and jittered.

    Groq's free tier is tokens-per-minute limited, so rate limits start at a
    longer delay (RATE_LIMIT_BASE_SECONDS) instead of a 1-2s retry that would
    simply hit the same minute window again.
    """
    hinted = _retry_after_seconds(message)
    if hinted is not None:
        base = hinted
    elif _is_rate_limit(message):
        base = RATE_LIMIT_BASE_SECONDS * (2**attempt)
    else:
        base = 2.0**attempt
    base = min(MAX_BACKOFF_SECONDS, max(0.0, base))
    jitter = random.uniform(0.0, min(1.0, 0.25 * max(base, 1.0)))
    return min(MAX_BACKOFF_SECONDS, base + jitter)


def _is_transient(message: str) -> bool:
    lowered = (message or "").lower()
    return any(hint in lowered for hint in _TRANSIENT_HINTS)


async def _generate_with_retry(
    inference,
    *,
    provider: str,
    model: str | None,
    prompt: str,
    max_tokens: int,
    meta: dict[str, Any],
    is_canceled: IsCanceled | None = None,
) -> str:
    last_error: Exception | None = None
    for attempt in range(MAX_CALL_ATTEMPTS):
        if await _is_canceled(is_canceled):
            raise SemanticCanceled("canceled")
        try:
            return await inference.generate(
                provider=provider,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=0.0,
                model=model if provider in {"external", "groq"} else None,
                meta=meta,
            )
        except Exception as exc:  # noqa: BLE001 - provider errors vary
            last_error = exc
            message = str(exc)
            if attempt < MAX_CALL_ATTEMPTS - 1 and _is_transient(message):
                delay = _backoff_delay(attempt, message)
                log.warning(
                    "semantic_batch_retry",
                    attempt=attempt + 1,
                    delay=round(delay, 2),
                    error=message[:200],
                )
                if await _sleep_cancellable(delay, is_canceled):
                    raise SemanticCanceled("canceled") from None
                continue
            raise
    assert last_error is not None
    raise last_error


async def _process_batch(
    inference,
    *,
    provider: str,
    model: str | None,
    batch: list[dict[str, Any]],
    meta: dict[str, Any],
    is_canceled: IsCanceled | None = None,
) -> tuple[dict[str, dict[str, str]], str | None]:
    """Summarise a batch, retrying only missing chunkIds; never raises on errors."""
    pending = {str(chunk["_id"]): chunk for chunk in batch}
    results: dict[str, dict[str, str]] = {}
    error: str | None = None
    max_tokens = 800 if provider == "colab" else 1200
    for attempt in range(MAX_MISSING_RETRIES + 1):
        if await _is_canceled(is_canceled):
            raise SemanticCanceled("canceled")
        if not pending:
            break
        prompt = build_semantic_batch_prompt(list(pending.values()))
        try:
            raw = await _generate_with_retry(
                inference,
                provider=provider,
                model=model,
                prompt=prompt,
                max_tokens=max_tokens,
                meta=meta,
                is_canceled=is_canceled,
            )
        except SemanticCanceled:
            raise
        except Exception as exc:  # noqa: BLE001 - mark failed, never block
            error = f"{type(exc).__name__}: {str(exc)[:200]}"
            log.warning(
                "semantic_batch_failed",
                pending=len(pending),
                attempt=attempt + 1,
                error=error,
            )
            break
        parsed = parse_summaries(raw, set(pending))
        results.update(parsed)
        pending = {
            cid: chunk for cid, chunk in pending.items() if cid not in parsed
        }
        if not pending:
            error = None
            break
        error = f"missing chunkIds in LLM reply: {len(pending)}"
        if attempt < MAX_MISSING_RETRIES:
            # Retry only the IDs the model omitted.
            delay = _backoff_delay(attempt)
            if await _sleep_cancellable(delay, is_canceled):
                raise SemanticCanceled("canceled")
    return results, error


async def enrich_document(
    db: AsyncDatabase,
    *,
    document: dict[str, Any],
    inference,
    progress: Progress | None = None,
    provider_override: str | None = None,
    model_override: str | None = None,
    is_canceled: IsCanceled | None = None,
) -> dict[str, Any]:
    """Fill semantic/population for eligible chunks; returns counts.

    When ``is_canceled`` reports True (or the job coroutine is cancelled), stops
    promptly between batches / during backoff sleeps and returns partial counts
    with ``canceled=True``; unfinished chunks are not marked ``failed``.
    """
    settings = get_settings()
    workspace_id = str(document["workspaceId"])
    document_id = str(document["_id"])
    try:
        batch_size = int(getattr(settings, "semantic_batch_size", 12) or 12)
    except (TypeError, ValueError):
        batch_size = 12
    batch_size = max(1, min(batch_size, 20))

    chunks = await content.semantic_eligible_chunks(
        db, workspace_id, document_id
    )
    targets = [
        chunk
        for chunk in chunks
        if chunk.get("unitType") != "parent"
        and chunk.get("evidenceEligible") is True
        and chunk.get("status") not in {"deleted", "rejected"}
        and chunk.get("semanticStatus") != "done"
    ]
    summary: dict[str, Any] = {
        "total": len(targets),
        "done": 0,
        "failed": 0,
        "batches": 0,
        "skipped": len(chunks) - len(targets),
        "canceled": False,
    }
    if not targets:
        return summary

    if provider_override:
        provider, model = provider_override, model_override
    else:
        provider, model = await resolve_aux_provider(
            db, workspace_id, inference
        )
    if not provider:
        if await _is_canceled(is_canceled):
            summary["canceled"] = True
            return summary
        for chunk in targets:
            await content.update_chunk_semantics(
                db,
                workspace_id=workspace_id,
                chunk_id=str(chunk["_id"]),
                status="failed",
                error="no auxiliary provider available",
            )
        summary["failed"] = len(targets)
        return summary

    for chunk in targets:
        if await _is_canceled(is_canceled):
            summary["canceled"] = True
            return summary
        if chunk.get("semanticStatus") != "pending":
            await content.update_chunk_semantics(
                db,
                workspace_id=workspace_id,
                chunk_id=str(chunk["_id"]),
                status="pending",
            )

    meta: dict[str, Any] = {}
    for start in range(0, len(targets), batch_size):
        if await _is_canceled(is_canceled):
            summary["canceled"] = True
            break
        batch = targets[start : start + batch_size]
        try:
            results, error = await _process_batch(
                inference,
                provider=provider,
                model=model,
                batch=batch,
                meta=meta,
                is_canceled=is_canceled,
            )
        except SemanticCanceled:
            summary["canceled"] = True
            break
        for chunk in batch:
            cid = str(chunk["_id"])
            item = results.get(cid)
            if item:
                await content.update_chunk_semantics(
                    db,
                    workspace_id=workspace_id,
                    chunk_id=cid,
                    semantic=item["semantic"],
                    population=item.get("population") or None,
                    status="done",
                )
                summary["done"] += 1
            else:
                await content.update_chunk_semantics(
                    db,
                    workspace_id=workspace_id,
                    chunk_id=cid,
                    status="failed",
                    error=error or "missing from LLM reply",
                )
                summary["failed"] += 1
        summary["batches"] += 1
        processed = min(start + len(batch), len(targets))
        if progress:
            await progress(
                10 + int(processed / len(targets) * 85),
                f"Semantic enrichment {processed}/{len(targets)}",
            )
        if processed < len(targets):
            if await _sleep_cancellable(INTER_BATCH_DELAY_SECONDS, is_canceled):
                summary["canceled"] = True
                break
    log.info(
        "semantic_enrichment_canceled" if summary["canceled"] else "semantic_enrichment_done",
        document_id=document_id,
        **summary,
    )
    return summary
