"""LLM-assisted document metadata, scope and non-content-page profiling.

The LLM only proposes metadata (title/society/year), a short document scope
with excluded populations, excluded non-content pages and a grade-system hint.
It never controls chunk boundaries or sizes: chunking is 100% deterministic
``structure_v3`` (target 220, max 500, basic header, parent expansion off), and
the deterministic chunker remains the source of truth for all chunk text.
"""
from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, cast

import pymupdf

from app.core.logging import get_logger
from app.models.schemas import ChunkingPlan
from app.rag import rec_adapters
from app.repositories import content
from app.services.inference import InferenceError, resolve_aux_provider

log = get_logger(__name__)

# Adopted C4 deterministic chunking defaults. These are fixed in code and are
# never read from or overridden by the LLM reply.
CHUNKER_STRATEGY = "structure_v3"
CHUNK_TARGET_TOKENS = 220
CHUNK_MAX_TOKENS = 500
EMBEDDING_HEADER_CONTENT = "basic"
PARENT_EXPANSION = False

PROFILE_PROMPT = """You are a document metadata planner for a clinical guideline RAG system.
Analyse the metadata, table of contents and sampled pages (pages 1-2 include the
title block in full). Return ONLY JSON. Chunking is deterministic and fixed:
never propose chunk strategies, sizes, boundaries or overlap.

Metadata:
{metadata}

Table of contents:
{toc}

Sampled pages:
{sample}

Return exactly this shape:
{{
  "suggestedMetadata": {{
    "title": "exact guideline title from the title page",
    "society": "publisher/society",
    "year": 2025,
    "gradeSystem": "short label of the guideline grading style or empty"
  }},
  "documentScope": "short scope and explicitly excluded populations",
  "excludePages": [],
  "hasTables": true,
  "risks": ["short risk"],
  "confidence": 0.0
}}

Rules:
- Extract the exact guideline title from page 1-2 title block. Never use the
  filename, the PDF metadata if it is empty or generic, or a placeholder such
  as "Topic" or "Untitled".
- year is the publication year printed on the title page/citation line.
- documentScope is one short sentence stating the target population/setting and
  any explicitly excluded populations, e.g. "Adults with HAP/VAP; not intended
  for immunosuppressed patients".
- excludePages lists only non-clinical pages (front matter, TOC, references)
  that contain no clinical recommendations; use page numbers from the sample.
- gradeSystem is a short label of the guideline's recommendation grading style
  (known styles: idsa "(A-II)", kdigo "(1A)", ssc "strong/weak ... certainty",
  esc "Class I, Level A"; other styles such as nice, grade, who or a custom
  label are allowed; use "" if ungraded/unknown). Built-in adapters are only a
  hint; unknown labels are kept as metadata and verified/ignored at chunk time.
- Never rewrite source text. Return JSON only, no markdown fences or prose.
"""


class _ProfileParseError(ValueError):
    """The provider replied, but the reply was not a usable profile."""


_RETRY_AFTER_RE = re.compile(
    r"(?:retry[-_ ]?after[^0-9]{0,12}|try again in\s+)(\d+(?:\.\d+)?)\s*(ms|s|sec|seconds|m|min|minutes)?",
    re.I,
)
MAX_RATE_LIMIT_RETRIES = 3


async def _sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


def _rate_limit_delay(message: str, attempt: int) -> float:
    match = _RETRY_AFTER_RE.search(message or "")
    if match:
        value = float(match.group(1))
        unit = (match.group(2) or "s").lower()
        if unit == "ms":
            value /= 1000.0
        elif unit in {"m", "min", "minutes"}:
            value *= 60.0
        # Small buffer so the provider's per-minute window has reset.
        return min(45.0, max(2.0, value + 0.5))
    return min(30.0, 8.0 * (2**attempt))


def _is_rate_limit_error(message: str) -> bool:
    lowered = (message or "").lower()
    return "429" in lowered or "rate limit" in lowered or "too many requests" in lowered


def build_profile_prompt(
    metadata: dict[str, Any], sample: list[dict[str, Any]]
) -> str:
    """Render the document-profile prompt from deterministic metadata + sampled pages."""
    metadata_for_prompt = {
        key: value for key, value in metadata.items() if key != "toc"
    }
    return PROFILE_PROMPT.format(
        metadata=json.dumps(metadata_for_prompt, ensure_ascii=False),
        toc=json.dumps(metadata.get("toc") or [], ensure_ascii=False),
        sample=json.dumps(sample, ensure_ascii=False),
    )


async def _generate_profile_call(
    inference,
    *,
    provider: str,
    prompt: str,
    max_tokens: int,
    model: str | None,
    meta: dict[str, Any],
) -> str:
    """Call the profiler LLM, retrying transient 429 TPM windows briefly.

    Groq free tier enforces 8K tokens/minute shared across concurrent requests;
    back-to-back profile jobs collide for a few seconds. Retrying only 429s keeps
    genuine outages and non-transient errors on the fast non-blocking fallback.
    """
    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        try:
            return await inference.generate(
                provider=provider,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=0.0,
                model=model,
                meta=meta,
            )
        except InferenceError as exc:
            if attempt < MAX_RATE_LIMIT_RETRIES and _is_rate_limit_error(str(exc)):
                delay = _rate_limit_delay(str(exc), attempt)
                log.warning(
                    "document_profile_rate_limit_retry",
                    attempt=attempt + 1,
                    delay=round(delay, 2),
                )
                await _sleep(delay)
                continue
            raise
    raise AssertionError("unreachable")


@dataclass(frozen=True)
class ParsedProfile:
    plan: ChunkingPlan
    suggested: dict[str, Any]
    risks: list[str]
    confidence: float | None
    scope: str
    layout: str
    has_tables: bool | None


def _extract_json(raw: str) -> dict[str, Any]:
    """Strictly parse one JSON object (optionally wrapped in a single code fence)."""
    text = (raw or "").strip()
    if text.startswith("```"):
        match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S | re.I)
        if not match:
            raise _ProfileParseError("LLM reply had an unterminated code fence")
        text = match.group(1).strip()
    if not text.startswith("{"):
        raise _ProfileParseError("LLM reply did not contain a JSON object")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise _ProfileParseError(f"LLM reply was not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise _ProfileParseError("LLM reply JSON was not an object")
    return data


def _clean_scope(value: Any) -> str:
    text = " ".join(str(value or "").split())
    return text[:400]


_PLACEHOLDER_TITLES = {"", "topic", "untitled", "document", "pdf", "unknown", "none"}


def _clean_title(value: Any) -> str:
    text = " ".join(str(value or "").split())
    if text.lower() in _PLACEHOLDER_TITLES:
        return ""
    if text.lower().endswith(".pdf"):
        return ""
    return text[:500]


def _clean_grade_system(value: Any) -> str:
    raw = " ".join(str(value or "").split())[:80]
    if raw.lower() in {"", "unknown", "none", "ungraded", "not graded"}:
        return ""
    known = rec_adapters.normalize_adapter_name(raw)
    return known or raw


def _clean_suggestions(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    cleaned: dict[str, Any] = {}
    for key in ("title", "society", "year"):
        item = value.get(key)
        if item in (None, ""):
            continue
        if key == "title":
            title = _clean_title(item)
            if title:
                cleaned["title"] = title
            continue
        if key == "year":
            if not isinstance(item, (int, float, str)):
                continue
            try:
                item = int(item)
            except (TypeError, ValueError):
                continue
            if not 1900 <= item <= 2200:
                continue
        cleaned[key] = str(item)[:200] if key != "year" else item
    return cleaned


def _clean_layout(value: Any) -> str:
    text = str(value or "").strip().lower()
    return text if text in {"single-column", "two-column", "mixed"} else ""


CHUNKER_METHODS = frozenset(
    {"structure_v3", "whole_page", "related_pages", "tokenizer"}
)


def _coerce_plan(
    value: Any,
    page_count: int,
    *,
    page_by_page: bool = False,
    chunker_strategy: str | None = None,
) -> ChunkingPlan:
    """Build the fixed deterministic plan; the LLM may only pick exclusions.

    Any chunk-splitting fields in the reply (strategy, maxTokens, minTokens,
    overlapTokens, preserveTables, detectHeadings) are ignored so the LLM can
    never alter how structure_v3 cuts text. ``page_by_page`` and
    ``chunker_strategy`` are human deterministic choices passed explicitly by
    the manual profile endpoints; the LLM profile parser never sets them
    (defaults: structure_v3, pageByPage False).
    """
    data = value if isinstance(value, dict) else {}
    excluded: list[int] = []
    for page in data.get("excludePages") or []:
        try:
            number = int(page)
        except (TypeError, ValueError):
            continue
        if 1 <= number <= page_count:
            excluded.append(number)
    method = str(chunker_strategy or CHUNKER_STRATEGY).strip().lower()
    if method not in CHUNKER_METHODS:
        method = CHUNKER_STRATEGY
    return ChunkingPlan(
        strategy="page_bounded",
        maxTokens=CHUNK_MAX_TOKENS,
        minTokens=80,
        overlapTokens=0,
        preserveTables=True,
        excludePages=sorted(set(excluded)),
        detectHeadings=True,
        notes=str(data.get("notes") or "")[:300],
        gradeSystem=_clean_grade_system(data.get("gradeSystem")),
        chunkerStrategy=cast(Any, method),
        targetTokens=CHUNK_TARGET_TOKENS,
        embeddingHeaderContent=cast(Any, EMBEDDING_HEADER_CONTENT),
        parentExpansion=PARENT_EXPANSION,
        pageByPage=bool(page_by_page) and method == "structure_v3",
    )


def _parse_profile(raw: str, page_count: int) -> ParsedProfile:
    data = _extract_json(raw)
    suggested_raw = data.get("suggestedMetadata")
    if suggested_raw is not None and not isinstance(suggested_raw, dict):
        raise _ProfileParseError("suggestedMetadata must be a JSON object")
    suggested_data = dict(suggested_raw or {})
    plan_data = data.get("chunkingPlan")
    if plan_data is not None and not isinstance(plan_data, dict):
        raise _ProfileParseError("chunkingPlan must be a JSON object")
    plan_data = dict(plan_data or {})
    # Accept the flat profile shape (preferred) and legacy nested chunkingPlan.
    exclude_raw = data.get("excludePages", plan_data.get("excludePages", []))
    if exclude_raw is not None and not isinstance(exclude_raw, list):
        raise _ProfileParseError("excludePages must be a JSON list")
    grade_raw = (
        suggested_data.get("gradeSystem")
        or data.get("gradeSystem")
        or plan_data.get("gradeSystem")
    )
    notes = str(data.get("notes") or plan_data.get("notes") or "")[:300]
    plan = _coerce_plan(
        {
            "excludePages": exclude_raw or [],
            "gradeSystem": grade_raw,
            "notes": notes,
        },
        page_count,
    )
    suggested = _clean_suggestions(suggested_data)
    raw_risks = data.get("risks")
    if raw_risks is not None and not isinstance(raw_risks, list):
        raise _ProfileParseError("risks must be a JSON list")
    risks = (
        [str(risk)[:300] for risk in (raw_risks or [])[:12]]
        if isinstance(raw_risks, list)
        else []
    )
    confidence: float | None = None
    if data.get("confidence") is not None:
        try:
            confidence = max(0.0, min(1.0, float(data["confidence"])))
        except (TypeError, ValueError):
            confidence = None
    has_tables = data.get("hasTables")
    if not isinstance(has_tables, bool):
        has_tables = None
    return ParsedProfile(
        plan=plan,
        suggested=suggested,
        risks=risks,
        confidence=confidence,
        scope=_clean_scope(data.get("documentScope")),
        layout=_clean_layout(data.get("layout")),
        has_tables=has_tables,
    )


def _sample_pages(
    pdf: pymupdf.Document, toc: list[list[Any]], page_count: int
) -> list[dict[str, Any]]:
    candidates: set[int] = {1, 2, 3, 4, page_count - 1, page_count}
    for entry in toc:
        try:
            page = int(entry[2])
        except (IndexError, TypeError, ValueError):
            continue
        if 1 <= page <= page_count:
            candidates.add(page)
    for fraction in (0.25, 0.5, 0.75):
        candidates.add(max(1, min(page_count, int(page_count * fraction))))
    ordered = sorted({page for page in candidates if 1 <= page <= page_count})
    # Always keep pages 1-2 (title block) first; cap the rest to keep the
    # request comfortably under small providers' tokens-per-minute limits.
    pages = list(dict.fromkeys([1, 2, *ordered]))[:6]
    pages = [page for page in pages if 1 <= page <= page_count]
    sampled: list[dict[str, Any]] = []
    for page_number in pages:
        page = pdf.load_page(page_number - 1)
        text = (page.get_text("text") or "").strip()
        title_block = page_number <= 2
        sampled.append(
            {
                "page": page_number,
                "titleBlock": title_block,
                "text": text[:4000 if title_block else 900],
                "empty": not bool(text),
            }
        )
    return sampled


def _layout(pdf: pymupdf.Document, sample: list[dict[str, Any]]) -> str:
    two_column_pages = 0
    for item in sample:
        page = pdf.load_page(int(item["page"]) - 1)
        blocks = page.get_text("blocks")
        if len(blocks) < 4:
            continue
        midpoint = page.rect.width / 2
        left = sum(1 for block in blocks if block[2] <= midpoint + 20)
        right = sum(1 for block in blocks if block[0] >= midpoint - 20)
        if left >= 2 and right >= 2:
            two_column_pages += 1
    if two_column_pages >= max(1, len(sample) // 2):
        return "two-column"
    if two_column_pages:
        return "mixed"
    return "single-column"


def _metadata(
    pdf: pymupdf.Document,
    pages: list[dict[str, Any]],
    sample: list[dict[str, Any]],
    toc: list[list[Any]],
    page_count: int,
) -> dict[str, Any]:
    raw = pdf.metadata or {}
    text_pages = {int(page["page"]) for page in pages}
    empty_pages = [
        page for page in range(1, page_count + 1) if page not in text_pages
    ][:40]
    has_tables = any(
        "|" in (item.get("text") or "")
        or "\t" in (item.get("text") or "")
        for item in sample
    )
    return {
        "title": raw.get("title") or "",
        "author": raw.get("author") or "",
        "subject": raw.get("subject") or "",
        "creator": raw.get("creator") or "",
        "pageCount": page_count,
        "textPageCount": len(pages),
        "emptyPages": empty_pages,
        "layout": _layout(pdf, sample),
        "hasTables": has_tables,
        "tocEntries": len(toc),
        "toc": [
            {"level": entry[0], "title": entry[1], "page": entry[2]}
            for entry in toc[:60]
        ],
    }


def _fallback_plan() -> ChunkingPlan:
    """Deterministic fallback matching the adopted structure_v3 defaults."""
    return ChunkingPlan(
        strategy="page_bounded",
        maxTokens=CHUNK_MAX_TOKENS,
        minTokens=80,
        overlapTokens=0,
        preserveTables=True,
        excludePages=[],
        detectHeadings=True,
        notes="Deterministic fallback; structure_v3 defaults (no LLM profile).",
        gradeSystem="",
        chunkerStrategy=cast(Any, CHUNKER_STRATEGY),
        targetTokens=CHUNK_TARGET_TOKENS,
        embeddingHeaderContent=cast(Any, EMBEDDING_HEADER_CONTENT),
        parentExpansion=PARENT_EXPANSION,
        pageByPage=False,
    )


async def profile_document(
    db,
    *,
    document: dict[str, Any],
    pdf: pymupdf.Document,
    pages: list[dict[str, Any]],
    inference,
) -> dict[str, Any]:
    page_count = pdf.page_count
    toc = pdf.get_toc(simple=True) or []
    sample = _sample_pages(pdf, toc, page_count)
    metadata = _metadata(pdf, pages, sample, toc, page_count)
    prior = document.get("documentProfile") or {}
    prior_llm = (
        prior
        if prior.get("planSource") == "llm" and isinstance(prior.get("plan"), dict)
        else None
    )
    provider, model = await resolve_aux_provider(
        db, str(document["workspaceId"]), inference
    )
    llm_meta: dict[str, Any] = {}
    suggested: dict[str, Any] = {}
    risks: list[str] = []
    confidence: float | None = None
    scope = ""
    llm_layout = ""
    llm_has_tables: bool | None = None
    plan = _fallback_plan()
    source = "fallback"
    error: str | None = None

    if provider:
        prompt = build_profile_prompt(metadata, sample)
        max_profile_tokens = 1800 if provider in {"groq", "colab", "external"} else 5000
        for attempt in range(2):
            try:
                raw = await _generate_profile_call(
                    inference,
                    provider=provider,
                    prompt=(
                        prompt
                        if attempt == 0
                        else prompt
                        + "\n\nYour previous reply could not be parsed. "
                        "Return only the JSON object, with no markdown fences or prose."
                    ),
                    max_tokens=max_profile_tokens,
                    model=model if provider in {"external", "groq"} else None,
                    meta=llm_meta,
                )
                parsed = _parse_profile(raw, page_count)
                plan = parsed.plan
                suggested = parsed.suggested
                risks = parsed.risks
                confidence = parsed.confidence
                scope = parsed.scope
                llm_layout = parsed.layout
                llm_has_tables = parsed.has_tables
                source = "llm"
                error = None
                break
            except _ProfileParseError as exc:
                error = str(exc)
                log.warning(
                    "document_profile_reply_rejected",
                    document_id=document["_id"],
                    attempt=attempt,
                    error=error,
                    provider=provider,
                )
                plan = _fallback_plan()
                source = "fallback"
                if attempt == 0:
                    continue
            except InferenceError as exc:
                error = str(exc)
                log.warning(
                    "document_profile_inference_failed",
                    document_id=document["_id"],
                    provider=provider,
                    error=error,
                )
                if prior_llm is not None:
                    await content.mark_profile_stale(
                        db,
                        workspace_id=str(document["workspaceId"]),
                        document_id=document["_id"],
                        error=error,
                    )
                    log.warning(
                        "document_profile_retained",
                        document_id=document["_id"],
                        model=prior_llm.get("model"),
                    )
                    return {
                        **prior_llm,
                        "documentId": document["_id"],
                        "profileStale": True,
                        "profileError": error[:500],
                    }
                plan = _fallback_plan()
                source = "fallback"
                break
            except Exception as exc:  # unexpected: never break ingestion
                error = str(exc)
                log.exception(
                    "document_profile_failed",
                    document_id=document["_id"],
                    provider=provider,
                )
                plan = _fallback_plan()
                source = "fallback"
                break

    if not suggested:
        fallback_title = _clean_title(metadata.get("title"))
        suggested = {"title": fallback_title} if fallback_title else {}
    if metadata["emptyPages"]:
        risks.append(
            "Some pages have no extractable text; OCR may be required: "
            + ", ".join(str(page) for page in metadata["emptyPages"][:10])
        )
    if error:
        risks.append(f"LLM profiler fallback: {error[:200]}")

    profile = {
        "documentId": document["_id"],
        "metadata": {**metadata, "suggested": suggested},
        "samplePages": [item["page"] for item in sample],
        "plan": plan.model_dump(),
        "planSource": source,
        "planError": error,
        "llmProvider": llm_meta.get("provider"),
        "model": model if source == "llm" else None,
        "confidence": confidence,
        "risks": risks,
        "documentScope": scope,
        "layout": llm_layout or metadata["layout"],
        "hasTables": (
            llm_has_tables
            if llm_has_tables is not None
            else metadata["hasTables"]
        ),
        "llmMeta": llm_meta,
        "profileStale": False,
        "profileError": None,
        "createdAt": datetime.now(UTC),
    }
    await content.set_document_profile(
        db,
        workspace_id=str(document["workspaceId"]),
        document_id=document["_id"],
        profile=profile,
        plan=plan.model_dump(),
        source=source,
    )
    return profile
