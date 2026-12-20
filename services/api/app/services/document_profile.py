"""LLM-assisted document profiling and chunking-plan generation.

The LLM only proposes ingestion metadata and a plan. It never writes chunk
text; the deterministic chunker remains the source of truth.
"""
from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import Any, Literal, cast

import pymupdf

from app.core.logging import get_logger
from app.models.schemas import ChunkingPlan
from app.rag import rec_adapters
from app.repositories import content
from app.services.inference import InferenceError, resolve_aux_provider

log = get_logger(__name__)

PROFILE_PROMPT = """You are a document ingestion planner for a clinical guideline RAG system.
Analyse the metadata, table of contents and sampled pages. Return ONLY JSON.

Metadata:
{metadata}

Table of contents:
{toc}

Sampled pages:
{sample}

Return exactly this shape:
{{
  "suggestedMetadata": {{"title": "", "society": "", "year": 2025}},
  "layout": "single-column|two-column|mixed",
  "hasTables": true,
  "risks": ["short risk"],
  "chunkingPlan": {{
    "strategy": "section_aware|page_bounded|table_aware",
    "maxTokens": 400,
    "minTokens": 80,
    "overlapTokens": 50,
    "preserveTables": true,
    "excludePages": [],
    "detectHeadings": true,
    "gradeSystem": "idsa|kdigo|ssc|esc|generic|unknown",
    "notes": "short note"
  }},
  "confidence": 0.0
}}

Rules:
- Never rewrite source text; you are only choosing chunk boundaries.
- Keep recommendation boxes, tables and their headings together.
- Exclude front matter only if it contains no clinical recommendations.
- Use page numbers from the supplied sample.
- gradeSystem is only a suggestion for the recommendation grading style
  (idsa: "(A-II)"; kdigo: "(1A)" / "Not Graded"; ssc: "strong/weak
  recommendation, ... certainty evidence"; esc: "Class I, Level A";
  generic: ungraded wording; unknown if unsure). It is verified against the
  document text before use.
- Return JSON only, no markdown.
"""


class _ProfileParseError(ValueError):
    """The provider replied, but the reply was not a usable plan."""


_STRATEGIES = {"page_bounded", "section_aware", "table_aware"}
_STRATEGY_ALIASES = {
    "page": "page_bounded",
    "pagebounded": "page_bounded",
    "fixed": "page_bounded",
    "section": "section_aware",
    "sectionaware": "section_aware",
    "semantic": "section_aware",
    "heading": "section_aware",
    "table": "table_aware",
    "tableaware": "table_aware",
}


def _extract_json(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise _ProfileParseError("LLM reply did not contain a JSON object")
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise _ProfileParseError(f"LLM reply was not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise _ProfileParseError("LLM reply JSON was not an object")
    return data


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(value, (int, float)):
        return bool(value)
    return default


def _as_int(value: Any, default: int, low: int, high: int) -> int:
    try:
        number = int(float(value))
    except (TypeError, ValueError):
        return default
    return max(low, min(high, number))


def _coerce_plan(value: Any, page_count: int) -> ChunkingPlan | None:
    if not isinstance(value, dict):
        return None
    strategy = (
        str(value.get("strategy") or "")
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )
    strategy = _STRATEGY_ALIASES.get(strategy, strategy)
    if strategy not in _STRATEGIES:
        strategy = "page_bounded"
    excluded: list[int] = []
    for page in value.get("excludePages") or []:
        try:
            number = int(page)
        except (TypeError, ValueError):
            continue
        if 1 <= number <= page_count:
            excluded.append(number)
    max_tokens = _as_int(value.get("maxTokens"), 400, 100, 500)
    min_tokens = _as_int(
        value.get("minTokens"), 80, 0, min(300, max_tokens)
    )
    strategy = cast(
        Literal["page_bounded", "section_aware", "table_aware"], strategy
    )
    return ChunkingPlan(
        strategy=strategy,
        maxTokens=max_tokens,
        minTokens=min_tokens,
        overlapTokens=_as_int(value.get("overlapTokens"), 0, 0, 100),
        preserveTables=_as_bool(value.get("preserveTables"), True),
        excludePages=sorted(set(excluded)),
        detectHeadings=_as_bool(value.get("detectHeadings"), True),
        notes=str(value.get("notes") or "")[:300],
        gradeSystem=rec_adapters.normalize_adapter_name(
            value.get("gradeSystem")
        )
        or "",
    )


def _parse_profile(
    raw: str, page_count: int
) -> tuple[ChunkingPlan, dict[str, Any], list[str], float | None]:
    data = _extract_json(raw)
    plan_data = data.get("chunkingPlan")
    if not isinstance(plan_data, dict):
        plan_data = {
            key: data[key]
            for key in (
                "strategy",
                "maxTokens",
                "minTokens",
                "overlapTokens",
                "preserveTables",
                "excludePages",
                "detectHeadings",
                "gradeSystem",
                "notes",
            )
            if key in data
        }
    plan = _coerce_plan(plan_data, page_count)
    if plan is None:
        raise _ProfileParseError("LLM reply had no chunkingPlan object")
    suggested = _clean_suggestions(data.get("suggestedMetadata"))
    raw_risks = data.get("risks")
    risks = (
        [str(risk)[:300] for risk in raw_risks[:12]]
        if isinstance(raw_risks, list)
        else []
    )
    confidence: float | None = None
    if data.get("confidence") is not None:
        try:
            confidence = max(0.0, min(1.0, float(data["confidence"])))
        except (TypeError, ValueError):
            confidence = None
    return plan, suggested, risks, confidence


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
    pages = sorted({page for page in candidates if 1 <= page <= page_count})[:10]
    sampled: list[dict[str, Any]] = []
    for page_number in pages:
        page = pdf.load_page(page_number - 1)
        text = (page.get_text("text") or "").strip()
        sampled.append(
            {
                "page": page_number,
                "text": text[:1600],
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
    return ChunkingPlan(
        strategy="page_bounded",
        maxTokens=400,
        minTokens=80,
        overlapTokens=50,
        preserveTables=True,
        excludePages=[],
        detectHeadings=True,
        notes="Deterministic fallback; no LLM profile available.",
    )


def _clean_suggestions(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    cleaned: dict[str, Any] = {}
    for key in ("title", "society", "year"):
        item = value.get(key)
        if item in (None, ""):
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
    plan = _fallback_plan()
    source = "fallback"
    error: str | None = None

    if provider:
        prompt = PROFILE_PROMPT.format(
            metadata=json.dumps(metadata, ensure_ascii=False),
            toc=json.dumps(metadata["toc"], ensure_ascii=False),
            sample=json.dumps(sample, ensure_ascii=False),
        )
        for attempt in range(2):
            try:
                raw = await inference.generate(
                    provider=provider,
                    prompt=(
                        prompt
                        if attempt == 0
                        else prompt
                        + "\n\nYour previous reply could not be parsed. "
                        "Return only the JSON object, with no markdown fences or prose."
                    ),
                    max_tokens=2400 if provider == "colab" else 10000,
                    temperature=0.0,
                    model=model if provider in {"external", "groq"} else None,
                    meta=llm_meta,
                )
                plan, suggested, risks, confidence = _parse_profile(
                    raw, page_count
                )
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
        suggested = {
            key: metadata[key]
            for key in ("title",)
            if metadata.get(key)
        }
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
