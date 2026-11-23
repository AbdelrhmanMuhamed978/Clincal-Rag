"""LLM-assisted document profiling and chunking-plan generation.

The LLM only proposes ingestion metadata and a plan. It never writes chunk
text; the deterministic chunker remains the source of truth.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import pymupdf
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.schemas import ChunkingPlan
from app.repositories import content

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
    "overlapTokens": 0,
    "preserveTables": true,
    "excludePages": [],
    "detectHeadings": true,
    "notes": "short note"
  }},
  "confidence": 0.0
}}

Rules:
- Never rewrite source text; you are only choosing chunk boundaries.
- Keep recommendation boxes, tables and their headings together.
- Exclude front matter only if it contains no clinical recommendations.
- Use page numbers from the supplied sample.
- Return JSON only, no markdown.
"""


class _LLMProfile(BaseModel):
    suggestedMetadata: dict[str, Any] = Field(default_factory=dict)
    layout: str | None = None
    hasTables: bool = False
    risks: list[str] = Field(default_factory=list)
    chunkingPlan: dict[str, Any] = Field(default_factory=dict)
    confidence: float | None = None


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
                "text": text[:2200],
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
        overlapTokens=0,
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
    settings = get_settings()
    page_count = pdf.page_count
    toc = pdf.get_toc(simple=True) or []
    sample = _sample_pages(pdf, toc, page_count)
    metadata = _metadata(pdf, pages, sample, toc, page_count)
    model = settings.external_llm_model
    llm_meta: dict[str, Any] = {}
    suggested: dict[str, Any] = {}
    risks: list[str] = []
    confidence: float | None = None
    plan = _fallback_plan()
    source = "fallback"
    error: str | None = None

    if inference.external.configured:
        try:
            prompt = PROFILE_PROMPT.format(
                metadata=json.dumps(metadata, ensure_ascii=False),
                toc=json.dumps(metadata["toc"], ensure_ascii=False),
                sample=json.dumps(sample, ensure_ascii=False),
            )
            raw = await inference.generate(
                provider="external",
                prompt=prompt,
                max_tokens=10000,
                temperature=0.0,
                meta=llm_meta,
            )
            data = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
            parsed = _LLMProfile.model_validate(data)
            plan = ChunkingPlan.model_validate(parsed.chunkingPlan or {})
            excluded: list[int] = []
            for page in plan.excludePages:
                if page is None:
                    continue
                try:
                    value = int(page)
                except (TypeError, ValueError):
                    continue
                if 1 <= value <= page_count:
                    excluded.append(value)
            plan.excludePages = sorted(set(excluded))
            suggested = _clean_suggestions(parsed.suggestedMetadata)
            risks = [str(risk)[:300] for risk in parsed.risks[:12]]
            confidence = (
                max(0.0, min(1.0, float(parsed.confidence)))
                if parsed.confidence is not None
                else None
            )
            source = "llm"
        except Exception as exc:
            error = str(exc)
            log.warning(
                "document_profile_failed",
                document_id=document["_id"],
                error=error,
                finish_reason=llm_meta.get("finish_reason"),
                reasoning_tokens=llm_meta.get("reasoning_tokens"),
            )
            plan = _fallback_plan()
            source = "fallback"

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
        "model": model if source == "llm" else None,
        "confidence": confidence,
        "risks": risks,
        "llmMeta": llm_meta,
        "createdAt": datetime.now(UTC),
    }
    await content.set_document_profile(
        db,
        document["_id"],
        profile=profile,
        plan=plan.model_dump(),
        source=source,
    )
    return profile
