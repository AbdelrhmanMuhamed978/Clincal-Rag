"""Optional LLM quality review of deterministic chunks.

QA only suggests merges/splits. It never rewrites chunk text.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.schemas import ChunkQAIssue, ChunkQAOut
from app.rag.chunker import is_heading
from app.repositories import content

log = get_logger(__name__)

QA_PROMPT = """You are a quality reviewer for a deterministic clinical-guideline chunker.
You may suggest merges, splits or exclusions, but you must never rewrite source text.
Review the statistics and short excerpts. Return ONLY JSON:

Statistics:
{stats}

Sampled chunks:
{sample}

Return exactly this shape:
{{
  "issues": [
    {{
      "type": "tiny_chunk|oversized_chunk|heading_only|split_table|duplicate_header|missing_page",
      "chunkIds": ["..."],
      "suggestion": "merge|split|reject|none",
      "reason": "short reason"
    }}
  ],
  "confidence": 0.0
}}
Return JSON only, no markdown.
"""


def _tokens(text: str) -> int:
    return int(len(text.split()) / 0.75)


def _fallback_issues(
    chunks: list[dict[str, Any]], max_tokens: int, page_count: int
) -> list[ChunkQAIssue]:
    issues: list[ChunkQAIssue] = []
    tiny = [c for c in chunks if _tokens(c.get("text", "")) < 40]
    oversized = [c for c in chunks if _tokens(c.get("text", "")) > max_tokens * 1.5]
    headings = [
        c
        for c in chunks
        if len(c.get("text", "").strip()) < 80 and is_heading(c.get("text", ""))
    ]
    if tiny:
        issues.append(
            ChunkQAIssue(
                type="tiny_chunk",
                chunkIds=[str(c["_id"]) for c in tiny[:20]],
                suggestion="merge",
                reason=f"{len(tiny)} chunks are under 40 tokens",
            )
        )
    if oversized:
        issues.append(
            ChunkQAIssue(
                type="oversized_chunk",
                chunkIds=[str(c["_id"]) for c in oversized[:20]],
                suggestion="split",
                reason=f"{len(oversized)} chunks exceed {int(max_tokens * 1.5)} tokens",
            )
        )
    if headings:
        issues.append(
            ChunkQAIssue(
                type="heading_only",
                chunkIds=[str(c["_id"]) for c in headings[:20]],
                suggestion="merge",
                reason=f"{len(headings)} heading-only chunks",
            )
        )
    covered = {int(c.get("page") or 0) for c in chunks}
    missing = [page for page in range(1, page_count + 1) if page not in covered]
    if missing:
        issues.append(
            ChunkQAIssue(
                type="missing_page",
                chunkIds=[],
                suggestion="none",
                reason="Pages without chunks: "
                + ", ".join(str(page) for page in missing[:20]),
            )
        )
    return issues


async def qa_document(
    db,
    *,
    document: dict[str, Any],
    inference,
    progress=None,
) -> dict[str, Any]:
    settings = get_settings()
    workspace_id = document["workspaceId"]
    document_id = document["_id"]
    if progress:
        await progress(25, "Collecting chunk statistics")
    chunks = (
        await db.chunks.find(
            {
                "workspaceId": workspace_id,
                "documentId": document_id,
                "status": {"$ne": "deleted"},
            }
        )
        .sort("chunkIndex", 1)
        .to_list(length=None)
    )
    plan = document.get("chunkingPlan") or {}
    max_tokens = int(plan.get("maxTokens") or settings.chunk_max_tokens)
    page_count = int(document.get("pageCount") or 0)
    tok = [_tokens(c.get("text", "")) for c in chunks]
    stats = {
        "total": len(chunks),
        "pending": sum(1 for c in chunks if c.get("status") == "pending"),
        "accepted": sum(1 for c in chunks if c.get("status") == "accepted"),
        "rejected": sum(1 for c in chunks if c.get("status") == "rejected"),
        "minTokens": min(tok) if tok else 0,
        "maxTokens": max(tok) if tok else 0,
        "avgTokens": round(sum(tok) / len(tok), 1) if tok else 0,
        "tinyChunks": sum(1 for value in tok if value < 40),
        "oversizedChunks": sum(1 for value in tok if value > max_tokens * 1.5),
        "sections": len(
            {c.get("section") for c in chunks if c.get("section")}
        ),
        "pageCount": page_count,
        "pagesWithChunks": len({c.get("page") for c in chunks}),
    }
    issues = _fallback_issues(chunks, max_tokens, page_count)
    model = settings.external_llm_model
    confidence: float | None = None
    llm_meta: dict[str, Any] = {}
    source = "fallback"

    if inference.external.configured and chunks:
        sample = [
            {
                "id": str(c["_id"]),
                "page": c.get("page"),
                "section": c.get("section"),
                "tokens": _tokens(c.get("text", "")),
                "text": c.get("text", "")[:500],
            }
            for c in chunks[:12]
        ]
        try:
            if progress:
                await progress(55, "Asking the LLM to review chunk quality")
            raw = await inference.generate(
                provider="external",
                prompt=QA_PROMPT.format(
                    stats=json.dumps(stats, ensure_ascii=False),
                    sample=json.dumps(sample, ensure_ascii=False),
                ),
                max_tokens=10000,
                temperature=0.0,
                meta=llm_meta,
            )
            data = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
            parsed = ChunkQAOut.model_validate(
                {
                    "summary": stats,
                    "issues": data.get("issues") or [],
                    "model": model,
                    "confidence": data.get("confidence"),
                    "generatedAt": datetime.now(UTC),
                }
            )
            if parsed.issues:
                issues = parsed.issues
                confidence = parsed.confidence
                source = "llm"
        except Exception as exc:
            log.warning(
                "chunk_qa_failed",
                document_id=document_id,
                error=str(exc),
                finish_reason=llm_meta.get("finish_reason"),
            )

    if progress:
        await progress(90, "Storing quality review")
    result = {
        "summary": stats,
        "issues": [issue.model_dump() for issue in issues],
        "model": model if source == "llm" else None,
        "confidence": confidence,
        "generatedAt": datetime.now(UTC),
        "source": source,
        "llmMeta": llm_meta,
    }
    await content.set_chunk_qa(db, document_id, result)
    return result
