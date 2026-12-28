"""Optional LLM quality review of deterministic chunks.

QA only suggests merges/splits. It never rewrites chunk text.
"""
from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import Any

from app.core.config import get_settings
from app.core.errors import AppError, NotFound
from app.core.logging import get_logger
from app.models.schemas import ChunkQAIssue, ChunkQAOut
from app.rag import chunker
from app.rag.chunker import is_heading
from app.repositories import content
from app.repositories.common import new_id, now
from app.services import jobs
from app.services.inference import resolve_aux_provider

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


_FIXABLE_SUGGESTIONS = {"merge", "split", "reject"}


def _fixable(issue: ChunkQAIssue) -> bool:
    return bool(issue.chunkIds) and issue.suggestion in _FIXABLE_SUGGESTIONS


def _split_parts(text: str) -> list[str]:
    """Deterministic two-way split at a sentence boundary (or word midpoint)."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if len(sentences) >= 2:
        middle = len(sentences) // 2
        left = " ".join(sentences[:middle]).strip()
        right = " ".join(sentences[middle:]).strip()
        if left and right:
            return [left, right]
    words = text.split()
    if len(words) < 4:
        return []
    middle = len(words) // 2
    return [" ".join(words[:middle]), " ".join(words[middle:])]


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
    for issue in issues:
        issue.fixable = _fixable(issue)
    return issues


def qa_stats_and_sample(
    chunks: list[dict[str, Any]],
    *,
    max_tokens: int,
    page_count: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Deterministic QA stats and the 12-chunk sample sent to the LLM."""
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
    return stats, sample


def build_qa_prompt(stats: dict[str, Any], sample: list[dict[str, Any]]) -> str:
    """Render the chunk-QA prompt (pure, no LLM call)."""
    return QA_PROMPT.format(
        stats=json.dumps(stats, ensure_ascii=False),
        sample=json.dumps(sample, ensure_ascii=False),
    )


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
                # Parent context units are stored for expansion, not reviewed.
                "unitType": {"$ne": "parent"},
            }
        )
        .sort("chunkIndex", 1)
        .to_list(length=None)
    )
    plan = document.get("chunkingPlan") or {}
    max_tokens = int(plan.get("maxTokens") or settings.chunk_max_tokens)
    page_count = int(document.get("pageCount") or 0)
    stats, sample = qa_stats_and_sample(
        chunks, max_tokens=max_tokens, page_count=page_count
    )
    issues = _fallback_issues(chunks, max_tokens, page_count)
    provider, model = await resolve_aux_provider(
        db, str(workspace_id), inference
    )
    confidence: float | None = None
    llm_meta: dict[str, Any] = {}
    source = "fallback"

    if provider and chunks:
        try:
            if progress:
                await progress(55, "Asking the LLM to review chunk quality")
            raw = await inference.generate(
                provider=provider,
                prompt=build_qa_prompt(stats, sample),
                max_tokens=1200 if provider == "colab" else 10000,
                temperature=0.0,
                model=model if provider in {"external", "groq"} else None,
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
                for issue in parsed.issues:
                    issue.fixable = _fixable(issue)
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
    await content.set_chunk_qa(
        db, workspace_id=workspace_id, document_id=document_id, qa=result
    )
    return result


async def apply_fix(
    db,
    *,
    workspace_id: str,
    document_id: str,
    issue: dict[str, Any],
    user_id: str,
) -> dict[str, Any]:
    """Apply one QA suggestion to the stored chunks.

    The fix is deterministic and auditable: merge keeps the source text,
    split only cuts at sentence boundaries, reject soft-deletes the chunk.
    Source text is never rewritten.
    """
    document = await content.get_document(db, workspace_id, document_id)
    if not document:
        raise NotFound("Document not found")
    suggestion = str(issue.get("suggestion") or "").lower()
    issue_type = str(issue.get("type") or "")
    chunk_ids = [str(value) for value in issue.get("chunkIds") or []]
    chunks = (
        await db.chunks.find(
            {
                "workspaceId": workspace_id,
                "documentId": document_id,
                "status": {"$ne": "deleted"},
                # Parent context units are stored for expansion, not reviewed.
                "unitType": {"$ne": "parent"},
            }
        )
        .sort("chunkIndex", 1)
        .to_list(length=None)
    )
    by_id = {str(chunk["_id"]): chunk for chunk in chunks}

    if suggestion == "reject" or issue_type == "heading_only":
        targets = [chunk_id for chunk_id in chunk_ids if chunk_id in by_id]
        if not targets:
            raise AppError("No matching chunks to reject")
        for chunk_id in targets:
            await content.soft_delete_chunk(db, workspace_id, chunk_id, user_id)
        return {"action": "reject", "chunkIds": targets}

    if suggestion == "merge" or issue_type == "tiny_chunk":
        targets = [chunk_id for chunk_id in chunk_ids if chunk_id in by_id]
        if len(targets) == 1:
            ordered = [chunk for chunk in chunks if str(chunk["_id"]) in by_id]
            position = next(
                (
                    index
                    for index, chunk in enumerate(ordered)
                    if str(chunk["_id"]) == targets[0]
                ),
                0,
            )
            neighbor = (
                ordered[position + 1]
                if position + 1 < len(ordered)
                else (ordered[position - 1] if position > 0 else None)
            )
            if neighbor is not None:
                targets.append(str(neighbor["_id"]))
        if len(targets) < 2:
            raise AppError("Merging needs at least two chunks")
        merged = await content.merge_chunks(db, workspace_id, targets, user_id)
        if not merged:
            raise AppError("Chunks must belong to the same document")
        return {"action": "merge", "chunkIds": targets, "mergedId": str(merged["_id"])}

    if suggestion == "split" or issue_type == "oversized_chunk":
        targets = [chunk_id for chunk_id in chunk_ids if chunk_id in by_id][:10]
        if not targets:
            raise AppError("No matching chunks to split")
        created: list[str] = []
        for chunk_id in targets:
            chunk = by_id[chunk_id]
            parts = _split_parts(str(chunk.get("text") or ""))
            if len(parts) < 2:
                continue
            base_index = int(chunk.get("chunkIndex") or 0)
            docs = []
            for offset, text in enumerate(parts):
                part = {**chunk, "text": text, "semantic": ""}
                docs.append(
                    {
                        **chunk,
                        "_id": new_id(),
                        "text": text,
                        "contextHeader": chunker.context_header(document, part),
                        "semantic": "",
                        "embeddingText": chunker.embedding_text(part),
                        "chunkIndex": base_index + offset,
                        "status": "pending",
                        "indexStatus": "not_indexed",
                        "contentHash": chunker.content_hash(text),
                        "embedding": None,
                        "embeddingModel": None,
                        "embeddingDim": None,
                        "embeddingHash": None,
                        "reviewedBy": user_id,
                        "reviewedAt": now(),
                        "createdAt": now(),
                    }
                )
            await content.insert_chunks(db, docs)
            await content.soft_delete_chunk(db, workspace_id, chunk_id, user_id)
            created.extend(str(doc["_id"]) for doc in docs)
        if not created:
            raise AppError("Chunks were too short to split")
        return {"action": "split", "chunkIds": created}

    if issue_type in {"missing_page", "split_table", "duplicate_header"}:
        function = (
            "parse_document_task"
            if issue_type == "missing_page"
            else "chunk_document_task"
        )
        job = await jobs.enqueue(
            db,
            workspace_id=workspace_id,
            job_type="reparse" if issue_type == "missing_page" else "rechunk",
            function=function,
            payload={"documentId": document_id},
            document_id=document_id,
        )
        return {"action": "job", "jobId": str(job["_id"]), "type": issue_type}

    raise AppError("This finding has no automatic fix")
