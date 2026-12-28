"""Dev-only LLM prompt inspector: dry-run previews with ZERO LLM calls.

Every endpoint here renders the exact prompts / outbound HTTP payloads the app
would send at each phase (document profile, semantic enrichment, chunk QA,
case snapshot, consultant Ask, assistant chat) without dispatching any LLM
request. Local embedding/reranker calls are allowed for retrieval previews.

Gated by ``DEV_LLM_INSPECTOR_ENABLED=true`` AND a non-production ``ENV``; when
disabled every route returns 404.
"""
from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import Any, Literal

import pymupdf
from fastapi import APIRouter, Depends, File, Form, UploadFile
from pydantic import BaseModel, Field
from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import Settings, get_settings
from app.core.deps import ensure_verified, get_current_user, require_workspace_access
from app.core.errors import AppError, NotFound
from app.db.mongo import get_db
from app.rag import case_snapshot as CS
from app.rag import guidelines as guideline_rag
from app.rag import model_registry as models
from app.rag import phi, pipeline
from app.rag import semantic_gate as SG
from app.repositories import content
from app.repositories import conversation_memory as memory_repo
from app.repositories import conversations as conversations_repo
from app.repositories import workspaces as workspaces_repo
from app.repositories.common import new_id
from app.services import assistant as assistant_service
from app.services import (
    audit,
    chunk_qa,
    chunk_semantics,
    chunking,
    document_profile,
    files,
)
from app.services import documents as documents_service
from app.services import guidelines as guidelines_service
from app.services.analysis import AtlasRetriever, _rules_for_pipeline
from app.services.inference import (
    InferenceService,
    dry_run_scope,
    get_inference_service,
    preview_outbound_call,
    resolve_aux_provider,
)
from app.services.workspaces import default_config

router = APIRouter(
    prefix="/workspaces/{workspace_id}/dev/llm-inspector",
    tags=["dev"],
)


# ---------------------------------------------------------------------------
# Gating & shared helpers
# ---------------------------------------------------------------------------
async def _require_dev_inspector(
    settings: Settings = Depends(get_settings),
) -> Settings:
    if not (settings.dev_llm_inspector_enabled and settings.is_dev):
        raise NotFound("Not found")
    return settings


async def _document_or_404(
    db: AsyncDatabase, workspace_id: str, document_id: str
) -> dict[str, Any]:
    document = await content.get_document(db, workspace_id, document_id)
    if not document:
        raise NotFound("Document not found")
    return document


async def _aux_provider_model(
    db: AsyncDatabase,
    workspace_id: str,
    inference: InferenceService,
) -> tuple[str, str | None]:
    """Resolve the auxiliary provider/model without any network call."""
    return await resolve_aux_provider(db, workspace_id, inference)


async def _resolve_provider_model(
    db: AsyncDatabase,
    workspace_id: str,
    settings: Settings,
    provider_override: str | None = None,
    model_override: str | None = None,
) -> tuple[str, str | None, list[str]]:
    """Resolve provider/model for Ask/assistant previews without /v1/models calls."""
    notes: list[str] = []
    prefs = await workspaces_repo.get_settings(db, workspace_id) or {}
    llm = prefs.get("llm") or {}
    provider = provider_override or llm.get("provider") or settings.llm_provider
    if provider not in {"colab", "external", "groq"}:
        notes.append(f"Unknown workspace provider {provider!r}; using colab.")
        provider = "colab"
    if settings.inference_mode == "on_prem" and provider in {"external", "groq"}:
        notes.append("INFERENCE_MODE=on_prem blocks external providers; preview uses colab.")
        provider = "colab"
    model = model_override or llm.get("model")
    if provider == "colab":
        model = None
    elif not model:
        notes.append(
            f"No model selected for provider {provider!r}; choose one in Settings (payload shows empty model)."
        )
    return provider, model, notes


def _preview(
    provider: str,
    prompt: str,
    *,
    max_tokens: int,
    model: str | None,
    phase: str,
    temperature: float = 0.0,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    return preview_outbound_call(
        provider,
        prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        model=model,
        reasoning_effort=reasoning_effort,
        phase=phase,
    )


def _chunk_row(chunk: dict[str, Any]) -> dict[str, Any]:
    return {
        "chunkId": str(chunk["_id"]),
        "unitType": chunk.get("unitType"),
        "page": chunk.get("page"),
        "section": chunk.get("section"),
        "evidenceEligible": chunk.get("evidenceEligible"),
        "status": chunk.get("status"),
        "semanticStatus": chunk.get("semanticStatus"),
        "chars": len(str(chunk.get("text") or "")),
        "text": chunk.get("text"),
    }


def _network_calls(dry: dict[str, Any]) -> dict[str, int]:
    return {
        "llm": 0,
        "llm_attempts_blocked": int(dry.get("llm_calls_attempted") or 0),
        "embed": int(dry.get("embed_calls") or 0),
        "rerank": int(dry.get("rerank_calls") or 0),
    }


class _RetrievalBackend:
    """Retrieval-only backend (no generation) for dry-run trace previews."""

    def __init__(self, retriever: AtlasRetriever) -> None:
        self.retriever = retriever

    async def retrieve(self, query: str) -> dict[str, Any]:
        return await self.retriever.retrieve(query)

    async def retrieve_broad(self, query: str) -> dict[str, Any]:
        return await self.retriever.retrieve(query, min_score=0.0)


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------
@router.get("/status")
async def inspector_status(
    workspace_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
    settings: Settings = Depends(_require_dev_inspector),
) -> dict[str, Any]:
    await require_workspace_access(db, workspace_id, user)
    prefs = await workspaces_repo.get_settings(db, workspace_id) or {}
    llm = prefs.get("llm") or {}
    return {
        "enabled": True,
        "env": settings.env,
        "workspaceId": workspace_id,
        "workspaceProvider": llm.get("provider") or settings.llm_provider,
        "workspaceModel": llm.get("model"),
        "llmProvider": settings.llm_provider,
        "externalBaseUrl": settings.external_llm_base_url,
        "externalConfigured": settings.external_configured,
        "groqConfigured": settings.groq_configured,
        "inferenceMode": settings.inference_mode,
        "semanticEnabled": bool(settings.chunk_semantic_enabled),
        "verifierEnabled": bool(settings.verifier_enabled),
        "verifierLocked": bool(settings.verifier_locked),
        "semanticGateEnabled": bool(settings.semantic_gate_enabled),
        "parentExpansion": bool(settings.parent_expansion),
        "phiRedactionEnabled": bool(settings.phi_redaction_enabled),
        "embeddingProfile": settings.embedding_profile,
        "embeddingModel": settings.embedding_model,
        "embeddingDim": settings.embedding_dim,
        "rerankerProfile": settings.reranker_profile,
        "retrievalMode": settings.retrieval_mode,
        "assistantEnabled": bool(settings.assistant_enabled),
        "chunkSemanticBatchSize": int(settings.semantic_batch_size),
        "defaults": {
            "maxProblems": settings.max_problems,
            "queriesPerProblem": settings.queries_per_problem,
            "maxQueriesPerProblem": settings.max_queries_per_problem,
            "maxChunks": settings.max_chunks,
            "minRerank": settings.min_rerank,
        },
    }


# ---------------------------------------------------------------------------
# Document profile (upload preview saves to dev DB + deterministic chunks)
# ---------------------------------------------------------------------------
def _profile_response(
    *,
    document_id: str,
    file_name: str,
    page_count: int,
    text_page_count: int,
    sample: list[dict[str, Any]],
    metadata: dict[str, Any],
    prompt: str,
    outbound: dict[str, Any],
    provider: str,
    model: str | None,
    chunks_stored: int | None = None,
    document_status: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    response: dict[str, Any] = {
        "documentId": document_id,
        "fileName": file_name,
        "pageCount": page_count,
        "textPageCount": text_page_count,
        "sampledPages": [
            {
                "page": item["page"],
                "titleBlock": bool(item.get("titleBlock")),
                "chars": len(str(item.get("text") or "")),
                "empty": bool(item.get("empty")),
                "text": item.get("text") or "",
            }
            for item in sample
        ],
        "metadata": {k: v for k, v in metadata.items() if k != "toc"},
        "toc": metadata.get("toc") or [],
        "prompt": prompt,
        "outbound": outbound,
        "maxTokens": outbound["payload"].get("max_tokens")
        or outbound["payload"].get("max_new_tokens"),
        "provider": provider,
        "model": model,
        "llmCalls": 0,
    }
    if chunks_stored is not None:
        response["chunksStored"] = chunks_stored
    if document_status is not None:
        response["documentStatus"] = document_status
    if extra:
        response.update(extra)
    return response


@router.post("/profile-preview")
async def profile_preview(
    workspace_id: str,
    file: UploadFile = File(...),
    society: str | None = Form(default=None),
    year: int | None = Form(default=None),
    guidelineStatus: str = Form(default="final"),
    documentType: str = Form(default="guideline"),
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
    settings: Settings = Depends(_require_dev_inspector),
) -> dict[str, Any]:
    """Save an uploaded PDF in the dev DB, parse pages + deterministic chunks, and
    render the document-profile prompt WITHOUT calling the LLM."""
    ensure_verified(user)
    await require_workspace_access(db, workspace_id, user, roles={"owner", "editor"})
    if guidelineStatus not in {"final", "draft"}:
        raise AppError("guidelineStatus must be 'final' or 'draft'")
    if documentType not in {"guideline", "local_policy"}:
        raise AppError("documentType must be 'guideline' or 'local_policy'")
    if year is not None and not (1900 <= year <= 2200):
        raise AppError("year is outside the allowed range")

    inference = get_inference_service()
    with dry_run_scope():
        storage_id = new_id()
        storage_key, size, display_name = await files.save_pdf(
            upload=file, workspace_id=workspace_id, document_id=storage_id
        )
        document = await content.create_document(
            db,
            workspace_id=workspace_id,
            file_name=display_name,
            storage_key=storage_key,
            mime_type=file.content_type or "application/pdf",
            size=size,
            uploaded_by=str(user["_id"]),
            society=society,
            year=year,
            guideline_status=guidelineStatus,
            document_type=documentType,
        )
        document_id = str(document["_id"])
        await audit.log_event(
            db,
            workspace_id=workspace_id,
            user_id=str(user["_id"]),
            action="document.uploaded",
            entity="document",
            entity_id=document_id,
            details={
                "fileName": display_name,
                "size": size,
                "guidelineStatus": guidelineStatus,
                "source": "dev_llm_inspector",
            },
        )
        await content.set_document_status(
            db, workspace_id=workspace_id, document_id=document_id, status="parsing"
        )
        data = await files.read_bytes(storage_key)
        pdf = pymupdf.open(stream=data, filetype="pdf")
        try:
            pages = documents_service.extract_pages_from_pdf(
                pdf, document_id=document_id
            )
            page_count = pdf.page_count
            toc = pdf.get_toc(simple=True) or []
            sample = document_profile._sample_pages(pdf, toc, page_count)
            metadata = document_profile._metadata(
                pdf, pages, sample, toc, page_count
            )
            await content.replace_pages(
                db,
                workspace_id=workspace_id,
                document_id=document_id,
                pages=pages,
            )
            plan_model = document_profile._fallback_plan()
            profile = {
                "documentId": document_id,
                "metadata": {**metadata, "suggested": {}},
                "samplePages": [item["page"] for item in sample],
                "plan": plan_model.model_dump(),
                "planSource": "fallback",
                "planError": (
                    "Dev LLM inspector preview: LLM profiling skipped (no LLM call). "
                    "Use Re-profile on the document page to run the profiler."
                ),
                "llmProvider": None,
                "model": None,
                "confidence": None,
                "risks": [],
                "documentScope": "",
                "layout": metadata["layout"],
                "hasTables": metadata["hasTables"],
                "llmMeta": {},
                "profileStale": False,
                "profileError": None,
                "createdAt": datetime.now(UTC),
            }
            await content.set_document_profile(
                db,
                workspace_id=workspace_id,
                document_id=document_id,
                profile=profile,
                plan=plan_model.model_dump(),
                source="fallback",
            )
            await content.set_document_status(
                db,
                workspace_id=workspace_id,
                document_id=document_id,
                status="chunking",
                pageCount=page_count,
            )
            refreshed = await content.get_document(db, workspace_id, document_id) or document
            chunks_stored = await chunking.chunk_document(
                db,
                document=refreshed,
                pages=pages,
                plan=plan_model.model_dump(),
                inference=None,
            )
            await content.set_document_status(
                db, workspace_id=workspace_id, document_id=document_id, status="review"
            )
        except Exception:
            await content.set_document_status(
                db, workspace_id=workspace_id, document_id=document_id, status="failed"
            )
            raise
        finally:
            pdf.close()

        provider, model = await _aux_provider_model(db, workspace_id, inference)
        prompt = document_profile.build_profile_prompt(metadata, sample)
        max_tokens = 1800 if provider in {"groq", "colab", "external"} else 5000
        outbound = _preview(
            provider,
            prompt,
            max_tokens=max_tokens,
            model=model,
            phase="document_profile",
        )
    return _profile_response(
        document_id=document_id,
        file_name=display_name,
        page_count=page_count,
        text_page_count=len(pages),
        sample=sample,
        metadata=metadata,
        prompt=prompt,
        outbound=outbound,
        provider=provider,
        model=model,
        chunks_stored=chunks_stored,
        document_status="review",
        extra={
            "note": (
                "Saved to the dev database with deterministic structure_v3 chunks; "
                "LLM profiling was skipped (no LLM call)."
            )
        },
    )


@router.post("/documents/{document_id}/profile-prompt")
async def document_profile_prompt(
    workspace_id: str,
    document_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
    _: Settings = Depends(_require_dev_inspector),
) -> dict[str, Any]:
    """Render the document-profile prompt for an existing parsed document."""
    await require_workspace_access(db, workspace_id, user)
    document = await _document_or_404(db, workspace_id, document_id)
    pages = await content.list_pages(db, workspace_id, document_id)
    if not pages:
        raise AppError("Parse the document first (no stored pages)")
    data = await files.read_bytes(document["storageKey"])
    pdf = pymupdf.open(stream=data, filetype="pdf")
    try:
        page_count = pdf.page_count
        toc = pdf.get_toc(simple=True) or []
        sample = document_profile._sample_pages(pdf, toc, page_count)
        metadata = document_profile._metadata(pdf, pages, sample, toc, page_count)
    finally:
        pdf.close()
    inference = get_inference_service()
    provider, model = await _aux_provider_model(db, workspace_id, inference)
    prompt = document_profile.build_profile_prompt(metadata, sample)
    max_tokens = 1800 if provider in {"groq", "colab", "external"} else 5000
    outbound = _preview(
        provider, prompt, max_tokens=max_tokens, model=model, phase="document_profile"
    )
    profile = document.get("documentProfile") or {}
    return _profile_response(
        document_id=document_id,
        file_name=str(document.get("fileName") or ""),
        page_count=page_count,
        text_page_count=len(pages),
        sample=sample,
        metadata=metadata,
        prompt=prompt,
        outbound=outbound,
        provider=provider,
        model=model,
        document_status=str(document.get("status") or ""),
        extra={
            "existingProfile": {
                "planSource": document.get("planSource"),
                "planError": profile.get("planError"),
            }
        },
    )


# ---------------------------------------------------------------------------
# Semantic enrichment prompts (optional job; preview only)
# ---------------------------------------------------------------------------
@router.post("/documents/{document_id}/semantic-prompts")
async def semantic_prompts(
    workspace_id: str,
    document_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
    settings: Settings = Depends(_require_dev_inspector),
) -> dict[str, Any]:
    await require_workspace_access(db, workspace_id, user)
    await _document_or_404(db, workspace_id, document_id)
    inference = get_inference_service()
    provider, model = await _aux_provider_model(db, workspace_id, inference)
    all_chunks = await content.all_chunks_for_document(db, workspace_id, document_id)
    eligible = await content.semantic_eligible_chunks(db, workspace_id, document_id)
    targets = [
        chunk
        for chunk in eligible
        if chunk.get("unitType") != "parent"
        and chunk.get("evidenceEligible") is True
        and chunk.get("status") not in {"deleted", "rejected"}
        and chunk.get("semanticStatus") != "done"
    ]
    try:
        batch_size = int(getattr(settings, "semantic_batch_size", 12) or 12)
    except (TypeError, ValueError):
        batch_size = 12
    batch_size = max(1, min(batch_size, 20))
    max_tokens = 800 if provider == "colab" else 1200
    batches: list[dict[str, Any]] = []
    for start in range(0, len(targets), batch_size):
        batch = targets[start : start + batch_size]
        prompt = chunk_semantics.build_semantic_batch_prompt(batch)
        batches.append(
            {
                "index": len(batches) + 1,
                "chunkIds": [str(c["_id"]) for c in batch],
                "passages": [
                    {
                        "chunkId": str(c["_id"]),
                        "page": c.get("page"),
                        "section": c.get("section"),
                        "chars": len(str(c.get("text") or "")),
                        "includedChars": min(
                            len(str(c.get("text") or "")),
                            chunk_semantics.MAX_CHUNK_CHARS,
                        ),
                        "truncated": len(str(c.get("text") or ""))
                        > chunk_semantics.MAX_CHUNK_CHARS,
                    }
                    for c in batch
                ],
                "prompt": prompt,
                "outbound": _preview(
                    provider,
                    prompt,
                    max_tokens=max_tokens,
                    model=model,
                    phase="semantic_enrichment",
                ),
                "maxTokens": max_tokens,
            }
        )
    return {
        "documentId": document_id,
        "semanticEnabled": bool(settings.chunk_semantic_enabled),
        "batchSize": batch_size,
        "totalChunks": len(all_chunks),
        "parentUnits": sum(1 for c in all_chunks if c.get("unitType") == "parent"),
        "nonEvidence": sum(
            1
            for c in all_chunks
            if c.get("unitType") != "parent"
            and c.get("evidenceEligible") is False
        ),
        "alreadyDone": sum(
            1 for c in all_chunks if c.get("semanticStatus") == "done"
        ),
        "eligibleTargets": len(targets),
        "batches": batches,
        "provider": provider,
        "model": model,
        "llmCalls": 0,
        "note": (
            "Semantic enrichment is enabled."
            if settings.chunk_semantic_enabled
            else "Semantic enrichment is OFF (CHUNK_SEMANTIC_ENABLED=false); prompts are preview only."
        ),
    }


# ---------------------------------------------------------------------------
# Chunk QA prompt
# ---------------------------------------------------------------------------
@router.post("/documents/{document_id}/chunk-qa-prompt")
async def chunk_qa_prompt(
    workspace_id: str,
    document_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
    settings: Settings = Depends(_require_dev_inspector),
) -> dict[str, Any]:
    await require_workspace_access(db, workspace_id, user)
    document = await _document_or_404(db, workspace_id, document_id)
    chunks = (
        await db.chunks.find(
            {
                "workspaceId": workspace_id,
                "documentId": document_id,
                "status": {"$ne": "deleted"},
                "unitType": {"$ne": "parent"},
            }
        )
        .sort("chunkIndex", 1)
        .to_list(length=None)
    )
    plan = document.get("chunkingPlan") or {}
    max_tokens = int(plan.get("maxTokens") or settings.chunk_max_tokens)
    page_count = int(document.get("pageCount") or 0)
    stats, sample = chunk_qa.qa_stats_and_sample(
        chunks, max_tokens=max_tokens, page_count=page_count
    )
    prompt = chunk_qa.build_qa_prompt(stats, sample)
    inference = get_inference_service()
    provider, model = await _aux_provider_model(db, workspace_id, inference)
    llm_max_tokens = 1200 if provider == "colab" else 10000
    outbound = _preview(
        provider, prompt, max_tokens=llm_max_tokens, model=model, phase="chunk_qa"
    )
    fallback_issues = [
        issue.model_dump()
        for issue in chunk_qa._fallback_issues(chunks, max_tokens, page_count)
    ]
    return {
        "documentId": document_id,
        "stats": stats,
        "sample": sample,
        "prompt": prompt,
        "outbound": outbound,
        "maxTokens": llm_max_tokens,
        "deterministicFallbackIssues": fallback_issues,
        "provider": provider,
        "model": model,
        "llmCalls": 0,
    }


# ---------------------------------------------------------------------------
# Case snapshot prompt
# ---------------------------------------------------------------------------
class SnapshotPromptIn(BaseModel):
    message: str = Field(min_length=1)


@router.post("/snapshot-prompt")
async def snapshot_prompt(
    workspace_id: str,
    body: SnapshotPromptIn,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
    settings: Settings = Depends(_require_dev_inspector),
) -> dict[str, Any]:
    await require_workspace_access(db, workspace_id, user)
    provider, model, notes = await _resolve_provider_model(
        db, workspace_id, settings
    )
    text = body.message
    redaction_counts: dict[str, int] = {}
    if settings.phi_redaction_enabled:
        text, redaction_counts = phi.redact(text)
    prompt = CS.build_snapshot_prompt(text)
    outbound = _preview(
        provider,
        prompt,
        max_tokens=1800,
        model=model,
        reasoning_effort=settings.external_llm_reasoning_effort or "low",
        phase="case_snapshot",
    )
    deterministic = CS._patient_from_facts(body.message)
    return {
        "prompt": prompt,
        "outbound": outbound,
        "maxTokens": 1800,
        "provider": provider,
        "model": model,
        "redactionCounts": redaction_counts,
        "deterministicPatient": deterministic.model_dump(mode="json"),
        "llmCalls": 0,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# Consultant (Ask / analysis) dry-run
# ---------------------------------------------------------------------------
class ConsultantDryRunIn(BaseModel):
    message: str = Field(min_length=1)
    mode: Literal["question", "case"] = "question"
    provider: str | None = None
    model: str | None = None
    includeDraft: bool = False
    maxProblems: int | None = None
    queriesPerProblem: int | None = None
    maxChunks: int | None = None
    minScore: float | None = None
    caseSnapshot: dict[str, Any] | None = None
    mockPlan: str | None = None
    mockDraft: str | None = None
    reasoningEffort: str | None = None
    speedMode: str | None = "moderate"


def _parse_json_object(raw: str | None) -> dict[str, Any] | None:
    if not raw or not str(raw).strip():
        return None
    text = str(raw).strip()
    try:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            data = json.loads(text[start : end + 1])
            return data if isinstance(data, dict) else None
    except Exception:
        return None
    return None


def _problem_from_question_mock(
    raw: str | None, text: str, max_queries: int
) -> dict[str, Any] | None:
    data = _parse_json_object(raw)
    if not data:
        return None
    queries_raw = data.get("queries") if isinstance(data.get("queries"), list) else []
    facets_raw = data.get("facets")
    facet_queries = [
        facet.get("query")
        for facet in (facets_raw or [])
        if isinstance(facet, dict) and facet.get("query")
    ]
    title = pipeline.short_title(text, 140)
    queries = pipeline._sanitize_queries(
        [str(q) for q in queries_raw] + [str(q) for q in facet_queries],
        title,
        max_queries,
    )
    if not queries:
        return None
    return {
        "title": title,
        "query": queries[0],
        "queries": queries,
        "facets": pipeline._facets_for(queries, facets_raw, prefix="llm"),
        "max_items": 6,
    }


def _problems_from_case_mock(raw: str | None, max_queries: int) -> list[dict[str, Any]]:
    data = _parse_json_object(raw)
    if not data:
        return []
    return [
        problem
        for problem in (
            pipeline._problem_from_llm(item, max_queries)
            for item in data.get("problems") or []
            if isinstance(item, dict)
        )
        if problem
    ]


def _build_stub_draft(sources: dict[str, Any]) -> str:
    """Deterministic stub draft built from verbatim source prefixes."""
    blocks: list[str] = []
    for tag, source in list(sources.items())[:2]:
        text = " ".join(str(source.get("text") or "").split())
        if not text:
            continue
        words = text.split()
        quote = " ".join(words[:28])
        if not quote:
            continue
        blocks.append(
            f"SOURCE: {tag}\nRECOMMENDATION: {quote}\nQUOTE: {quote}"
        )
    return "\n\n".join(blocks)


def _evaluate_draft(
    *,
    draft_text: str,
    problem: dict[str, Any],
    ret: dict[str, Any],
    snapshot: Any,
    parent_context: dict[str, str],
    missing_facets: list[str],
) -> dict[str, Any]:
    """Run the deterministic parser + verifier on a mock/stub draft (no LLM)."""
    sources = ret.get("sources") or {}
    res: dict[str, Any] = {
        "title": problem.get("title"),
        "items": [],
        "unverified": [],
        "missingFacets": missing_facets,
        "diagnostic": bool(ret.get("diagnostic")),
    }
    stems = pipeline.topic_stems(problem["title"])
    abstained = (
        (draft_text or "").strip().upper().startswith("NOT_FOUND")
        and ret.get("gateZone") == "gray"
    )
    parsed = pipeline.parse_items(draft_text)
    for item in parsed:
        entry, issues = pipeline._checked_entry(
            item,
            sources,
            stems,
            snapshot,
            context_only=parent_context.get(item["tag"]),
        )
        pipeline._record_entry(res, entry, issues)
    if res["items"]:
        status = "partial" if missing_facets else "ok"
        not_covered_reason = "partial_evidence" if missing_facets else None
    elif abstained:
        status = "unverified"
        not_covered_reason = "not_found"
    elif res["diagnostic"]:
        status = "no_evidence"
        not_covered_reason = "no_evidence"
    else:
        status = "unverified"
        not_covered_reason = "no_verified_quote"
    res["status"] = status
    res["notCoveredReason"] = not_covered_reason
    return res


def _retrieval_step_payload(
    *,
    title: str,
    problem: dict[str, Any],
    ret: dict[str, Any],
) -> dict[str, Any]:
    sources = ret.get("sources") or {}
    parent_context = pipeline.allocate_parent_context(sources)
    context = pipeline.context_text(sources, parent_context)
    chunks = [
        {
            "id": source.get("id"),
            "chunkId": source.get("chunkId"),
            "documentId": source.get("documentId"),
            "label": source.get("label"),
            "section": source.get("section"),
            "page": source.get("page"),
            "strength": source.get("strength"),
            "score": source.get("score"),
            "diagnostic": bool(source.get("diagnostic")),
            "text": source.get("text"),
            "excerpt": source.get("excerpt")
            or pipeline._display_text(str(source.get("text") or "")[:400]),
            "parentIncluded": source.get("id") in parent_context,
        }
        for source in sources.values()
    ]
    return {
        "kind": "retrieval",
        "phase": "retrieval",
        "title": title,
        "problem": problem,
        "queries": ret.get("queries") or [],
        "facets": ret.get("facets") or [],
        "missingFacets": ret.get("missingFacets") or [],
        "gateZone": ret.get("gateZone"),
        "gate": ret.get("gate"),
        "caution": bool(ret.get("caution")),
        "lowConfidence": bool(ret.get("lowConfidence")),
        "degraded": bool(ret.get("degraded")),
        "rerankFailed": bool(ret.get("rerankFailed")),
        "errored": bool(ret.get("errored")),
        "error": ret.get("error"),
        "retrievalTrace": ret.get("retrievalTrace") or [],
        "chunks": chunks,
        "contextText": context,
        "parentExpansionApplied": bool(parent_context),
    }


@router.post("/consultant/dry-run")
async def consultant_dry_run(
    workspace_id: str,
    body: ConsultantDryRunIn,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
    settings: Settings = Depends(_require_dev_inspector),
) -> dict[str, Any]:
    """Preview every LLM prompt + retrieval trace for Consultant mode (zero LLM calls)."""
    await require_workspace_access(db, workspace_id, user)
    inference = get_inference_service()
    provider, model, notes = await _resolve_provider_model(
        db, workspace_id, settings, body.provider, body.model
    )
    reasoning_effort = body.reasoningEffort or settings.external_llm_reasoning_effort or "low"
    text = body.message
    redaction_counts: dict[str, int] = {}
    if settings.phi_redaction_enabled:
        text, redaction_counts = phi.redact(text)
    case_mode = body.mode == "case"
    steps: list[dict[str, Any]] = []
    config_doc = await content.get_published_config(db, workspace_id)
    config = (config_doc or {}).get("config") or default_config()
    prompts = config.get("prompts") or {}
    retrieval_cfg = config.get("retrieval") or {}
    speed = models.speed_profile(body.speedMode)
    max_problems = min(
        body.maxProblems
        if body.maxProblems is not None
        else int(retrieval_cfg.get("maxProblems") or settings.max_problems),
        speed.maxProblems,
    )
    queries_per_problem = min(
        body.queriesPerProblem
        if body.queriesPerProblem is not None
        else int(
            retrieval_cfg.get("maxQueriesPerProblem")
            or retrieval_cfg.get("queriesPerProblem")
            or settings.max_queries_per_problem
        ),
        speed.maxQueriesPerProblem,
    )
    max_total_queries = min(
        int(retrieval_cfg.get("maxTotalQueries") or settings.max_total_queries),
        speed.maxTotalQueries,
    )
    max_chunks = min(
        body.maxChunks
        if body.maxChunks is not None
        else int(retrieval_cfg.get("maxChunks") or settings.max_chunks),
        speed.maxChunks,
    )
    top_k = min(int(retrieval_cfg.get("topK") or settings.top_k), speed.topK)
    min_score = float(
        body.minScore
        if body.minScore is not None
        else retrieval_cfg.get(
            "minRerank", settings.min_rerank if settings.min_rerank is not None else 0.30
        )
    )
    include_draft = bool(body.includeDraft or retrieval_cfg.get("includeDraft", False))
    retrieval_config = {
        "maxProblems": max_problems,
        "queriesPerProblem": queries_per_problem,
        "maxQueriesPerProblem": queries_per_problem,
        "maxTotalQueries": max_total_queries,
        "maxChunks": max_chunks,
        "topK": top_k,
        "minRerank": min_score,
        "includeDraft": include_draft,
        "speedMode": speed.id,
        "composeAnswer": bool(speed.composeAnswer),
        "configVersion": (config_doc or {}).get("version"),
        "configSource": "published" if config_doc else "in-memory default (not persisted)",
    }

    with dry_run_scope() as dry:
        if pipeline.is_smalltalk(text):
            steps.append(
                {
                    "kind": "note",
                    "phase": "smalltalk",
                    "title": "Smalltalk detected",
                    "text": "This message is treated as smalltalk: the pipeline returns a fixed reply with no retrieval and no LLM call.",
                }
            )
            return {
                "mode": body.mode,
                "provider": provider,
                "model": model,
                "retrievalConfig": retrieval_config,
                "steps": steps,
                "networkCalls": _network_calls(dry),
                "llmCalls": 0,
                "redactionCounts": redaction_counts,
                "notes": notes,
            }

        snapshot: Any = None
        facts: dict[str, Any] | None = None
        lab_interpretations: list[Any] = []
        lab_text = "not available"
        patient_text = "not given"
        glossary = await guidelines_service.workspace_entries(db, workspace_id)
        rules_docs = await content.list_rules(db, workspace_id)
        rules = _rules_for_pipeline(rules_docs)

        if case_mode:
            facts = pipeline.F.analyze_facts(text, rules)
            if body.caseSnapshot:
                try:
                    snapshot = CS.CaseSnapshot.model_validate(body.caseSnapshot)
                except Exception as exc:  # noqa: BLE001
                    raise AppError(f"Invalid caseSnapshot: {exc}") from exc
            else:
                snap_prompt = CS.build_snapshot_prompt(text)
                snap_preview = _preview(
                    provider,
                    snap_prompt,
                    max_tokens=1800,
                    model=model,
                    reasoning_effort=reasoning_effort,
                    phase="case_snapshot",
                )
                steps.append(
                    {
                        "kind": "prompt",
                        "phase": "case_snapshot",
                        "title": "Case snapshot prompt (skipped in dry-run; deterministic facts shown instead)",
                        "prompt": snap_prompt,
                        "outbound": snap_preview,
                        "maxTokens": 1800,
                        "note": "A real case run calls this LLM step first; dry-run does not call it. Paste a snapshot JSON or mock plan to control later steps.",
                    }
                )
            lab_interpretations = (
                pipeline.L.interpret_labs(snapshot) if snapshot else []
            )
            lab_text = (
                pipeline.L.lab_context(lab_interpretations)
                if lab_interpretations
                else "not available"
            )
            patient_text = (
                CS.snapshot_context(snapshot)
                if snapshot
                else (facts["summary"] if facts else "not given")
            )
            if lab_interpretations:
                patient_text += "\nLab interpretation:\n" + lab_text
        elif body.caseSnapshot:
            try:
                snapshot = CS.CaseSnapshot.model_validate(body.caseSnapshot)
            except Exception as exc:  # noqa: BLE001
                raise AppError(f"Invalid caseSnapshot: {exc}") from exc
            patient_text = CS.snapshot_context(snapshot)

        # ---- 1. Plan / query rewrite prompt + problems ----------------------
        if case_mode:
            plan_prompt = pipeline.build_plan_prompt(
                text, snapshot, max_problems, queries_per_problem, prompts
            )
            plan_preview = _preview(
                provider,
                plan_prompt,
                max_tokens=800,
                model=model,
                reasoning_effort=reasoning_effort,
                phase="case_plan",
            )
            steps.append(
                {
                    "kind": "prompt",
                    "phase": "case_plan",
                    "title": "Case analysis plan prompt",
                    "prompt": plan_prompt,
                    "outbound": plan_preview,
                    "maxTokens": 800,
                }
            )
            mock_problems = _problems_from_case_mock(
                body.mockPlan, queries_per_problem
            )
            if mock_problems:
                plan = mock_problems
                plan_source = "mock_plan"
            else:
                flags = facts["flags"] if facts else []
                explicit: list[dict[str, Any]] = []
                question = pipeline.extract_question(text)
                if question and "?" in question:
                    explicit = [
                        pipeline.question_problem(
                            question,
                            case_text=text,
                            snapshot=snapshot,
                            max_queries=queries_per_problem,
                        )
                    ]
                rule_problems = pipeline.rule_problems(text, flags)
                plan = (
                    pipeline._merge_plan(
                        explicit, [], rule_problems, max_problems
                    )
                    or pipeline.fallback_plan(text, flags)
                )
                plan_source = (
                    "deterministic_fallback (mockPlan not provided)"
                )
        else:
            prompt_text, template_name, max_toks = pipeline.build_query_plan_prompt(
                text, queries_per_problem, prompts
            )
            qp_preview = _preview(
                provider,
                prompt_text,
                max_tokens=max_toks,
                model=model,
                reasoning_effort=reasoning_effort,
                phase="query_plan",
            )
            steps.append(
                {
                    "kind": "prompt",
                    "phase": "query_plan",
                    "title": "Single-question query plan prompt",
                    "template": template_name,
                    "prompt": prompt_text,
                    "outbound": qp_preview,
                    "maxTokens": max_toks,
                }
            )
            mock_problem = _problem_from_question_mock(
                body.mockPlan, text, queries_per_problem
            )
            if mock_problem:
                plan = [mock_problem]
                plan_source = "mock_plan"
            else:
                plan = [
                    pipeline.question_problem(
                        text, max_queries=queries_per_problem
                    )
                ]
                plan_source = "deterministic_question_problem (mockPlan not provided)"

        plan = pipeline.cap_total_queries(plan, max_total_queries)
        plan = pipeline.add_empiric_facet(plan, queries_per_problem)
        plan = pipeline.GD.expand_plan(plan, glossary)

        # ---- 2. Retrieval trace + answer prompt + post-draft per problem ---
        retriever = AtlasRetriever(
            db=db,
            inference=inference,
            workspace_id=workspace_id,
            include_draft=include_draft,
            min_score=min_score,
            top_k=top_k,
            num_candidates=speed.vectorCandidates,
            candidate_limit=speed.candidateLimit,
        )
        backend = _RetrievalBackend(retriever)
        problem_summaries: list[dict[str, Any]] = []
        lookup_mode = pipeline._lookup_question(text, case_mode)
        for index, problem in enumerate(plan):
            title = str(problem.get("title") or f"Problem {index + 1}")
            try:
                ret = await pipeline.retrieve_problem(
                    problem, backend, max_chunks, min_score
                )
            except Exception as exc:  # noqa: BLE001 - keep preview usable
                ret = {
                    "errored": True,
                    "error": str(exc),
                    "sources": {},
                    "queries": problem.get("queries") or [],
                    "facets": problem.get("facets") or [],
                    "missingFacets": [],
                    "retrievalTrace": [],
                }
            retrieval_step = _retrieval_step_payload(
                title=f"Retrieval trace: {title}", problem=problem, ret=ret
            )
            steps.append(retrieval_step)
            problem_summaries.append(
                {
                    "title": title,
                    "queries": retrieval_step["queries"],
                    "gateZone": retrieval_step["gateZone"],
                    "chunkCount": len(retrieval_step["chunks"]),
                    "errored": retrieval_step["errored"],
                }
            )
            sources = ret.get("sources") or {}
            if ret.get("errored") or not sources:
                steps.append(
                    {
                        "kind": "note",
                        "phase": "answer_draft",
                        "title": f"No sources for: {title}",
                        "text": "No retrieved sources; answer_problem returns without calling the LLM.",
                    }
                )
                continue
            parent_context = pipeline.allocate_parent_context(sources)
            context = pipeline.context_text(sources, parent_context)
            facets_json = json.dumps(
                [
                    {"name": facet.get("name"), "query": facet.get("query")}
                    for facet in problem.get("facets") or []
                ],
                ensure_ascii=False,
            )
            k = int(problem.get("max_items", 6) or 6)
            answer_prompt = pipeline.build_answer_prompt(
                title,
                patient_text,
                facets_json,
                context,
                k,
                prompts,
                ret.get("gateZone"),
            )
            answer_max_tokens = 600 + 80 * k
            steps.append(
                {
                    "kind": "prompt",
                    "phase": "answer_draft",
                    "title": f"Draft/answer prompt: {title}",
                    "problemTitle": title,
                    "gateZone": ret.get("gateZone"),
                    "grayGuardApplied": ret.get("gateZone") == "gray",
                    "prompt": answer_prompt,
                    "outbound": _preview(
                        provider,
                        answer_prompt,
                        max_tokens=answer_max_tokens,
                        model=model,
                        reasoning_effort=reasoning_effort,
                        phase="answer_draft",
                    ),
                    "maxTokens": answer_max_tokens,
                }
            )

            # ---- 3. Post-draft prompts (deterministic stub or pasted mock) -
            draft_source = "mock" if body.mockDraft and body.mockDraft.strip() else "stub"
            draft_text = (
                body.mockDraft.strip()
                if draft_source == "mock"
                else _build_stub_draft(sources)
            )
            evaluated = _evaluate_draft(
                draft_text=draft_text,
                problem=problem,
                ret=ret,
                snapshot=snapshot,
                parent_context=parent_context,
                missing_facets=list(ret.get("missingFacets") or []),
            )
            verified = pipeline._verified_payload([evaluated])
            statuses = pipeline._status_payload([evaluated])
            not_covered = (
                [title] if evaluated.get("status") != "ok" else []
            )
            post_prompts: list[dict[str, Any]] = []
            gate_payload, gate_skipped = SG.build_gate_payload([evaluated])
            gate_notes: list[str] = []
            if not settings.verifier_enabled:
                gate_notes.append(
                    "VERIFIER_ENABLED=false (research mode): the semantic gate is bypassed in real runs; prompt shown for preview only."
                )
            elif not settings.semantic_gate_enabled:
                gate_notes.append(
                    "SEMANTIC_GATE_ENABLED=false: gate is disabled; prompt shown for preview only."
                )
            if gate_skipped:
                gate_notes.append(
                    f"{gate_skipped} item(s) beyond the 30-item gate cap would be marked skipped/degraded."
                )
            if gate_payload:
                gate_prompt = SG.build_gate_prompt(gate_payload)
                post_prompts.append(
                    {
                        "phase": "semantic_gate",
                        "title": "Semantic second-gate prompt (reject-only)",
                        "prompt": gate_prompt,
                        "outbound": _preview(
                            provider,
                            gate_prompt,
                            max_tokens=900,
                            model=model,
                            reasoning_effort=reasoning_effort,
                            phase="semantic_gate",
                        ),
                        "maxTokens": 900,
                        "notes": gate_notes,
                    }
                )
            else:
                gate_notes.append("No verified items to send to the semantic gate.")
            if verified:
                summary_prompt = pipeline.build_summary_prompt(
                    verified, not_covered, prompts
                )
                post_prompts.append(
                    {
                        "phase": "summary",
                        "title": "Verified-recommendations summary prompt",
                        "prompt": summary_prompt,
                        "outbound": _preview(
                            provider,
                            summary_prompt,
                            max_tokens=600,
                            model=model,
                            reasoning_effort=reasoning_effort,
                            phase="summary",
                        ),
                        "maxTokens": 600,
                    }
                )
                if speed.composeAnswer and not lookup_mode:
                    snapshot_text = (
                        CS.snapshot_context(snapshot)
                        or "No structured case context was confirmed."
                    )
                    composer_prompt = pipeline.build_composer_prompt(
                        snapshot_text,
                        pipeline.L.lab_context(lab_interpretations or []),
                        json.dumps(verified, ensure_ascii=False),
                        json.dumps(statuses, ensure_ascii=False),
                        prompts,
                    )
                    post_prompts.append(
                        {
                            "phase": "composer",
                            "title": "Structured answer composer prompt",
                            "prompt": composer_prompt,
                            "outbound": _preview(
                                provider,
                                composer_prompt,
                                max_tokens=1400,
                                model=model,
                                reasoning_effort=reasoning_effort,
                                phase="composer",
                            ),
                            "maxTokens": 1400,
                        }
                    )
                else:
                    gate_notes.append(
                        "Composer prompt skipped: lookup-mode question or composeAnswer=false (deterministic answer used)."
                    )
            else:
                gate_notes.append(
                    "No verified items in the draft -> deterministic summary/composer answer (no LLM prompt for summary/composer)."
                )
            steps.append(
                {
                    "kind": "post_draft",
                    "phase": "post_draft",
                    "title": f"Post-draft verification & prompts: {title}",
                    "problemTitle": title,
                    "draftSource": draft_source,
                    "draftText": draft_text,
                    "parsedItems": pipeline.parse_items(draft_text),
                    "verifierEnabled": bool(settings.verifier_enabled),
                    "status": evaluated.get("status"),
                    "notCoveredReason": evaluated.get("notCoveredReason"),
                    "verifiedItems": evaluated.get("items") or [],
                    "unverifiedItems": evaluated.get("unverified") or [],
                    "prompts": post_prompts,
                    "notes": gate_notes,
                }
            )

        network_calls = _network_calls(dry)
        if dry["llm_calls_attempted"]:
            notes.append(
                "WARNING: an LLM call was attempted and blocked by dry-run guard."
            )
    return {
        "mode": body.mode,
        "provider": provider,
        "model": model,
        "reasoningEffort": reasoning_effort,
        "retrievalConfig": retrieval_config,
        "planSource": plan_source,
        "problems": problem_summaries,
        "steps": steps,
        "networkCalls": network_calls,
        "llmCalls": 0,
        "redactionCounts": redaction_counts,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# Assistant dry-run
# ---------------------------------------------------------------------------
class AssistantHistoryItem(BaseModel):
    role: str = "user"
    content: str = ""


class AssistantDryRunIn(BaseModel):
    message: str = Field(min_length=1)
    conversationId: str | None = None
    history: list[AssistantHistoryItem] | None = None
    memoryFacts: list[str] | None = None
    webSearch: bool = False
    provider: str | None = None
    model: str | None = None
    speedMode: str | None = "moderate"
    reasoningEffort: str | None = None


@router.post("/assistant/dry-run")
async def assistant_dry_run(
    workspace_id: str,
    body: AssistantDryRunIn,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
    settings: Settings = Depends(_require_dev_inspector),
) -> dict[str, Any]:
    """Preview assistant prompts, memory, tool routing and retrieval (zero LLM calls)."""
    await require_workspace_access(db, workspace_id, user)
    inference = get_inference_service()
    provider, model, notes = await _resolve_provider_model(
        db, workspace_id, settings, body.provider, body.model
    )
    reasoning_effort = body.reasoningEffort or settings.external_llm_reasoning_effort or "low"
    message = body.message.strip()
    speed = models.speed_profile(body.speedMode)
    history: list[dict[str, Any]] = []
    pinned = ""
    if body.conversationId:
        conversation = await conversations_repo.get_conversation(
            db, workspace_id, str(body.conversationId), str(user["_id"])
        )
        if not conversation:
            raise NotFound("Conversation not found")
        stored = await conversations_repo.recent_messages(
            db,
            workspace_id=workspace_id,
            conversation_id=str(conversation["_id"]),
            limit=12,
        )
        history = [
            {"role": m.get("role"), "content": str(m.get("content") or "")}
            for m in stored
        ]
        if (
            history
            and history[-1].get("role") == "user"
            and history[-1].get("content") == message
        ):
            history = history[:-1]
        memory_doc = await memory_repo.get_memory(
            db, workspace_id=workspace_id, conversation_id=str(conversation["_id"])
        )
        pinned = memory_repo.context(memory_doc)
    else:
        history = [
            {"role": item.role, "content": item.content}
            for item in (body.history or [])
            if item.content
        ]
        pinned = "\n".join(str(fact) for fact in (body.memoryFacts or []) if str(fact).strip())
        conversation = {
            "_id": "dry-run",
            "workspaceId": workspace_id,
            "summary": "",
            "summaryThrough": 0,
            "compactionCount": 0,
        }
    glossary = await guidelines_service.workspace_entries(db, workspace_id)
    retrieval_text = assistant_service._history_seed(message, history)
    steps: list[dict[str, Any]] = []

    with dry_run_scope() as dry:
        detected = assistant_service._detect_tool(message)
        if body.webSearch and not detected:
            detected = ("web_search", {"query": message})
        tool_preview: dict[str, Any] | None = None
        if detected:
            tool, args = detected
            tool_preview = {
                "tool": tool,
                "args": args,
                "executed": False,
                "note": "Preview only — the tool is NOT executed in the dev inspector (no web request, no proposal created).",
            }
            steps.append(
                {
                    "kind": "tool",
                    "phase": "tool_routing",
                    "title": f"Detected tool: {tool} (preview only)",
                    "tool": tool,
                    "args": args,
                    "executed": False,
                    "note": tool_preview["note"],
                }
            )

        raw_queries = pipeline._sanitize_queries(
            [
                retrieval_text,
                f"{retrieval_text} guideline recommendations",
                (
                    f"{retrieval_text} first-line preferred regimen dose"
                    if re.search(
                        r"\b(treatment|regimen|dose|management|therapy|induction|empiric)\b",
                        retrieval_text,
                        re.I,
                    )
                    else ""
                ),
            ],
            retrieval_text,
            speed.maxQueriesPerProblem,
        )
        queries = [
            guideline_rag.expand_query(query, glossary) for query in raw_queries
        ]
        problem = {
            "title": pipeline.short_title(retrieval_text, 140),
            "query": queries[0] if queries else retrieval_text,
            "queries": queries,
            "facets": pipeline._facets_for(queries, None, prefix="chat"),
            "max_items": 6,
        }
        retriever = AtlasRetriever(
            db=db,
            inference=inference,
            workspace_id=workspace_id,
            include_draft=False,
            min_score=0.30,
            top_k=speed.topK,
            num_candidates=speed.vectorCandidates,
            candidate_limit=speed.candidateLimit,
        )
        backend = _RetrievalBackend(retriever)
        try:
            ret = await pipeline.retrieve_problem(
                problem, backend, speed.maxChunks, 0.30
            )
        except Exception as exc:  # noqa: BLE001
            ret = {
                "errored": True,
                "error": str(exc),
                "sources": {},
                "queries": queries,
                "facets": problem["facets"],
                "missingFacets": [],
                "retrievalTrace": [],
            }
        retrieval_step = _retrieval_step_payload(
            title="Assistant retrieval trace", problem=problem, ret=ret
        )
        steps.append(retrieval_step)
        sources = ret.get("sources") or {}
        patient = pinned or "No structured case snapshot in assistant mode."
        if not ret.get("errored") and sources:
            parent_context = pipeline.allocate_parent_context(sources)
            context = pipeline.context_text(sources, parent_context)
            facets_json = json.dumps(
                [
                    {"name": facet.get("name"), "query": facet.get("query")}
                    for facet in problem.get("facets") or []
                ],
                ensure_ascii=False,
            )
            k = int(problem.get("max_items", 6) or 6)
            answer_prompt = pipeline.build_answer_prompt(
                problem["title"],
                patient,
                facets_json,
                context,
                k,
                {},
                ret.get("gateZone"),
            )
            answer_max_tokens = 600 + 80 * k
            steps.append(
                {
                    "kind": "prompt",
                    "phase": "assistant_answer",
                    "title": "Assistant answer prompt (guideline-grounded)",
                    "gateZone": ret.get("gateZone"),
                    "grayGuardApplied": ret.get("gateZone") == "gray",
                    "prompt": answer_prompt,
                    "outbound": _preview(
                        provider,
                        answer_prompt,
                        max_tokens=answer_max_tokens,
                        model=model,
                        reasoning_effort=reasoning_effort,
                        phase="assistant_answer",
                    ),
                    "maxTokens": answer_max_tokens,
                }
            )
        else:
            steps.append(
                {
                    "kind": "note",
                    "phase": "assistant_answer",
                    "title": "No guideline sources retrieved",
                    "text": "answer_problem returns without calling the LLM; the general fallback prompt below would be used.",
                }
            )
        evidence_context = "\n".join(
            f"[{pipeline._cite(source).get('id')}] {source.get('section')} p.{source.get('page')}\n"
            f"{pipeline._display_text(str(source.get('text') or '')[:400])}"
            for source in list(sources.values())[:6]
        )
        memory_text = assistant_service._memory_text(
            conversation, history[-8:], pinned
        )
        general_prompt = assistant_service.build_assistant_general_prompt(
            memory=memory_text,
            evidence=evidence_context
            or "No guideline passage contained a verified recommendation.",
            message=message,
        )
        steps.append(
            {
                "kind": "prompt",
                "phase": "assistant_general_fallback",
                "title": "Assistant general fallback prompt (only used if no verified items)",
                "prompt": general_prompt,
                "outbound": _preview(
                    provider,
                    general_prompt,
                    max_tokens=1000,
                    model=model,
                    reasoning_effort=reasoning_effort,
                    phase="assistant_general_fallback",
                ),
                "maxTokens": 1000,
            }
        )
        # Compaction preview (same thresholds as _compact_if_needed).
        window = (
            int(settings.colab_context_window)
            if provider == "colab"
            else models.GROQ_CONTEXT_WINDOW
        )
        messages_all = history
        through = int(conversation.get("summaryThrough") or 0)
        keep = assistant_service.COMPACT_KEEP_MESSAGES
        cutoff = len(messages_all) - keep
        transcript_tokens = assistant_service._approx_tokens(
            conversation.get("summary")
        ) + sum(
            assistant_service._approx_tokens(m.get("content"))
            for m in messages_all[through:]
        )
        would_compact = (
            cutoff > through + 1
            and transcript_tokens > window * assistant_service.COMPACT_AT_RATIO
        )
        if would_compact:
            compact_prompt = assistant_service.build_compaction_prompt(
                conversation, messages_all[through:cutoff]
            )
            steps.append(
                {
                    "kind": "prompt",
                    "phase": "compaction",
                    "title": "Conversation compaction summary prompt (runs after the answer)",
                    "prompt": compact_prompt,
                    "outbound": _preview(
                        provider,
                        compact_prompt,
                        max_tokens=350,
                        model=model,
                        reasoning_effort=reasoning_effort,
                        phase="compaction",
                    ),
                    "maxTokens": 350,
                    "note": f"Would compact {cutoff - through} older message(s); keeps the latest {keep}.",
                }
            )
        else:
            steps.append(
                {
                    "kind": "note",
                    "phase": "compaction",
                    "title": "Compaction not triggered",
                    "text": (
                        f"Compaction runs after the answer only when messages exceed the keep window "
                        f"(cutoff > {through + 1}) and transcript tokens exceed "
                        f"{int(assistant_service.COMPACT_AT_RATIO * 100)}% of the {window}-token window."
                    ),
                }
            )
        network_calls = _network_calls(dry)
    return {
        "provider": provider,
        "model": model,
        "reasoningEffort": reasoning_effort,
        "conversationId": body.conversationId,
        "toolPreview": tool_preview,
        "queries": queries,
        "pinnedFacts": pinned,
        "memoryText": memory_text,
        "steps": steps,
        "networkCalls": network_calls,
        "llmCalls": 0,
        "notes": notes,
    }
