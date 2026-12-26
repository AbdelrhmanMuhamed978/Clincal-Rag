"""Document chunking service (deterministic, page-bounded, verbatim)."""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Awaitable, Callable
from typing import Any

from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import get_settings
from app.core.errors import AppError
from app.core.logging import get_logger
from app.rag import chunker, embed_tokens, evidence_eligibility, rec_adapters
from app.rag.embedder_profiles import embedding_identity
from app.repositories import content
from app.repositories.common import new_id, now
from app.services import guidelines as guidelines_service
from app.services.inference import InferenceService, resolve_aux_provider

log = get_logger(__name__)
Progress = Callable[[int, str], Awaitable[None]]

_CARRY_RANK = {"indexed": 3, "accepted": 2, "rejected": 1}

SEMANTIC_PROMPT = """For each numbered guideline passage, write one short sentence
(max 30 words) stating its clinical meaning: condition, drug/regimen, dose,
recommendation strength when present. Also copy the population only when the
passage states one (for example "adults", "children", "pregnancy", "severe
disease"); otherwise use an empty string. Never invent facts.
Return ONLY JSON:
{{"summaries": [{{"index": 1, "semantic": "...", "population": "..."}}]}}

Passages:
{passages}
"""

_POPULATION_ALLOWED = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ,-/()+.&"
)


def _clean_population(value: Any) -> str:
    text = " ".join(str(value or "").split())
    if not text or len(text) > 80 or not set(text) <= _POPULATION_ALLOWED:
        return ""
    return text


def _carry_rank(chunk: dict[str, Any]) -> int:
    if chunk.get("indexStatus") == "indexed":
        return 3
    return _CARRY_RANK.get(str(chunk.get("status")), 0)


def _carry_fields(
    previous: dict[str, Any],
    current: dict[str, Any],
    embedding_model: str,
    embedding_hash: str,
) -> dict[str, Any]:
    """Preserve a human review decision when rebuilt chunk text is unchanged.

    Fresh semantics from this run win; carried values fill only empty fields.
    """
    fields: dict[str, Any] = {
        "status": previous.get("status"),
        "reviewedBy": previous.get("reviewedBy"),
        "reviewedAt": previous.get("reviewedAt"),
    }
    for key in ("strength", "population", "semantic"):
        if not current.get(key) and previous.get(key):
            fields[key] = previous[key]
    if (
        previous.get("indexStatus") == "indexed"
        and previous.get("embedding")
        and previous.get("embeddingModel") == embedding_model
        and previous.get("embeddingHash") == embedding_hash
    ):
        fields.update(
            {
                "embedding": previous["embedding"],
                "embeddingModel": previous.get("embeddingModel"),
                "embeddingDim": previous.get("embeddingDim"),
                "indexStatus": "indexed",
                "indexedAt": previous.get("indexedAt"),
            }
        )
    return fields


async def _semantic_summaries(
    db: AsyncDatabase,
    *,
    document: dict[str, Any],
    inference: InferenceService,
    chunks: list[dict[str, Any]],
    limit: int,
    progress: Progress | None,
) -> int:
    """Best-effort clinical meaning per chunk. Never blocks or rewrites text."""
    provider, model = await resolve_aux_provider(
        db, str(document["workspaceId"]), inference
    )
    if not provider:
        return 0
    targets = chunks[:limit]
    done = 0
    batch_size = 8
    for start in range(0, len(targets), batch_size):
        batch = targets[start : start + batch_size]
        passages = "\n\n".join(
            f"[{index + 1}] {str(chunk.get('text') or '')[:600]}"
            for index, chunk in enumerate(batch)
        )
        try:
            raw = await inference.generate(
                provider=provider,
                prompt=SEMANTIC_PROMPT.format(passages=passages),
                max_tokens=800 if provider == "colab" else 4000,
                temperature=0.0,
                model=model if provider in {"external", "groq"} else None,
                meta={},
            )
            data = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
            summaries = data.get("summaries") or []
            for item in summaries:
                index = int(item.get("index") or 0) - 1
                text = str(item.get("semantic") or "").strip()
                if 0 <= index < len(batch) and text:
                    batch[index]["semantic"] = text[:400]
                    population = _clean_population(item.get("population"))
                    if population:
                        batch[index]["population"] = population
                    done += 1
        except Exception as exc:
            log.warning(
                "chunk_semantic_failed",
                document_id=document["_id"],
                error=str(exc),
            )
        if progress:
            await progress(
                45 + int(min(1.0, (start + len(batch)) / max(len(targets), 1)) * 10),
                f"Semantic enrichment {min(start + len(batch), len(targets))}/{len(targets)}",
            )
    return done


def count_recommendation_matches(text: str) -> tuple[int, str]:
    """Best recommendation-match count on one page across all adapters."""
    best_name = ""
    best_count = 0
    for name, adapter in rec_adapters.ADAPTERS.items():
        count = len(adapter.find(text))
        if count > best_count:
            best_name, best_count = name, count
    return best_count, best_name


def guard_exclude_pages(
    pages: list[dict[str, Any]],
    exclude_pages: Any,
    *,
    human_decision: bool = False,
    min_matches: int = 2,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Drop LLM-suggested exclusions for pages that contain recommendations.

    The document-profile LLM may suggest ``excludePages``, but a page with at
    least ``min_matches`` recommendation matches is never excluded without an
    explicit human decision (a manually saved chunking plan).
    """
    requested = sorted(
        {int(value) for value in (exclude_pages or []) if int(value) > 0}
    )
    if human_decision or not requested:
        return requested, []
    by_page = {
        int(page.get("page") or 0): str(page.get("text") or "") for page in pages
    }
    kept: list[int] = []
    rejected: list[dict[str, Any]] = []
    for page_number in requested:
        text = by_page.get(page_number)
        if text is None:
            kept.append(page_number)
            continue
        matches, adapter = count_recommendation_matches(text)
        if matches >= min_matches:
            rejected.append(
                {"page": page_number, "matches": matches, "adapter": adapter}
            )
            continue
        kept.append(page_number)
    return kept, rejected


async def chunk_document(
    db: AsyncDatabase,
    *,
    document: dict[str, Any],
    pages: list[dict[str, Any]],
    progress: Progress | None = None,
    plan: dict[str, Any] | None = None,
    inference: InferenceService | None = None,
) -> int:
    settings = get_settings()
    if not pages:
        raise AppError("No extracted pages are available; parse the document first")

    if progress:
        await progress(10, "Splitting pages into candidate chunks")
    plan = dict(plan or {})
    plan.setdefault(
        "boilerplateBandRatio", settings.chunk_boilerplate_band_ratio
    )
    plan.setdefault("boilerplateMinPages", settings.chunk_boilerplate_min_pages)
    plan.setdefault(
        "boilerplatePageRatio", settings.chunk_boilerplate_page_ratio
    )
    plan.setdefault("structureEnabled", settings.chunk_structure_enabled)
    plan.setdefault("chunkerStrategy", settings.chunker_strategy)
    plan.setdefault("targetTokens", settings.chunk_target_tokens)
    plan.setdefault(
        "embeddingHeaderContent",
        getattr(settings, "embedding_header_content", "basic"),
    )
    if plan.get("excludePages"):
        human_decision = (
            str(document.get("planSource") or "").strip().lower() == "manual"
        )
        guarded, rejected_pages = guard_exclude_pages(
            pages,
            plan.get("excludePages"),
            human_decision=human_decision,
        )
        if rejected_pages:
            log.warning(
                "exclude_pages_guard_kept",
                document_id=document.get("_id"),
                plan_source=document.get("planSource"),
                pages=rejected_pages,
            )
        plan["excludePages"] = guarded
    strategy = str(
        plan.get("chunkerStrategy") or chunker.PAGE_BOUNDED_V2_STRATEGY
    ).strip().lower()
    structure_v3 = strategy in chunker.STRUCTURE_V3_STRATEGIES
    max_tokens = int(plan.get("maxTokens") or settings.chunk_max_tokens)
    # PubMedBERT and the BGE reranker are both capped at 512 tokens.
    max_tokens = max(100, min(max_tokens, 500))
    if structure_v3:
        # Size units against the real embedder tokenizer and its max_seq_length
        # so no embedding input is silently truncated.
        counter = embed_tokens.get_token_counter(settings.embedding_model)
        candidates = chunker.chunk_pages(
            pages,
            max_tokens=max_tokens,
            plan=plan,
            document=document,
            count_tokens=counter.count,
            embedder_limit=counter.max_seq_length,
        )
    else:
        candidates = chunker.chunk_pages(pages, max_tokens=max_tokens, plan=plan)
    # v3 units are labelled inside chunk_pages; legacy v2 chunks are labelled
    # here so every stored unit carries evidenceEligible/nonEvidenceType.
    evidence_eligibility.annotate_units(candidates, pages)
    if settings.chunk_context_headers:
        header_content = chunker.normalize_header_content(
            plan.get("embeddingHeaderContent", "basic")
        )
        for chunk in candidates:
            chunk["contextHeader"] = chunker.context_header(
                document, chunk, content=header_content
            )
    semantic_enabled = bool(
        plan.get("semantic")
        or (settings.chunk_semantic_enabled and inference is not None)
    )
    semantics = 0
    if semantic_enabled and inference is not None:
        # Parent context units are stored, not embedded or summarised.
        semantic_targets = [
            chunk for chunk in candidates if chunk.get("unitType") != "parent"
        ]
        semantics = await _semantic_summaries(
            db,
            document=document,
            inference=inference,
            chunks=semantic_targets,
            limit=int(
                plan.get("semanticMaxChunks") or settings.chunk_semantic_max_chunks
            ),
            progress=progress,
        )
    accepted: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    duplicates = 0
    rejected = 0
    for chunk in candidates:
        if not chunk.get("verbatim"):
            rejected += 1
            continue
        if chunk.get("unitType") != "parent":
            key = chunker.content_hash(chunker.normalize(chunk["text"]))
            if key in seen_hashes:
                duplicates += 1
                continue
            seen_hashes.add(key)
        accepted.append(chunk)
    if not accepted:
        raise AppError("Chunker produced no verbatim chunks for this document")

    previous_states: dict[str, dict[str, Any]] = {}
    for old in await content.all_chunks_for_document(
        db, document["workspaceId"], document["_id"]
    ):
        if old.get("status") in {"pending", "deleted"}:
            continue
        key = old.get("contentHash") or chunker.content_hash(old.get("text", ""))
        current = previous_states.get(key)
        if current is None or _carry_rank(old) > _carry_rank(current):
            previous_states[key] = old

    if settings.chunker_llm_enabled:
        log.info("chunker_llm_skipped", reason="deterministic mode is the default")

    if progress:
        await progress(55, "Validating chunk text against source pages")

    # Parent context units get their stored ids first so every rec/child/table
    # unit can point at them with parentId.
    parent_ids: dict[str, str] = {}
    for chunk in accepted:
        if chunk.get("unitType") == "parent" and chunk.get("parentKey"):
            parent_ids[str(chunk["parentKey"])] = new_id()

    docs: list[dict[str, Any]] = []
    carried = 0
    for index, chunk in enumerate(accepted):
        is_parent = chunk.get("unitType") == "parent"
        text = chunk["text"]
        text_hash = chunker.content_hash(text)
        metadata = {
            "verbatim": True,
            "chunker": "deterministic",
            "planStrategy": plan.get("strategy", "page_bounded"),
            "planSource": document.get("planSource"),
        }
        if chunk.get("table"):
            metadata.update(
                {
                    "table": True,
                    "tableBBox": chunk.get("tableBBox"),
                    "tableRows": chunk.get("tableRows"),
                }
            )
        if chunk.get("recommendation") is not None:
            metadata.update(
                {
                    "recommendation": chunk["recommendation"],
                    "grade": chunk.get("grade"),
                }
            )
        if chunk.get("gradeSystem"):
            metadata["gradeSystem"] = chunk["gradeSystem"]
        chunker_version = str(
            chunk.get("chunkerVersion") or chunker.CHUNKER_VERSION
        )
        doc: dict[str, Any] = {
            "workspaceId": document["workspaceId"],
            "documentId": document["_id"],
            "page": int(chunk["page"]),
            "section": chunk.get("section"),
            "text": text,
            "contextHeader": chunk.get("contextHeader") or "",
            "semantic": chunk.get("semantic") or "",
            "tableContext": chunk.get("tableContext") or "",
            "embeddingText": "" if is_parent else chunker.embedding_text(chunk),
            "boilerplateKeys": list(chunk.get("boilerplateKeys") or []),
            "chunkerVersion": chunker_version,
            "chunkIndex": index,
            "status": "accepted" if is_parent else "pending",
            "strength": chunk.get("grade") or "",
            "population": chunk.get("population") or "",
            "society": document.get("society", ""),
            "year": document.get("year"),
            "guidelineStatus": document.get("guidelineStatus", "final"),
            "documentType": document.get("documentType") or "guideline",
            "version": document.get("version") or "",
            "publicationDate": document.get("publicationDate"),
            "superseded": bool(
                document.get("superseded") or document.get("supersededBy")
            ),
            "metadata": metadata,
            "contentHash": text_hash,
            "embedding": None,
            "embeddingModel": None,
            "embeddingDim": None,
            "indexStatus": "not_indexed",
            "indexedAt": None,
            "reviewedBy": None,
            "reviewedAt": None,
            "createdAt": now(),
        }
        if chunk.get("sectionPath"):
            doc["sectionPath"] = list(chunk["sectionPath"])
        doc["evidenceEligible"] = bool(chunk.get("evidenceEligible", True))
        doc["nonEvidenceType"] = chunk.get("nonEvidenceType")
        for field in (
            "unitType",
            "pageStart",
            "pageEnd",
            "bboxes",
            "boundaryReason",
            "flags",
            "alsoOnPages",
        ):
            value = chunk.get(field)
            if value is not None:
                doc[field] = value
        if is_parent:
            doc["_id"] = parent_ids.get(str(chunk.get("parentKey") or "")) or new_id()
            doc["parentId"] = None
            doc["embed"] = False
        else:
            parent_key = chunk.get("parentKey")
            if parent_key is None:
                parent_key = chunk.get("parentId")
            if parent_key is not None:
                doc["parentId"] = parent_ids.get(str(parent_key))
            elif chunk.get("unitType"):
                doc["parentId"] = None
            if chunk.get("unitType"):
                doc["embed"] = True
        previous = previous_states.get(text_hash)
        if previous and not is_parent:
            doc.update(
                _carry_fields(
                    previous,
                    doc,
                    settings.embedding_model,
                    chunker.content_hash(
                        embedding_identity(getattr(settings, "embedding_profile", None))
                        + chunker.embedding_input(
                            doc,
                            include_header=settings.embedding_include_header,
                            include_semantic=getattr(
                                settings, "semantic_in_vector", False
                            ),
                        )
                    ),
                )
            )
            carried += 1
        docs.append(doc)

    await content.delete_chunks_for_document(
        db, document["workspaceId"], document["_id"]
    )
    await content.insert_chunks(db, docs)
    active_version = (
        chunker.CHUNKER_VERSION_V3 if structure_v3 else chunker.CHUNKER_VERSION
    )
    await content.set_active_chunker_version(
        db,
        workspace_id=document["workspaceId"],
        document_id=document["_id"],
        version=active_version,
    )
    try:
        await guidelines_service.rebuild_document_glossary(
            db,
            document=document,
            pages=pages,
            rebuild_source="chunking",
        )
    except Exception:
        log.exception(
            "guideline_glossary_rebuild_failed", document_id=document["_id"]
        )
    if progress:
        await progress(80, f"Stored {len(docs)} chunks for review")
    unit_counts = Counter(
        str(doc.get("unitType") or "chunk") for doc in docs
    )
    non_evidence = sum(1 for doc in docs if not doc.get("evidenceEligible", True))
    log.info(
        "document_chunked",
        document_id=document["_id"],
        chunker_strategy=strategy,
        active_chunker_version=active_version,
        unit_counts=dict(unit_counts),
        non_evidence=non_evidence,
        candidates=len(candidates),
        accepted=len(docs),
        rejected=rejected,
        duplicates=duplicates,
        carried_review=carried,
        semantic=semantics,
    )
    return len(docs)
