"""Document chunking service (deterministic, page-bounded, verbatim)."""
from __future__ import annotations

from collections import Counter
from collections.abc import Awaitable, Callable
from typing import Any

from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import get_settings
from app.core.errors import AppError
from app.core.logging import get_logger
from app.rag import chunker, embed_tokens, evidence_eligibility, rec_adapters
from app.rag.embedder_profiles import embedding_identity, get_embedder_profile
from app.repositories import content
from app.repositories.common import new_id, now
from app.services import guidelines as guidelines_service
from app.services.inference import InferenceService

log = get_logger(__name__)
Progress = Callable[[int, str], Awaitable[None]]

_CARRY_RANK = {"indexed": 3, "accepted": 2, "rejected": 1}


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
    if previous.get("semanticStatus") == "done" and fields.get("semantic"):
        # Carried semantic summary is complete; the enrichment job can skip it.
        fields["semanticStatus"] = "done"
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
    plan.setdefault("pageByPage", False)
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
    page_method = strategy in chunker.PAGE_CHUNKER_METHODS
    token_sized = structure_v3 or page_method
    max_tokens = int(plan.get("maxTokens") or settings.chunk_max_tokens)
    # PubMedBERT and the BGE reranker are both capped at 512 tokens.
    max_tokens = max(100, min(max_tokens, 500))
    if token_sized:
        # Size units against the real embedder tokenizer and its max_seq_length
        # so no embedding input is silently truncated.
        counter = embed_tokens.get_token_counter(settings.embedding_model)
        # The inference server sets model.max_seq_length from the profile; cap
        # the chunker at the same declared limit (e.g. Qwen3 32768) instead of
        # the tokenizer's own 131072.
        try:
            profile_limit = int(
                get_embedder_profile(
                    getattr(settings, "embedding_profile", None)
                ).document_max_seq_length
            )
        except Exception:
            profile_limit = int(counter.max_seq_length)
        embedder_limit = max(32, min(int(counter.max_seq_length), profile_limit))
        candidates = chunker.chunk_pages(
            pages,
            max_tokens=max_tokens,
            plan=plan,
            document=document,
            count_tokens=counter.count,
            embedder_limit=embedder_limit,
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
    # Semantic summaries are optional and run as a separate non-blocking ARQ
    # job after chunking sets the document to review; chunking itself stays
    # 100% deterministic and never calls the LLM.
    semantic_enabled = bool(settings.chunk_semantic_enabled)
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
        page_by_page = bool(plan.get("pageByPage"))
        if strategy in chunker.PAGE_CHUNKER_METHODS:
            plan_strategy = strategy
        elif page_by_page:
            plan_strategy = "page_by_page"
        else:
            plan_strategy = plan.get("strategy", "page_bounded")
        metadata = {
            "verbatim": True,
            "chunker": "deterministic",
            "planStrategy": plan_strategy,
            "planSource": document.get("planSource"),
        }
        if page_by_page:
            metadata["pageByPage"] = True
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
        if (
            semantic_enabled
            and not is_parent
            and doc["evidenceEligible"] is True
        ):
            doc["semanticStatus"] = "pending"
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
        chunker.CHUNKER_VERSION_V3 if token_sized else chunker.CHUNKER_VERSION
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
        semantic_enabled=semantic_enabled,
    )
    return len(docs)
