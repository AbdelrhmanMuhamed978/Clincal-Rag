"""RAG orchestration: Atlas retrieval + model provider + code verification."""
from __future__ import annotations

import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

from pymongo.asynchronous.database import AsyncDatabase

from app.core import metrics as METRICS
from app.core.config import get_settings
from app.core.errors import AppError
from app.core.logging import get_logger
from app.core.security import sha256_hex
from app.rag import case_snapshot as CS
from app.rag import drug_plane, phi, pipeline, query_expansion
from app.rag import facts as F
from app.rag import model_registry as models
from app.rag.case_snapshot import CaseSnapshot
from app.repositories import content
from app.repositories import runs as runs_repo
from app.repositories import workspaces as workspaces_repo
from app.services import guidelines as guidelines_service
from app.services.inference import InferenceError, InferenceService, get_inference_service
from app.services.workspaces import default_config

log = get_logger(__name__)
Emit = Callable[[str], Awaitable[None]]


#: Unit types that may appear as retrieval hits. Parent units are context
#: only (stored, never embedded); legacy chunks have no unitType at all and
#: manually merged review chunks stay retrievable.
RETRIEVABLE_UNIT_TYPES = frozenset({"rec", "child", "table", "merged"})

NON_EVIDENCE_POLICIES = frozenset({"exclude", "index_but_filter", "include"})


def honest_gate_status(
    gate_zone: str | None,
    *,
    reranker_enabled: bool = True,
    rerank_failed: bool = False,
    chunk_count: int = 0,
) -> str:
    """Honest retrieval gate status.

    RRF order without a reranker is NEVER reported as "pass": it is
    ``reranker_disabled_uncalibrated``. Zero returned chunks are
    ``insufficient_evidence`` rather than a calibrated pass.
    """
    if not reranker_enabled:
        return "reranker_disabled_uncalibrated"
    if rerank_failed:
        return "rerank_failed_uncalibrated"
    if gate_zone == "hard_reject":
        return "reject"
    if chunk_count == 0:
        return "insufficient_evidence"
    if gate_zone == "gray":
        return "gray"
    if gate_zone == "uncalibrated":
        return "uncalibrated"
    return "pass"


def normalize_non_evidence_policy(value: Any) -> str:
    policy = str(value or "exclude").strip().lower()
    return policy if policy in NON_EVIDENCE_POLICIES else "exclude"


def _resolved_non_evidence_policy(policy: str | None = None) -> str:
    if policy is not None:
        return normalize_non_evidence_policy(policy)
    try:
        configured = getattr(get_settings(), "non_evidence_policy", "exclude")
    except Exception:
        configured = "exclude"
    return normalize_non_evidence_policy(configured)


def _not_retrievable_reason(
    doc: dict[str, Any],
    active_chunker_version: str | None = None,
    *,
    non_evidence_policy: str | None = None,
) -> str:
    """Why a chunk row cannot be a retrieval hit ("" when it can)."""
    if doc.get("superseded"):
        return "superseded"
    if doc.get("indexStatus") != "indexed":
        return "not_indexed"
    if (
        _resolved_non_evidence_policy(non_evidence_policy) != "include"
        and doc.get("evidenceEligible") is False
    ):
        return "non_evidence"
    unit_type = str(doc.get("unitType") or "").strip()
    if unit_type == "parent":
        return "parent_unit"
    if unit_type and unit_type not in RETRIEVABLE_UNIT_TYPES:
        return f"unit_type_{unit_type}"
    active = str(active_chunker_version or "").strip()
    if not active:
        return ""
    chunk_version = str(doc.get("chunkerVersion") or "").strip()
    if chunk_version:
        return "" if chunk_version == active else "inactive_chunker_version"
    # Chunks written before versioning existed count as the v2 generation.
    return "" if active == "2" else "inactive_chunker_version"


def retrievable(
    doc: dict[str, Any],
    active_chunker_version: str | None = None,
    *,
    non_evidence_policy: str | None = None,
) -> bool:
    """Only live, indexed child/rec/table hits of the active chunker generation.

    Parent context units (``unitType == "parent"``) are never embedded, and a
    document may only be searched through the chunker version recorded in its
    ``activeChunkerVersion``. Legacy documents without that field stay open.
    Under NON_EVIDENCE_POLICY=exclude/index_but_filter, units labelled
    ``evidenceEligible == False`` can never be retrieval hits.
    """
    return not _not_retrievable_reason(
        doc, active_chunker_version, non_evidence_policy=non_evidence_policy
    )


def build_retrieval_filter(
    workspace_id: str,
    include_draft: bool,
    *,
    unit_types: list[str] | tuple[str, ...] | None = None,
    parent_id: str | None = None,
    section_path: str | None = None,
    non_evidence_policy: str | None = None,
) -> dict[str, Any]:
    """Atlas Vector Search filter: workspace/status always, unit filters optional."""
    status: Any = {"$in": ["final", "draft"]} if include_draft else "final"
    query: dict[str, Any] = {
        "workspaceId": workspace_id,
        "indexStatus": "indexed",
        "guidelineStatus": status,
    }
    if _resolved_non_evidence_policy(non_evidence_policy) != "include":
        # Explicit boolean: legacy chunks are backfilled to true before this
        # filter is enabled, so we never rely on $ne matching missing fields.
        query["evidenceEligible"] = True
    types = [str(value) for value in (unit_types or []) if str(value)]
    if types:
        query["unitType"] = types[0] if len(types) == 1 else {"$in": types}
    if parent_id:
        query["parentId"] = str(parent_id)
    if section_path:
        query["sectionPath"] = str(section_path)
    return query


def expand_to_parent(
    hit: dict[str, Any], parent: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Return a copy of ``hit`` with its parent section attached as context.

    The child hit (chunk_id, text, page, bbox) is untouched so citations,
    highlights and the verifier stay scoped to the child unit; only
    ``parent_text`` and parent page bounds are added for drafter/judge context.
    """
    expanded = dict(hit)
    if not parent:
        return expanded
    expanded["parent_text"] = str(parent.get("text") or "")
    expanded["parent_page_start"] = parent.get("pageStart") or parent.get("page")
    expanded["parent_page_end"] = parent.get("pageEnd") or parent.get("page")
    return expanded


def _cosine(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    norm = (sum(a * a for a in left) ** 0.5) * (sum(b * b for b in right) ** 0.5)
    return dot / norm if norm else 0.0


def _section_cap_trace(
    results: list[dict[str, Any]], cap: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep at most `cap` chunks per (document, section) and report drops."""
    if cap <= 0:
        return list(results), []
    counts: dict[tuple[str, str], int] = {}
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for result in results:
        key = (str(result.get("document_id")), str(result.get("section")))
        if counts.get(key, 0) >= cap:
            dropped.append(
                {
                    "id": str(result.get("chunk_id")),
                    "score": float(result.get("rerank_score") or 0.0),
                    "reason": "section_cap",
                }
            )
            continue
        counts[key] = counts.get(key, 0) + 1
        kept.append(result)
    return kept, dropped


def _section_cap(
    results: list[dict[str, Any]], cap: int
) -> list[dict[str, Any]]:
    """Keep at most `cap` chunks per (document, section)."""
    return _section_cap_trace(results, cap)[0]


def _mmr_select(
    results: list[dict[str, Any]],
    vectors: dict[str, list[float]],
    k: int,
    lambda_: float,
) -> list[dict[str, Any]]:
    """Maximal marginal relevance over rerank scores and chunk embeddings.

    Rerank logits are min-max normalized first so relevance and cosine
    similarity are on the same 0..1 scale.
    """
    if k <= 0 or not results:
        return []
    scores = [float(item.get("rerank_score") or 0.0) for item in results]
    low, high = min(scores), max(scores)
    span = high - low

    def relevance(item: dict[str, Any]) -> float:
        return (float(item.get("rerank_score") or 0.0) - low) / span if span else 1.0

    selected: list[dict[str, Any]] = []
    remaining = list(results)
    while remaining and len(selected) < k:
        best = None
        best_value = float("-inf")
        for candidate in remaining:
            similarity = 0.0
            vector = vectors.get(str(candidate.get("chunk_id")))
            if selected and vector:
                similarity = max(
                    (
                        _cosine(vector, vectors[str(item.get("chunk_id"))])
                        for item in selected
                        if vectors.get(str(item.get("chunk_id")))
                    ),
                    default=0.0,
                )
            value = lambda_ * relevance(candidate) - (1.0 - lambda_) * similarity
            if value > best_value:
                best, best_value = candidate, value
        if best is None:
            break
        selected.append(best)
        remaining.remove(best)
    return selected


_TABLE_PAGE_MARKER = re.compile(
    r"table\s*\(page\s*\d+\)(\s*\(continued\))?", re.IGNORECASE
)


def _evidence_key(text: str) -> str:
    """Normalized signature that ignores table page markers and punctuation."""
    lowered = _TABLE_PAGE_MARKER.sub(" ", str(text or "").lower())
    return re.sub(r"[\W_]+", " ", lowered).strip()


def _dedupe_evidence_trace(
    results: list[dict[str, Any]], *, per_page: int = 3
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Drop repeated fragments (same table extracted twice) and thin out pages."""
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    keys: list[str] = []
    page_counts: dict[tuple[str, str], int] = {}
    for result in results:
        key = _evidence_key(result.get("text") or "")
        if not key:
            dropped.append(
                {
                    "id": str(result.get("chunk_id")),
                    "score": float(result.get("rerank_score") or 0.0),
                    "reason": "empty_text",
                }
            )
            continue
        if any(
            key == other or (len(key) > 160 and (key in other or other in key))
            for other in keys
        ):
            dropped.append(
                {
                    "id": str(result.get("chunk_id")),
                    "score": float(result.get("rerank_score") or 0.0),
                    "reason": "duplicate_text",
                }
            )
            continue
        page_key = (str(result.get("document_id")), str(result.get("page")))
        if page_counts.get(page_key, 0) >= per_page:
            dropped.append(
                {
                    "id": str(result.get("chunk_id")),
                    "score": float(result.get("rerank_score") or 0.0),
                    "reason": "page_limit",
                }
            )
            continue
        keys.append(key)
        page_counts[page_key] = page_counts.get(page_key, 0) + 1
        kept.append(result)
    return kept, dropped


def _dedupe_evidence(
    results: list[dict[str, Any]], *, per_page: int = 3
) -> list[dict[str, Any]]:
    """Drop repeated fragments (same table extracted twice) and thin out pages."""
    return _dedupe_evidence_trace(results, per_page=per_page)[0]


class AtlasRetriever:
    """Workspace-scoped Atlas Vector Search, optional Atlas Search and reranking."""

    def __init__(
        self,
        *,
        db: AsyncDatabase,
        inference: InferenceService,
        workspace_id: str,
        include_draft: bool,
        min_score: float,
        top_k: int,
        num_candidates: int | None = None,
        candidate_limit: int | None = None,
        unit_types: list[str] | tuple[str, ...] | None = None,
        parent_id: str | None = None,
        section_path: str | None = None,
    ) -> None:
        self.db = db
        self.inference = inference
        self.workspace_id = workspace_id
        self.include_draft = include_draft
        self.min_score = min_score
        self.top_k = max(1, min(top_k, 20))
        self.num_candidates = num_candidates
        self.candidate_limit = candidate_limit
        self.unit_types = tuple(str(t) for t in (unit_types or ()) if str(t))
        self.parent_id = parent_id
        self.section_path = section_path

    def _non_evidence_policy(self) -> str:
        return _resolved_non_evidence_policy()

    def _filter(self) -> dict[str, Any]:
        return build_retrieval_filter(
            self.workspace_id,
            self.include_draft,
            unit_types=self.unit_types,
            parent_id=self.parent_id,
            section_path=self.section_path,
            non_evidence_policy=self._non_evidence_policy(),
        )

    def _text_filter_clauses(self) -> list[dict[str, Any]]:
        filters: list[dict[str, Any]] = [
            {"equals": {"path": "workspaceId", "value": self.workspace_id}},
            {"equals": {"path": "indexStatus", "value": "indexed"}},
        ]
        if not self.include_draft:
            filters.append(
                {"equals": {"path": "guidelineStatus", "value": "final"}}
            )
        if self.unit_types:
            filters.append(
                {"in": {"path": "unitType", "value": list(self.unit_types)}}
            )
        if self.parent_id:
            filters.append(
                {"equals": {"path": "parentId", "value": self.parent_id}}
            )
        if self.section_path:
            filters.append(
                {"equals": {"path": "sectionPath", "value": self.section_path}}
            )
        if self._non_evidence_policy() != "include":
            filters.append(
                {"equals": {"path": "evidenceEligible", "value": True}}
            )
        return filters

    async def _active_versions(
        self, document_ids: set[str]
    ) -> dict[str, str]:
        ids = sorted(value for value in document_ids if value)
        if not ids:
            return {}
        rows = await self.db.documents.find(
            {"_id": {"$in": ids}, "workspaceId": self.workspace_id},
            {"activeChunkerVersion": 1},
        ).to_list(length=None)
        return {
            str(row.get("_id")): str(row.get("activeChunkerVersion") or "")
            for row in rows
        }

    async def expand_to_parent(self, hit: dict[str, Any]) -> dict[str, Any]:
        """Single-hit helper: attach the stored parent section as context.

        Returns a copy; the child hit stays the citation/highlight/verifier
        target. With PARENT_EXPANSION off the hit is returned unchanged.
        """
        settings = get_settings()
        if not bool(getattr(settings, "parent_expansion", True)):
            return dict(hit)
        parent_id = str(hit.get("parent_id") or "")
        if not parent_id:
            return dict(hit)
        row = await self.db.chunks.find(
            {
                "_id": parent_id,
                "workspaceId": self.workspace_id,
                "unitType": "parent",
            },
            {"text": 1, "pageStart": 1, "pageEnd": 1, "page": 1},
        ).to_list(length=1)
        return expand_to_parent(hit, row[0] if row else None)

    async def _expand_parents(
        self, results: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Fetch parent context by parentId (parents are stored, not embedded)."""
        settings = get_settings()
        if not bool(getattr(settings, "parent_expansion", True)):
            return results
        parent_ids = sorted(
            {str(item.get("parent_id")) for item in results if item.get("parent_id")}
        )
        if not parent_ids:
            return results
        rows = await self.db.chunks.find(
            {
                "_id": {"$in": parent_ids},
                "workspaceId": self.workspace_id,
                "unitType": "parent",
            },
            {"text": 1, "pageStart": 1, "pageEnd": 1, "page": 1},
        ).to_list(length=None)
        by_id = {str(row.get("_id")): row for row in rows}
        return [
            expand_to_parent(item, by_id.get(str(item.get("parent_id") or "")))
            for item in results
        ]

    async def _vector_search(self, query_vector: list[float]) -> list[dict[str, Any]]:
        settings = get_settings()
        num_candidates = self.num_candidates or settings.vector_num_candidates
        candidate_limit = self.candidate_limit or settings.vector_candidate_limit
        stage = {
            "$vectorSearch": {
                "index": settings.vector_index_name,
                "path": "embedding",
                "queryVector": query_vector,
                "numCandidates": num_candidates,
                "limit": candidate_limit,
                "filter": self._filter(),
            }
        }
        project = {
            "$project": {
                "_id": 1,
                "workspaceId": 1,
                "documentId": 1,
                "page": 1,
                "section": 1,
                "text": 1,
                "strength": 1,
                "population": 1,
                "society": 1,
                "year": 1,
                "guidelineStatus": 1,
                "documentType": 1,
                "indexStatus": 1,
                "superseded": 1,
                "version": 1,
                "publicationDate": 1,
                "metadata": 1,
                "contextHeader": 1,
                "semantic": 1,
                "embeddingText": 1,
                "embedding": 1,
                "chunkerVersion": 1,
                "unitType": 1,
                "parentId": 1,
                "sectionPath": 1,
                "pageStart": 1,
                "pageEnd": 1,
                "bboxes": 1,
                "boundaryReason": 1,
                "flags": 1,
                "evidenceEligible": 1,
                "nonEvidenceType": 1,
            }
        }
        try:
            cursor = await self.db.chunks.aggregate([stage, project])
            return await cursor.to_list(length=candidate_limit)
        except Exception as exc:
            raise pipeline.BackendError(
                "Vector search failed. Confirm the Atlas Local image is running and "
                "the chunks_vector index is queryable."
            ) from exc

    async def _text_search(self, query: str) -> list[dict[str, Any]]:
        settings = get_settings()
        candidate_limit = self.candidate_limit or settings.vector_candidate_limit
        if not settings.hybrid_search_enabled:
            return []
        filters = self._text_filter_clauses()
        paths = ["text", "section", "title"]
        if bool(getattr(settings, "semantic_in_text_index", False)):
            paths.append("semantic")
        compound: dict[str, Any] = {
            "must": [{"text": {"query": query, "path": paths}}],
            "filter": filters,
        }
        stage = {
            "$search": {
                "index": settings.text_index_name,
                "compound": compound,
            }
        }
        project = {
            "$project": {
                "_id": 1,
                "workspaceId": 1,
                "documentId": 1,
                "page": 1,
                "section": 1,
                "text": 1,
                "strength": 1,
                "population": 1,
                "society": 1,
                "year": 1,
                "guidelineStatus": 1,
                "documentType": 1,
                "indexStatus": 1,
                "superseded": 1,
                "version": 1,
                "publicationDate": 1,
                "metadata": 1,
                "contextHeader": 1,
                "semantic": 1,
                "embeddingText": 1,
                "embedding": 1,
                "chunkerVersion": 1,
                "unitType": 1,
                "parentId": 1,
                "sectionPath": 1,
                "pageStart": 1,
                "pageEnd": 1,
                "bboxes": 1,
                "boundaryReason": 1,
                "flags": 1,
                "evidenceEligible": 1,
                "nonEvidenceType": 1,
            }
        }
        try:
            cursor = await self.db.chunks.aggregate([stage, project])
            return await cursor.to_list(length=candidate_limit)
        except Exception as exc:
            log.warning("atlas_text_search_failed", error=str(exc))
            return []

    async def retrieve(self, query: str, min_score: float | None = None) -> dict[str, Any]:
        settings = get_settings()
        variants = query_expansion.expand_query(query, max_variants=3)
        try:
            all_vectors = await self.inference.embed(
                variants,
                mode="query",
                embedder_id=getattr(settings, "embedding_profile", None),
            )
        except InferenceError as exc:
            raise pipeline.BackendError(str(exc)) from exc
        if not all_vectors:
            raise pipeline.BackendError("Embedding provider returned no vector")

        policy = self._non_evidence_policy()
        trace: dict[str, Any] = {
            "query": query,
            "variants": list(variants),
            "stages": {},
            "config": {
                "embedding_include_header": bool(
                    getattr(settings, "embedding_include_header", False)
                ),
                "semantic_in_vector": bool(
                    getattr(settings, "semantic_in_vector", False)
                ),
                "semantic_in_text_index": bool(
                    getattr(settings, "semantic_in_text_index", False)
                ),
                "parent_expansion": bool(
                    getattr(settings, "parent_expansion", True)
                ),
                "parent_expansion_budget_tokens": int(
                    getattr(settings, "parent_expansion_budget_tokens", 800)
                ),
                "mmr_enabled": bool(settings.mmr_enabled),
                "mmr_lambda": float(settings.mmr_lambda),
                "section_cap": int(settings.section_cap),
                "top_k": self.top_k,
                "min_score": float(self.min_score if min_score is None else min_score),
                "unit_types": list(self.unit_types),
                "parent_id": self.parent_id,
                "section_path": self.section_path,
                "non_evidence_policy": policy,
            },
        }

        vector_docs_by_id: dict[str, dict[str, Any]] = {}
        scores: dict[str, float] = {}
        vector_best: dict[str, dict[str, Any]] = {}
        vector_dropped: dict[str, str] = {}
        for variant_index, query_vector in enumerate(all_vectors):
            vector_docs = await self._vector_search(query_vector)
            for rank, doc in enumerate(vector_docs):
                key = str(doc["_id"])
                reason = _not_retrievable_reason(doc, non_evidence_policy=policy)
                if reason:
                    vector_dropped.setdefault(key, reason)
                    continue
                embedding = doc.get("embedding")
                similarity = (
                    _cosine(query_vector, embedding) if embedding else 0.0
                )
                previous = vector_best.get(key)
                if previous is None or similarity > previous["score"]:
                    vector_best[key] = {
                        "id": key,
                        "score": round(float(similarity), 6),
                        "rank": rank,
                        "variant": variant_index,
                    }
                vector_docs_by_id.setdefault(key, doc)
                scores[key] = scores.get(key, 0.0) + 1.0 / (
                    settings.rrf_k + rank + 1
                )
        trace["stages"]["vector"] = {
            "candidates": sorted(
                vector_best.values(), key=lambda e: (-e["score"], e["rank"])
            ),
            "dropped": [
                {"id": key, "reason": reason}
                for key, reason in sorted(vector_dropped.items())
            ],
        }

        text_docs = await self._text_search(query)
        for variant in variants[1:]:
            extra = await self._text_search(variant)
            text_docs.extend(extra)

        seen_text: set[str] = set()
        deduped_text: list[dict[str, Any]] = []
        for doc in text_docs:
            key = str(doc["_id"])
            if key in seen_text:
                continue
            seen_text.add(key)
            deduped_text.append(doc)
        text_docs = deduped_text

        docs: dict[str, dict[str, Any]] = dict(vector_docs_by_id)
        text_best: dict[str, dict[str, Any]] = {}
        text_dropped: dict[str, str] = {}
        for rank, doc in enumerate(text_docs):
            key = str(doc["_id"])
            reason = _not_retrievable_reason(doc, non_evidence_policy=policy)
            if reason:
                text_dropped.setdefault(key, reason)
                continue
            text_best.setdefault(
                key,
                {
                    "id": key,
                    "score": round(1.0 / (rank + 1), 6),
                    "rank": rank,
                },
            )
            docs.setdefault(key, doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (
                settings.rrf_k + rank + 1
            )
        trace["stages"]["text"] = {
            "candidates": sorted(
                text_best.values(), key=lambda e: e["rank"]
            ),
            "dropped": [
                {"id": key, "reason": reason}
                for key, reason in sorted(text_dropped.items())
            ],
        }

        active_versions = await self._active_versions(
            {str(doc.get("documentId") or "") for doc in docs.values()}
        )
        rrf_dropped: list[dict[str, Any]] = []
        if active_versions:
            kept_docs: dict[str, dict[str, Any]] = {}
            for key, doc in docs.items():
                active = active_versions.get(str(doc.get("documentId") or ""))
                if retrievable(doc, active, non_evidence_policy=policy):
                    kept_docs[key] = doc
                else:
                    rrf_dropped.append(
                        {
                            "id": key,
                            "score": round(scores.get(key, 0.0), 6),
                            "reason": _not_retrievable_reason(
                                doc, active, non_evidence_policy=policy
                            )
                            or "inactive_chunker_version",
                        }
                    )
            docs = kept_docs

        if not docs:
            trace["stages"]["rrf"] = {"candidates": [], "dropped": rrf_dropped}
            return {
                "context": "NOT_FOUND",
                "chunks": [],
                "degraded": False,
                "rerankFailed": False,
                "gateStatus": honest_gate_status(
                    None,
                    reranker_enabled=bool(getattr(settings, "reranker_enabled", True)),
                    chunk_count=0,
                ),
                "trace": trace,
            }
        METRICS.retrieval_candidates.record(len(docs))

        ordered = sorted(docs.values(), key=lambda d: scores[str(d["_id"])], reverse=True)
        trace["stages"]["rrf"] = {
            "candidates": [
                {
                    "id": str(doc["_id"]),
                    "score": round(float(scores[str(doc["_id"])]), 6),
                }
                for doc in ordered
            ],
            "dropped": rrf_dropped,
        }
        vector_by_id: dict[str, list[float]] = {
            str(doc["_id"]): vector
            for doc in docs.values()
            if (vector := doc.get("embedding"))
        }
        mode = str(getattr(settings, "retrieval_mode", "legacy") or "legacy").strip().lower()
        finalist2 = mode in {"finalist2", "weighted_rrf_gate"}
        gate_info: dict[str, Any] | None = None
        gate_zone: str | None = None
        gate_score: float | None = None
        results: list[dict[str, Any]] = []
        rerank_failed = False
        rerank_threshold = 0.0
        rerank_dropped: list[dict[str, Any]] = []

        def _result_item(doc: dict[str, Any], score: float) -> dict[str, Any]:
            metadata = doc.get("metadata") or {}
            return {
                "chunk_id": str(doc["_id"]),
                "document_id": str(doc.get("documentId") or ""),
                "workspace_id": str(doc.get("workspaceId") or self.workspace_id),
                "society": doc.get("society", ""),
                "year": str(doc.get("year") or ""),
                "status": "draft"
                if doc.get("guidelineStatus") == "draft"
                else "final",
                "document_type": doc.get("documentType") or "guideline",
                "version": doc.get("version") or "",
                "index_status": doc.get("indexStatus") or "",
                "section": doc.get("section") or "General",
                "page": str(doc.get("page") or ""),
                "strength": doc.get("strength") or "",
                "text": doc.get("text", ""),
                "table": bool(metadata.get("table")),
                "bbox": metadata.get("tableBBox") or [],
                "unit_type": doc.get("unitType") or "",
                "chunker_version": doc.get("chunkerVersion") or "",
                "parent_id": str(doc.get("parentId") or ""),
                "section_path": doc.get("sectionPath") or [],
                "page_start": doc.get("pageStart"),
                "page_end": doc.get("pageEnd"),
                "bboxes": doc.get("bboxes") or [],
                "boundary_reason": doc.get("boundaryReason") or "",
                "flags": doc.get("flags") or {},
                "evidence_eligible": doc.get("evidenceEligible") is not False,
                "non_evidence_type": doc.get("nonEvidenceType"),
                "rerank_score": float(score),
            }

        rerank_enabled = bool(getattr(settings, "reranker_enabled", True))
        if finalist2:
            candidate_limit = max(
                1,
                min(int(getattr(settings, "rerank_candidate_limit", 20)), len(ordered)),
            )
            stage1 = ordered[:candidate_limit]
            top_n = max(
                1,
                min(int(getattr(settings, "gate_stage1_top_n", 5)), len(stage1)),
            )
            weight = float(getattr(settings, "weighted_rrf_weight", 0.6))
            wk = int(getattr(settings, "weighted_rrf_k", 20))
            hard_reject = float(getattr(settings, "gate_hard_reject", 0.15))
            pass_threshold = float(getattr(settings, "gate_pass", 0.80))
            if rerank_enabled:
                pairs = [
                    (
                        doc.get("embeddingText")
                        or ((doc.get("section") or "") + "\n" + doc.get("text", ""))
                    )[: settings.rerank_max_chars]
                    for doc in stage1
                ]
                try:
                    stage1_scores = await self.inference.rerank(
                        query,
                        pairs,
                        reranker_id=getattr(settings, "reranker_profile", None),
                    )
                except InferenceError as exc:
                    log.warning("rerank_failed_using_fusion_order", error=str(exc))
                    rerank_failed = True
                    stage1_scores = [0.0 for _ in stage1]
                if rerank_failed:
                    gate_score = None
                    gate_zone = "gray"
                else:
                    gate_score = (
                        max(float(s) for s in stage1_scores[:top_n])
                        if stage1_scores
                        else 0.0
                    )
                    if gate_score < hard_reject:
                        gate_zone = "hard_reject"
                    elif gate_score < pass_threshold:
                        gate_zone = "gray"
                    else:
                        gate_zone = "pass"
                gate_info = {
                    "zone": gate_zone,
                    "score": round(float(gate_score), 6)
                    if gate_score is not None
                    else None,
                    "hard_reject_threshold": hard_reject,
                    "pass_threshold": pass_threshold,
                    "stage1_top_n": top_n,
                    "candidate_limit": candidate_limit,
                    "weight": weight,
                    "k": wk,
                    "rerankFailed": rerank_failed,
                }
                trace["gate"] = gate_info
                trace["stages"]["gate"] = {
                    "candidates": [
                        {
                            "id": str(stage1[i]["_id"]),
                            "score": round(float(stage1_scores[i]), 6)
                            if not rerank_failed
                            else None,
                        }
                        for i in range(min(top_n, len(stage1)))
                    ],
                    "dropped": [],
                    **gate_info,
                }
            else:
                # RERANKER_ENABLED=false: no rerank call and no rerank-score gate.
                # RRF order is uncalibrated: it must never be reported as "pass".
                gate_zone = "uncalibrated"
                gate_score = None
                gate_info = {
                    "zone": gate_zone,
                    "status": "reranker_disabled_uncalibrated",
                    "score": None,
                    "disabled": True,
                    "reason": "reranker_disabled",
                    "hard_reject_threshold": hard_reject,
                    "pass_threshold": pass_threshold,
                    "stage1_top_n": top_n,
                    "candidate_limit": candidate_limit,
                    "weight": weight,
                    "k": wk,
                    "rerankFailed": False,
                }
                trace["gate"] = gate_info
                trace["stages"]["gate"] = {
                    "candidates": [],
                    "dropped": [],
                    **gate_info,
                }
            if gate_zone == "hard_reject":
                trace["stages"]["rerank"] = {
                    "candidates": [],
                    "dropped": [],
                    "rerankFailed": False,
                    "threshold": None,
                    "gate": gate_info,
                }
                return {
                    "context": "NOT_FOUND",
                    "chunks": [],
                    "degraded": False,
                    "rerankFailed": False,
                    "gate": gate_info,
                    "gateZone": gate_zone,
                    "gateScore": gate_score,
                    "gateStatus": honest_gate_status(
                        gate_zone,
                        reranker_enabled=rerank_enabled,
                        rerank_failed=rerank_failed,
                        chunk_count=0,
                    ),
                    "caution": False,
                    "lowConfidence": False,
                    "trace": trace,
                }
            r1 = {
                str(doc["_id"]): index + 1
                for index, doc in enumerate(stage1)
            }
            if not rerank_enabled or rerank_failed:
                scored = [
                    (doc, float(scores[str(doc["_id"])])) for doc in stage1
                ]
            else:
                r2 = {
                    str(stage1[index]["_id"]): position + 1
                    for position, index in enumerate(
                        sorted(
                            range(len(stage1)),
                            key=lambda i: (
                                -float(stage1_scores[i]),
                                r1[str(stage1[i]["_id"])],
                            ),
                        )
                    )
                }
                scored = []
                for doc in stage1:
                    uid = str(doc["_id"])
                    blended = weight / (wk + r1[uid]) + (1.0 - weight) / (
                        wk + r2[uid]
                    )
                    scored.append((doc, blended))
                scored.sort(key=lambda item: (-item[1], r1[str(item[0]["_id"])]))
            results = [_result_item(doc, score) for doc, score in scored]
            trace["stages"]["rerank"] = {
                "candidates": [
                    {"id": item["chunk_id"], "score": item["rerank_score"]}
                    for item in results
                ],
                "dropped": [],
                "rerankFailed": rerank_failed,
                "threshold": None,
                "skipped": not rerank_enabled,
                "weighted": {
                    "weight": weight,
                    "k": wk,
                    "candidate_limit": candidate_limit,
                },
            }
        else:
            if rerank_enabled:
                pairs = [
                    (
                        doc.get("embeddingText")
                        or ((doc.get("section") or "") + "\n" + doc.get("text", ""))
                    )[: settings.rerank_max_chars]
                    for doc in ordered
                ]
                try:
                    rerank_scores = await self.inference.rerank(
                        query,
                        pairs,
                        reranker_id=getattr(settings, "reranker_profile", None),
                    )
                except InferenceError as exc:
                    # A reranker outage must not blank the whole corpus for the user;
                    # rank by reciprocal-rank fusion until the reranker recovers.
                    log.warning("rerank_failed_using_fusion_order", error=str(exc))
                    rerank_scores = [
                        1.0 - index / max(len(ordered), 1)
                        for index in range(len(ordered))
                    ]
                    rerank_failed = True
                else:
                    rerank_failed = False
            else:
                rerank_scores = [float(scores[str(doc["_id"])]) for doc in ordered]
                rerank_failed = False

            rerank_threshold = 0.0 if (rerank_failed or not rerank_enabled) else (
                self.min_score if min_score is None else min_score
            )
            for doc, score in zip(ordered, rerank_scores, strict=True):
                if score < rerank_threshold:
                    rerank_dropped.append(
                        {
                            "id": str(doc["_id"]),
                            "score": round(float(score), 6),
                            "reason": "below_min_score",
                        }
                    )
                    continue
                results.append(_result_item(doc, score))
            results.sort(key=lambda d: d["rerank_score"], reverse=True)
            trace["stages"]["rerank"] = {
                "candidates": [
                    {"id": item["chunk_id"], "score": item["rerank_score"]}
                    for item in results
                ],
                "dropped": rerank_dropped,
                "rerankFailed": rerank_failed,
                "threshold": float(rerank_threshold),
                "skipped": not rerank_enabled,
            }

        results, dedupe_dropped = _dedupe_evidence_trace(results)
        trace["stages"]["dedupe"] = {
            "candidates": [
                {"id": item["chunk_id"], "score": item["rerank_score"]}
                for item in results
            ],
            "dropped": dedupe_dropped,
        }
        results, cap_dropped = _section_cap_trace(
            results, int(settings.section_cap)
        )
        trace["stages"]["section_cap"] = {
            "candidates": [
                {"id": item["chunk_id"], "score": item["rerank_score"]}
                for item in results
            ],
            "dropped": cap_dropped,
            "cap": int(settings.section_cap),
        }
        mmr_dropped: list[dict[str, Any]] = []
        if settings.mmr_enabled and len(results) > 1:
            before_mmr = results
            results = _mmr_select(
                results, vector_by_id, self.top_k, float(settings.mmr_lambda)
            )
            selected_ids = {item["chunk_id"] for item in results}
            mmr_dropped = [
                {
                    "id": item["chunk_id"],
                    "score": item["rerank_score"],
                    "reason": "mmr_not_selected",
                }
                for item in before_mmr
                if item["chunk_id"] not in selected_ids
            ]
        trace["stages"]["mmr"] = {
            "candidates": [
                {"id": item["chunk_id"], "score": item["rerank_score"]}
                for item in results
            ],
            "dropped": mmr_dropped,
            "enabled": bool(settings.mmr_enabled),
        }
        top_dropped = [
            {
                "id": item["chunk_id"],
                "score": item["rerank_score"],
                "reason": "top_k_limit",
            }
            for item in results[self.top_k :]
        ]
        results = results[: self.top_k]
        trace["stages"]["top_k"] = {
            "candidates": [
                {"id": item["chunk_id"], "score": item["rerank_score"]}
                for item in results
            ],
            "dropped": top_dropped,
            "top_k": self.top_k,
        }
        parent_enabled = bool(getattr(settings, "parent_expansion", True))
        if parent_enabled:
            results = await self._expand_parents(results)
        trace["parent_expansion"] = {
            "enabled": parent_enabled,
            "expanded": [
                item["chunk_id"] for item in results if item.get("parent_text")
            ],
            "missing": [
                item["chunk_id"]
                for item in results
                if item.get("parent_id") and not item.get("parent_text")
            ],
        }
        trace["final"] = [
            {"id": item["chunk_id"], "score": item["rerank_score"]}
            for item in results
        ]
        gate_extra: dict[str, Any] = {}
        if finalist2:
            gate_extra = {
                "gate": gate_info,
                "gateZone": gate_zone,
                "gateScore": gate_score,
                "gateStatus": honest_gate_status(
                    gate_zone,
                    reranker_enabled=rerank_enabled,
                    rerank_failed=rerank_failed,
                    chunk_count=len(results),
                ),
                "caution": gate_zone == "gray",
                "lowConfidence": gate_zone == "gray",
            }
        if not results:
            return {
                "context": "NOT_FOUND",
                "chunks": [],
                "degraded": rerank_failed,
                "rerankFailed": rerank_failed,
                "trace": trace,
                **gate_extra,
            }
        return {
            "context": "\n\n".join(r["text"] for r in results),
            "chunks": results,
            "degraded": rerank_failed,
            "rerankFailed": rerank_failed,
            "trace": trace,
            **gate_extra,
        }


class AnalysisBackend:
    def __init__(
        self,
        *,
        retriever: AtlasRetriever,
        inference: InferenceService,
        provider: str,
        model: str | None,
        reasoning_effort: str | None = None,
    ) -> None:
        self.retriever = retriever
        self.inference = inference
        self.provider = provider
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.last_generation_meta: dict[str, Any] = {}

    async def retrieve(self, query: str) -> dict[str, Any]:
        return await self.retriever.retrieve(query)

    async def retrieve_broad(self, query: str) -> dict[str, Any]:
        return await self.retriever.retrieve(query, min_score=0.0)

    async def generate(
        self,
        prompt: str,
        max_new_tokens: int = 400,
        reasoning_effort: str | None = None,
    ) -> str:
        self.last_generation_meta = {}
        started = time.perf_counter()
        try:
            text = await self.inference.generate(
                provider=self.provider,
                prompt=prompt,
                max_tokens=max_new_tokens,
                temperature=0.0,
                model=self.model,
                meta=self.last_generation_meta,
                reasoning_effort=reasoning_effort or self.reasoning_effort,
            )
        except InferenceError as exc:
            raise pipeline.BackendError(str(exc)) from exc
        METRICS.record_generation(
            (time.perf_counter() - started) * 1000.0,
            self.provider,
            self.model,
            self.last_generation_meta,
        )
        return text

    async def generate_low_reasoning(
        self, prompt: str, max_new_tokens: int = 400
    ) -> str:
        return await self.generate(
            prompt,
            max_new_tokens,
            reasoning_effort=get_settings().external_llm_reasoning_effort or "low",
        )


class LlmOnlyBackend:
    """Generation-only backend for case extraction and other pre-run calls."""

    def __init__(
        self, inference: InferenceService, provider: str, model: str | None
    ) -> None:
        self.inference = inference
        self.provider = provider
        self.model = model
        self.reasoning_effort: str | None = None
        self.last_generation_meta: dict[str, Any] = {}

    async def generate(
        self,
        prompt: str,
        max_new_tokens: int = 400,
        reasoning_effort: str | None = None,
    ) -> str:
        self.last_generation_meta = {}
        try:
            return await self.inference.generate(
                provider=self.provider,
                prompt=prompt,
                max_tokens=max_new_tokens,
                temperature=0.0,
                model=self.model,
                meta=self.last_generation_meta,
                reasoning_effort=reasoning_effort or self.reasoning_effort,
            )
        except InferenceError as exc:
            raise pipeline.BackendError(str(exc)) from exc

    async def generate_low_reasoning(
        self, prompt: str, max_new_tokens: int = 400
    ) -> str:
        return await self.generate(
            prompt,
            max_new_tokens,
            reasoning_effort=get_settings().external_llm_reasoning_effort or "low",
        )


def _rules_for_pipeline(rule_docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "id": rule.get("ruleId", ""),
            "title": rule.get("title", ""),
            "drug_classes": rule.get("drugClasses", []),
            "applies_when": rule.get("appliesWhen", {"any": []}),
            "level": rule.get("level", "individual_review"),
            "message": rule.get("message", ""),
            "caveat": rule.get("caveat", ""),
            "sources": rule.get("sources", []),
            "link_terms": rule.get("linkTerms", ""),
            "case_level": bool(rule.get("caseLevel", False)),
        }
        for rule in rule_docs
    ]


async def resolve_inference_choice(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    provider: str | None = None,
    model: str | None = None,
) -> tuple[str, str | None]:
    settings = get_settings()
    workspace_settings = await workspaces_repo.get_settings(db, workspace_id)
    llm = (workspace_settings or {}).get("llm", {})
    selected_provider = provider or llm.get("provider") or settings.llm_provider
    if selected_provider not in {"colab", "external", "groq"}:
        raise AppError("Unknown inference provider")
    selected_model = model or llm.get("model")
    if selected_provider in {"external", "groq"}:
        if settings.inference_mode == "on_prem":
            raise AppError(
                "External inference is disabled: this deployment runs in on-prem-only "
                "mode (INFERENCE_MODE=on_prem). Use the Colab provider."
            )
        if selected_provider == "groq":
            if not settings.groq_configured:
                raise AppError(
                    "Groq is not configured on the server. Configure GROQ_API_KEY or use Colab."
                )
            candidates = await models.get_models_for(settings, "groq")
            error = models.catalog_error("groq")
        else:
            if not settings.external_configured:
                raise AppError(
                    "External LLM is not configured on the server. Configure EXTERNAL_LLM_API_KEY or use Colab."
                )
            candidates = await models.get_models(settings)
            error = models.catalog_error("external")
        if not candidates:
            raise AppError(
                error
                or f"No models discovered for {selected_provider} from GET /v1/models. Refresh models in Settings."
            )
        if not selected_model:
            raise AppError(
                f"No model is selected for {selected_provider}. Choose a discovered model in Settings."
            )
        available_ids = {profile.id for profile in candidates}
        if selected_model not in available_ids:
            raise AppError(
                f"Selected model {selected_model!r} is not available from {selected_provider}. Refresh models in Settings."
            )
    else:
        selected_model = None
    return selected_provider, selected_model


async def preview_plan(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    message: str,
    provider: str | None = None,
    model: str | None = None,
    case_snapshot: CaseSnapshot | None = None,
    max_queries: int | None = None,
    max_problems: int | None = None,
) -> dict[str, Any]:
    """Generate the LLM search plan (problems + sub-queries) for doctor review.

    No retrieval or answer generation happens here. The doctor validates/edits
    the queries and sends the approved plan back with POST /analyze, which then
    skips planning and retrieves exactly the approved sub-queries.
    """
    settings = get_settings()
    selected_provider, selected_model = await resolve_inference_choice(
        db, workspace_id=workspace_id, provider=provider, model=model
    )
    llm_text = message
    if settings.phi_redaction_enabled:
        llm_text, _ = phi.redact(message)
    config_doc = await content.get_published_config(db, workspace_id)
    config = (config_doc or {}).get("config") or default_config()
    prompts = config.get("prompts") or {}
    retrieval = config.get("retrieval") or {}
    max_queries_per_problem = int(
        retrieval.get("maxQueriesPerProblem")
        or retrieval.get("queriesPerProblem")
        or settings.max_queries_per_problem
    )
    max_queries_per_problem = max(1, min(max_queries_per_problem, 20))
    if max_queries is not None:
        max_queries_per_problem = max(1, min(int(max_queries), 20))
    max_problem_count = int(retrieval.get("maxProblems") or settings.max_problems)
    if max_problems is not None:
        max_problem_count = max(1, min(int(max_problems), 20))
    max_total_queries = max(
        1, min(int(retrieval.get("maxTotalQueries") or settings.max_total_queries), 60)
    )
    if max_queries is not None:
        max_total_queries = max(
            max_total_queries,
            min(max_queries_per_problem * max_problem_count, 120),
        )
    limits = {
        "maxQueriesPerProblem": max_queries_per_problem,
        "maxProblems": max_problem_count,
        "maxTotalQueries": max_total_queries,
    }
    if pipeline.is_smalltalk(llm_text):
        return {
            "problems": [],
            "planSource": "chat",
            "smalltalk": True,
            "caseMode": False,
            "caseSnapshot": None,
            "provider": selected_provider,
            "model": selected_model,
            "limits": limits,
        }
    inference = get_inference_service()
    backend = LlmOnlyBackend(inference, selected_provider, selected_model)
    rules_docs = await content.list_rules(db, workspace_id)
    rules = _rules_for_pipeline(rules_docs)
    case_mode = len(llm_text.split()) >= 25
    snapshot = case_snapshot
    flags: list[dict[str, Any]] = []
    if case_mode:
        fx = F.analyze_facts(llm_text, rules)
        flags = fx["flags"]
        if snapshot is None:
            snapshot = await CS.extract_case_snapshot(llm_text, backend)
    if case_mode:
        plan, plan_source, plan_debug = await pipeline.make_plan(
            llm_text,
            flags,
            snapshot,
            backend,
            max_problem_count,
            prompts,
            max_queries_per_problem,
        )
    else:
        plan, plan_debug = await pipeline.question_plan(
            llm_text, backend, prompts, max_queries_per_problem
        )
        plan_source = "single_question"
    plan = pipeline.cap_total_queries(plan, max_total_queries)
    llm_planned = (
        "llm" in (plan_source or "")
        if case_mode
        else bool((plan_debug or {}).get("llm_queries"))
    )
    if not llm_planned:
        plan = pipeline.add_empiric_facet(plan, max_queries_per_problem)
    glossary = await guidelines_service.workspace_entries(db, workspace_id)
    plan = pipeline.GD.expand_plan(plan, glossary)
    problems = [
        {
            "title": str(problem.get("title") or f"Problem {index + 1}"),
            "queries": list(problem.get("queries") or []),
            "facets": list(problem.get("facets") or []),
        }
        for index, problem in enumerate(plan)
    ]
    drug_kb = drug_plane.drug_kb_enabled()
    if drug_kb:
        drug_db = drug_plane.resolve_drug_db(db)
        resolver = await drug_plane.drug_knowledge.resolver_for_db(drug_db)
        facts_bundle = None
        if case_mode:
            facts_bundle = {
                "values": fx["values"],
                "derived": fx["derived"],
                "active_medications": fx.get("active_medications") or [],
                "allergies": fx.get("allergies"),
                "pregnancy": fx.get("pregnancy"),
                "hepatic": fx.get("hepatic"),
            }
        for problem in problems:
            problem["subQueries"] = drug_plane.build_subqueries(
                str(problem["title"] or ""),
                [str(query) for query in (problem["queries"] or [])],
                facts=facts_bundle,
                resolver=resolver,
                include_guideline=True,
            )
    return {
        "problems": problems,
        "planSource": plan_source,
        "planDebug": plan_debug,
        "caseMode": case_mode,
        "caseSnapshot": snapshot.model_dump(mode="json") if snapshot else None,
        "provider": selected_provider,
        "model": selected_model,
        "limits": limits,
        "drugKbEnabled": drug_kb,
    }


def _chunk_label(chunk: dict[str, Any]) -> str:
    draft = str(chunk.get("status") or "").lower() == "draft"
    document_type = chunk.get("document_type") or "guideline"
    base = f"{chunk.get('society', '')} {chunk.get('year', '')}".strip()
    if document_type == "local_policy":
        return (base or "Local protocol") + " (LOCAL POLICY)"
    return (base or "Guideline") + (" (DRAFT)" if draft else " (FINAL)")


async def preview_retrieval(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    problems: list[dict[str, Any]],
    include_draft: bool | None = None,
) -> dict[str, Any]:
    """Run retrieval for each approved sub-query and return chunks per query.

    Local embedding/search only: no LLM generation and no run record. The Ask
    UI shows the retrieved chunks per query before the doctor continues to the
    LLM drafting step.
    """
    settings = get_settings()
    config_doc = await content.get_published_config(db, workspace_id)
    config = (config_doc or {}).get("config") or default_config()
    retrieval = config.get("retrieval") or {}
    min_score = float(
        retrieval.get(
            "minRerank",
            settings.min_rerank if settings.min_rerank is not None else 0.30,
        )
    )
    top_k = max(1, min(int(retrieval.get("topK") or settings.top_k), 20))
    include = bool(
        settings.include_draft_default if include_draft is None else include_draft
    ) or bool(retrieval.get("includeDraft", False))
    retriever = AtlasRetriever(
        db=db,
        inference=get_inference_service(),
        workspace_id=workspace_id,
        include_draft=include,
        min_score=min_score,
        top_k=top_k,
    )
    out_problems: list[dict[str, Any]] = []
    drug_kb = drug_plane.drug_kb_enabled()
    inference = get_inference_service()
    drug_db = drug_plane.resolve_drug_db(db) if drug_kb else None
    resolver = await drug_plane.drug_knowledge.resolver_for_db(drug_db) if drug_kb else None
    for problem in problems:
        title = str(problem.get("title") or "Problem")[:200]
        sub_queries = [
            sq
            for sq in (problem.get("subQueries") or [])
            if isinstance(sq, dict) and str(sq.get("query") or "").strip()
        ]
        if sub_queries:
            queries = [
                str(sq.get("query")).strip()[:400]
                for sq in sub_queries
                if str(sq.get("route") or "guideline_rag") == "guideline_rag"
            ][:20]
        else:
            queries = [
                str(query).strip()[:400]
                for query in (problem.get("queries") or [])
                if str(query).strip()
            ][:20]
        out_queries: list[dict[str, Any]] = []
        for query in queries:
            try:
                result = await retriever.retrieve(query)
            except Exception as exc:  # noqa: BLE001 - keep the preview usable
                out_queries.append(
                    {
                        "query": query,
                        "chunks": [],
                        "count": 0,
                        "error": str(exc),
                    }
                )
                continue
            chunks = []
            for chunk in result.get("chunks") or []:
                chunks.append(
                    {
                        "chunkId": chunk.get("chunk_id"),
                        "documentId": chunk.get("document_id"),
                        "label": _chunk_label(chunk),
                        "section": chunk.get("section") or "General",
                        "page": chunk.get("page"),
                        "strength": chunk.get("strength") or "",
                        "score": chunk.get("rerank_score"),
                        "text": chunk.get("text") or "",
                        "table": bool(chunk.get("table")),
                        "unitType": chunk.get("unit_type") or "",
                        "evidenceEligible": chunk.get("evidence_eligible") is not False,
                    }
                )
            out_queries.append(
                {
                    "query": query,
                    "chunks": chunks,
                    "count": len(chunks),
                    "gateZone": result.get("gateZone"),
                    "gateStatus": result.get("gateStatus"),
                    "degraded": bool(result.get("degraded")),
                }
            )
        entry: dict[str, Any] = {"title": title, "queries": out_queries}
        if drug_kb:
            drug_subqueries = [
                sq
                for sq in sub_queries
                if str(sq.get("route") or "") in drug_plane.DRUG_ROUTE_TAGS
            ]
            if not sub_queries:
                # Legacy clients send only guideline queries: route the drug plane deterministically.
                drug_subqueries = drug_plane.build_subqueries(
                    title, queries, facts=None, resolver=resolver, include_guideline=False
                )
            drug_fields = (
                await drug_plane.run_plan(
                    drug_db,
                    inference,
                    [{"title": title, "queries": queries}],
                    subqueries_by_problem=[drug_subqueries],
                    top_k=6,
                )
                if drug_subqueries
                else dict(drug_plane.EMPTY_FIELDS)
            )
            entry["drugPlane"] = {
                "drugSectionEvidence": drug_fields.get("drugSectionEvidence") or [],
                "drugSafetyChecks": drug_fields.get("drugSafetyChecks") or [],
                "checklistItems": drug_fields.get("checklistItems") or [],
                "calculatorResults": drug_fields.get("calculatorResults") or [],
                "localProducts": drug_fields.get("localProducts") or [],
                "errors": drug_fields.get("errors") or [],
            }
        out_problems.append(entry)
    return {
        "problems": out_problems,
        "retrieval": {
            "topK": top_k,
            "minRerank": min_score,
            "includeDraft": include,
            "llmCalls": 0,
        },
        "drugKbEnabled": drug_kb,
    }


async def prepare_run(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    user_id: str,
    message: str,
    provider: str | None = None,
    model: str | None = None,
    include_draft: bool | None = None,
    test_case_id: str | None = None,
    case_snapshot: CaseSnapshot | None = None,
    max_queries: int | None = None,
    approved_plan: list[dict[str, Any]] | None = None,
    reasoning_effort: str | None = None,
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    selected_provider, selected_model = await resolve_inference_choice(
        db, workspace_id=workspace_id, provider=provider, model=model
    )

    llm_text = message
    redactions: dict[str, int] = {}
    if settings.phi_redaction_enabled:
        llm_text, redactions = phi.redact(message)

    return await runs_repo.create_run(
        db,
        workspace_id=workspace_id,
        user_id=user_id,
        input_text=message,
        input_hash=sha256_hex(message),
        provider=selected_provider,
        model=selected_model,
        include_draft=(
            settings.include_draft_default if include_draft is None else include_draft
        ),
        test_case_id=test_case_id,
        llm_text=llm_text,
        phi_redactions=redactions,
        case_snapshot=case_snapshot.model_dump() if case_snapshot else None,
        max_queries=max_queries,
        approved_plan=approved_plan,
        reasoning_effort=reasoning_effort,
        idempotency_key=idempotency_key,
    )


async def run_analysis(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    run_id: str,
    inference: InferenceService,
) -> dict[str, Any]:
    started = time.monotonic()
    run = await db.runs.find_one({"_id": run_id, "workspaceId": workspace_id})
    if not run:
        raise AppError("Analysis run not found")
    if run.get("status") == "canceled":
        return {}

    async def canceled() -> bool:
        current = await db.runs.find_one(
            {"_id": run_id, "workspaceId": workspace_id}, {"status": 1}
        )
        return bool(current and current.get("status") == "canceled")
    provider = run.get("provider") or get_settings().llm_provider
    model = run.get("model")

    config_doc = await content.get_published_config(db, workspace_id)
    if not config_doc:
        config_doc = await content.ensure_default_config(
            db, workspace_id, default_config(), run["userId"]
        )
    config = config_doc.get("config") or {}
    prompts = config.get("prompts") or {}
    retrieval = config.get("retrieval") or {}
    min_score = float(retrieval.get("minRerank", 0.30))
    top_k = int(retrieval.get("topK", 8))
    max_chunks = int(retrieval.get("maxChunks", 8))
    max_queries_per_problem = int(
        retrieval.get("maxQueriesPerProblem")
        or retrieval.get("queriesPerProblem")
        or 4
    )
    max_queries_per_problem = max(1, min(max_queries_per_problem, 20))
    max_total_queries = max(1, min(int(retrieval.get("maxTotalQueries") or 24), 60))
    max_problems = int(retrieval.get("maxProblems", 8))
    # Per-request user limit: the LLM decides how many queries it needs per
    # problem (1..maxQueries); it is only an upper bound.
    requested_max_queries = run.get("maxQueries")
    if requested_max_queries is not None:
        max_queries_per_problem = max(1, min(int(requested_max_queries), 20))
        max_total_queries = max(
            max_total_queries,
            min(max_queries_per_problem * max_problems, 120),
        )
    include_draft = bool(run.get("includeDraft") or retrieval.get("includeDraft", False))
    try:
        model_profile = await models.get_model(
            get_settings(), model, provider=provider
        )
    except ValueError as exc:
        if provider == "colab":
            model_profile = models.colab_profile(get_settings())
        else:
            raise AppError(str(exc)) from exc
    reasoning_effort = models.normalize_reasoning(
        model_profile, run.get("reasoningEffort")
    )
    top_k = max(1, min(top_k, 20))
    try:
        case_snapshot = (
            CaseSnapshot.model_validate(run["caseSnapshot"])
            if run.get("caseSnapshot")
            else None
        )
    except Exception:
        case_snapshot = None

    rules_docs = await content.list_rules(db, workspace_id)
    rules = _rules_for_pipeline(rules_docs)

    await runs_repo.update_run(
        db,
        workspace_id=workspace_id,
        run_id=run_id,
        fields={
            "status": "running",
            "stage": "starting",
            "progress": 2,
            "configVersion": config_doc.get("version"),
            "provider": provider,
            "model": model,
        },
    )

    progress = 5

    async def emit(message: str) -> None:
        nonlocal progress
        progress = min(90, progress + 5)
        if await canceled():
            log.info("analysis_canceled", run_id=run_id, stage=message)
            return
        await runs_repo.update_run(
            db,
            workspace_id=workspace_id,
            run_id=run_id,
            fields={"stage": message, "progress": progress, "status": "running"},
        )

    retriever = AtlasRetriever(
        db=db,
        inference=inference,
        workspace_id=workspace_id,
        include_draft=include_draft,
        min_score=min_score,
        top_k=top_k,
    )
    backend = AnalysisBackend(
        retriever=retriever,
        inference=inference,
        provider=provider,
        model=model,
        reasoning_effort=reasoning_effort,
    )

    try:
        result = await pipeline.analyze(
            run.get("llmText") or run["inputText"],
            backend,
            emit,
            prompts=prompts,
            rules=rules,
            max_problems=max_problems,
            queries_per_problem=max_queries_per_problem,
            max_total_queries=max_total_queries,
            max_chunks=max_chunks,
            min_score=min_score,
            case_snapshot=case_snapshot,
            compose=True,
            glossary=await guidelines_service.workspace_entries(db, workspace_id),
            approved_plan=run.get("approvedPlan"),
        )
    except Exception as exc:
        elapsed = round(time.monotonic() - started, 2)
        await runs_repo.update_run(
            db,
            workspace_id=workspace_id,
            run_id=run_id,
            fields={
                "status": "failed",
                "stage": "failed",
                "error": str(exc),
                "timings": {"seconds": elapsed},
            },
        )
        raise

    elapsed = round(time.monotonic() - started, 2)
    if await canceled():
        log.info("analysis_canceled", run_id=run_id, stage="persist")
        return {}
    if drug_plane.drug_kb_enabled():
        # Deterministic drug plane (zero extra LLM calls). Typed fields are
        # persisted alongside the guideline result; existing contracts stay intact.
        try:
            plan_problems = [
                {
                    "title": str(problem.get("title") or ""),
                    "queries": [str(q) for q in problem.get("queries") or []],
                }
                for problem in (result.get("plan") or [])
            ] or [
                {"title": str(problem.get("title") or ""), "queries": []}
                for problem in (result.get("problems") or [])
            ]
            facts_text = str(run.get("llmText") or run["inputText"])
            fx = F.analyze_facts(facts_text, rules) if len(facts_text.split()) >= 25 else None
            facts_bundle = None
            if fx:
                facts_bundle = {
                    "values": fx["values"],
                    "derived": fx["derived"],
                    "active_medications": fx.get("active_medications") or [],
                    "allergies": fx.get("allergies"),
                    "pregnancy": fx.get("pregnancy"),
                    "hepatic": fx.get("hepatic"),
                }
            drug_fields = await drug_plane.run_plan(
                drug_plane.resolve_drug_db(db),
                inference,
                plan_problems,
                facts=facts_bundle,
                top_k=6,
            )
            for key in (
                "guidelineEvidence",
                "drugSectionEvidence",
                "drugSafetyChecks",
                "checklistItems",
                "calculatorResults",
                "localProducts",
            ):
                result[key] = drug_fields.get(key) or []
            result["drugContext"] = drug_fields.get("drugContext")
            result["drugKbEnabled"] = True
            warnings = list(result.get("warnings") or [])
            if (
                drug_fields.get("drugSectionEvidence")
                or drug_fields.get("drugSafetyChecks")
                or drug_fields.get("checklistItems")
                or drug_fields.get("calculatorResults")
            ):
                note = (
                    "Drug knowledge plane included unreviewed reference material; it is not "
                    "guideline evidence and does not replace clinician review."
                )
                if note not in warnings:
                    warnings.append(note)
            for screen in drug_fields.get("drugSafetyChecks") or []:
                for warning in screen.get("warnings") or []:
                    if warning not in warnings:
                        warnings.append(warning)
            result["warnings"] = warnings
        except Exception as exc:  # noqa: BLE001 - drug plane must never fail a run
            log.warning("drug_plane_failed", error=str(exc))
            result["drugPlaneError"] = str(exc)
    answer = result.get("answer")
    if isinstance(answer, dict):
        answer_text = " ".join(
            [
                str(run.get("inputText") or ""),
                str(answer.get("bottomLine") or ""),
                str(answer.get("patientApplication") or ""),
                " ".join(str(item.get("text") or "") for item in answer.get("rationale") or []),
                " ".join(
                    str(item.get("drug") or "") + " " + str(item.get("dose") or "")
                    for item in answer.get("medications") or []
                ),
                " ".join(
                    str(item.get("text") or "") for item in answer.get("empiricTherapy") or []
                ),
            ]
        )
        answer["abbreviations"] = guidelines_service.abbreviations_for_text(
            await guidelines_service.workspace_entries(db, workspace_id), answer_text
        )
        result["abbreviations"] = answer["abbreviations"]
    usage = result.get("usage") or {}
    cost = (
        float(usage.get("promptTokens") or 0) / 1_000_000 * model_profile.inputCostPerM
        + float(usage.get("completionTokens") or 0) / 1_000_000 * model_profile.outputCostPerM
    )
    usage["estimatedCost"] = round(cost, 6)
    result = {
        **result,
        "runId": run_id,
        "provider": provider,
        "model": model,
        "reasoningEffort": reasoning_effort,
        "modelProfile": model_profile.model_dump(),
        "usage": usage,
        "configVersion": config_doc.get("version"),
        "timings": {"seconds": elapsed},
    }
    degraded = bool(result.get("degraded"))
    rerank_failed = bool(result.get("rerankFailed"))
    await runs_repo.update_run(
        db,
        workspace_id=workspace_id,
        run_id=run_id,
        fields={
            "status": "done",
            "stage": "degraded" if degraded else "complete",
            "degraded": degraded,
            "rerankFailed": rerank_failed,
            "progress": 100,
            "result": result,
            "timings": {"seconds": elapsed},
            "usage": usage,
            "error": None,
        },
    )

    if run.get("testCaseId"):
        titles = [p.get("title", "") for p in result.get("problems", [])]
        expected: dict[str, Any] = {}
        test_case = await content.get_test_case(
            db, workspace_id, run["testCaseId"]
        )
        if test_case:
            expected = test_case.get("expected") or {}
        must = [str(x).lower() for x in expected.get("must_include_problems", [])]
        forbidden = [str(x).lower() for x in expected.get("must_not_include", [])]
        passed = all(
            any(term in title.lower() for title in titles) for term in must
        ) and not any(
            term in title.lower() for title in titles for term in forbidden
        )
        await content.record_test_run(
            db,
            workspace_id=workspace_id,
            test_id=run["testCaseId"],
            result={
                "runId": run_id,
                "passed": passed,
                "provider": provider,
                "model": model,
                "titles": titles,
                "notCovered": result.get("not_covered", []),
                "seconds": elapsed,
            },
        )
    return result
