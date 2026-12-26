"""Chunking strategy bake-off (Phase C4).

Compares chunking strategies on the SAME parsed guideline PDFs and the SAME
gold questions, in-process, without touching MongoDB or applying any migration:

    S0  page_bounded_v2, header not in vector          (current baseline)
    S1  page_bounded_v2, header (basic) in vector
    S2  structure_v3, header not in vector
    S3  structure_v3, structured header in vector
    S4  S3 + parent expansion for the drafter context
    S5a structure_v3, structured header, CHUNK_TARGET_TOKENS=150
    S5b structure_v3, structured header, CHUNK_TARGET_TOKENS=300

Retrieval stages mirror ``app.services.analysis.AtlasRetriever.retrieve``:
vector search (cosine, top 80) + BM25 text search (top 80) + RRF (k=60),
then rerank on ``embeddingText``, threshold ``MIN_RERANK``, dedupe, section
cap, MMR and top_k, then the drafter context layout from
``app.rag.pipeline.context_text`` (parent context only for S4).

When no inference server is used, a deterministic offline backend (hashed
bag-of-words cosine + BM25 + IDF-weighted query-term coverage rerank proxy)
scores every strategy under the same controlled scorer. Absolute numbers are
a screening proxy; the decision rule is defined in docs/chunking/DECISION.md.

Usage:
    python scripts/chunk_bakeoff.py --gold docs/chunking/bakeoff_gold.json \
        --pdf-dir <dir> --out docs/chunking/bakeoff_results.json \
        --md docs/chunking/bakeoff_results.md
    python scripts/chunk_bakeoff.py --gold ... --pdf-dir ... --backend live \
        --colab-url <url> --colab-token <token> --out live.json --md live.md
    python scripts/chunk_bakeoff.py --gold ... --pdf-dir ... --compare prev.json
    python scripts/chunk_bakeoff.py --current results.json --compare prev.json
    python scripts/chunk_bakeoff.py --gold ... --pdf-dir ... --validate-gold

Synthetic tests cover the metric math, matching rule, compare flags and
decision rule; no patient data is handled and only short excerpts are written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
import sys
import time
from array import array
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
API_DIR = REPO_ROOT / "services" / "api"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _path in (str(API_DIR), str(SCRIPTS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from app.rag import chunker, embed_tokens, evidence_eligibility, query_expansion  # noqa: E402
from app.rag import pipeline as rag_pipeline  # noqa: E402
from app.rag.embedder_profiles import (  # noqa: E402
    EmbedderProfile,
    RerankerProfile,
    embedding_cache_key,
    get_embedder_profile,
    get_reranker_profile,
    rerank_cache_key,
)
from app.services import analysis as analysis_service  # noqa: E402

HEADING_ONLY_MAX_CHARS = 80
EMBED_DIM = 512
RRF_K_DEFAULT = 60
MIN_RERANK_DEFAULT = 0.30
TOP_K_DEFAULT = 12
SECTION_CAP_DEFAULT = 3
MMR_LAMBDA_DEFAULT = 0.7
RERANK_MAX_CHARS_DEFAULT = 4000
PARENT_BUDGET_DEFAULT = 800
DEDUPE_PER_PAGE_DEFAULT = 3
CHUNK_MAX_TOKENS_DEFAULT = 500
EMBEDDER_LIMIT_DEFAULT = 350

REVIEW_FLAGS = (
    "figureAdjacent",
    "headingFontDisagreement",
    "gradeMissing",
    "overLimit",
)

GOLD_MINIMUMS = {
    "answerable": 60,
    "out_of_corpus": 10,
    "needs_table": 15,
    "numeric": 10,
    "spans_pages": 10,
}

# Dev/test split (Task 1): deterministic, stratified by topic x tag signature,
# fixed by a seeded hash of the question id.
SPLIT_SEED = "chunking-bakeoff-split-v1"
SPLIT_DEV_RATIO = 0.7
SPLIT_VALUES = ("dev", "test", "all")
CI_Z_95 = 1.959963984540054


@dataclass(frozen=True)
class Strategy:
    """One configuration compared in the bake-off."""

    id: str
    chunker: str
    target_tokens: int
    header_content: str
    include_header: bool
    parent_expansion: bool
    label: str


STRATEGIES: tuple[Strategy, ...] = (
    Strategy(
        id="S0",
        chunker="page_bounded_v2",
        target_tokens=220,
        header_content="basic",
        include_header=False,
        parent_expansion=False,
        label="page_bounded_v2, header not in vector (baseline)",
    ),
    Strategy(
        id="S1",
        chunker="page_bounded_v2",
        target_tokens=220,
        header_content="basic",
        include_header=True,
        parent_expansion=False,
        label="page_bounded_v2 + basic header in vector",
    ),
    Strategy(
        id="S2",
        chunker="structure_v3",
        target_tokens=220,
        header_content="basic",
        include_header=False,
        parent_expansion=False,
        label="structure_v3, header not in vector",
    ),
    Strategy(
        id="S3",
        chunker="structure_v3",
        target_tokens=220,
        header_content="structured",
        include_header=True,
        parent_expansion=False,
        label="structure_v3 + structured header in vector",
    ),
    Strategy(
        id="S4",
        chunker="structure_v3",
        target_tokens=220,
        header_content="structured",
        include_header=True,
        parent_expansion=True,
        label="S3 + parent expansion for drafter context",
    ),
    Strategy(
        id="S5a",
        chunker="structure_v3",
        target_tokens=150,
        header_content="structured",
        include_header=True,
        parent_expansion=False,
        label="S3 with CHUNK_TARGET_TOKENS=150",
    ),
    Strategy(
        id="S5b",
        chunker="structure_v3",
        target_tokens=300,
        header_content="structured",
        include_header=True,
        parent_expansion=False,
        label="S3 with CHUNK_TARGET_TOKENS=300",
    ),
)

STRATEGY_BY_ID = {strategy.id: strategy for strategy in STRATEGIES}


@dataclass
class BakeoffConfig:
    """Retrieval settings shared by every strategy (from app settings)."""

    rrf_k: int = RRF_K_DEFAULT
    candidate_limit: int = 80
    min_rerank: float = MIN_RERANK_DEFAULT
    top_k: int = TOP_K_DEFAULT
    section_cap: int = SECTION_CAP_DEFAULT
    mmr_enabled: bool = True
    mmr_lambda: float = MMR_LAMBDA_DEFAULT
    rerank_max_chars: int = RERANK_MAX_CHARS_DEFAULT
    dedupe_per_page: int = DEDUPE_PER_PAGE_DEFAULT
    parent_budget_tokens: int = PARENT_BUDGET_DEFAULT
    embedder_limit: int = EMBEDDER_LIMIT_DEFAULT
    chunk_max_tokens: int = CHUNK_MAX_TOKENS_DEFAULT
    rerank_candidate_limit: int = 0
    non_evidence_policy: str = "include"

    @classmethod
    def from_settings(cls, settings: Any) -> BakeoffConfig:
        return cls(
            rrf_k=int(getattr(settings, "rrf_k", RRF_K_DEFAULT)),
            candidate_limit=int(getattr(settings, "vector_candidate_limit", 80)),
            min_rerank=float(getattr(settings, "min_rerank", MIN_RERANK_DEFAULT)),
            top_k=int(getattr(settings, "top_k", TOP_K_DEFAULT)),
            section_cap=int(getattr(settings, "section_cap", SECTION_CAP_DEFAULT)),
            mmr_enabled=bool(getattr(settings, "mmr_enabled", True)),
            mmr_lambda=float(getattr(settings, "mmr_lambda", MMR_LAMBDA_DEFAULT)),
            rerank_max_chars=int(
                getattr(settings, "rerank_max_chars", RERANK_MAX_CHARS_DEFAULT)
            ),
            parent_budget_tokens=int(
                getattr(settings, "parent_expansion_budget_tokens", PARENT_BUDGET_DEFAULT)
            ),
            embedder_limit=EMBEDDER_LIMIT_DEFAULT,
            chunk_max_tokens=int(
                getattr(settings, "chunk_max_tokens", CHUNK_MAX_TOKENS_DEFAULT)
            ),
            non_evidence_policy=str(
                getattr(settings, "non_evidence_policy", "include")
            ),
        )


@dataclass
class Unit:
    """One embeddable retrieval unit with everything the metrics need."""

    id: str
    document_id: str
    title: str
    page: int
    page_start: int
    page_end: int
    unit_type: str
    table: bool
    section: str
    section_path: list[str]
    recommendation: Any
    grade: str
    strength: str
    flags: dict[str, Any]
    text: str
    normalized_text: str
    context_header: str
    embedding_input: str
    rerank_input: str
    content_hash: str
    normalized_hash: str
    parent_id: str
    text_source: str
    boundary_reason: str
    embed_tokens: int
    raw_tokens: int
    truncated: bool
    heading_only: bool
    over_limit: bool
    review_reasons: tuple[str, ...]
    evidence_eligible: bool = True
    non_evidence_type: str | None = None


@dataclass
class StrategyIndex:
    """All units built by one strategy over the corpus."""

    strategy: Strategy
    units: list[Unit]
    parents: dict[tuple[str, str], Unit]
    total_units: int
    by_unit_type: dict[str, int]
    units_by_doc: dict[str, list[Unit]] = field(default_factory=dict)
    non_evidence_units: int = 0
    non_evidence_by_type: dict[str, int] = field(default_factory=dict)
    non_evidence_policy: str = "include"

    def __post_init__(self) -> None:
        self.by_id = {unit.id: unit for unit in self.units}
        if not self.units_by_doc:
            for unit in self.units:
                self.units_by_doc.setdefault(unit.document_id, []).append(unit)


def _round(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def _pct(part: int, total: int) -> float:
    if not total:
        return 0.0
    return round(100.0 * part / total, 2)


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    low = int(math.floor(pos))
    high = int(math.ceil(pos))
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


# ---------------------------------------------------------------------------
# Gold set
# ---------------------------------------------------------------------------


def load_gold(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _split_tags(question: dict[str, Any]) -> tuple[str, ...]:
    tags: list[str] = []
    if question.get("needsTable"):
        tags.append("table")
    if question.get("numeric"):
        tags.append("numeric")
    if question.get("spansPages"):
        tags.append("spans_pages")
    return tuple(tags)


def split_hash(question_id: str, *, seed: str = SPLIT_SEED) -> float:
    """Deterministic uniform [0, 1) value from the seeded question id hash."""
    digest = hashlib.sha256(f"{seed}:{question_id}".encode()).hexdigest()
    return int(digest[:16], 16) / float(1 << 64)


def assign_splits(
    gold: dict[str, Any],
    *,
    seed: str = SPLIT_SEED,
    dev_ratio: float = SPLIT_DEV_RATIO,
) -> dict[str, Any]:
    """Assign every question to ``dev`` or ``test`` in place (deterministic).

    Questions are stratified by ``(topic, tag signature)`` where the tag
    signature is the subset of (table, numeric, spans_pages). Within each
    stratum, question ids are ordered by ``split_hash(id)`` and the first
    ``round(dev_ratio * n)`` (minimum 1, maximum n-1) go to dev; a singleton
    stratum goes to dev when its hash is below ``dev_ratio``. The result is
    reproducible from the question id alone and independent of input order.
    """
    questions = list(gold.get("questions") or [])
    strata: dict[tuple[str, tuple[str, ...]], list[dict[str, Any]]] = {}
    for question in questions:
        qid = str(question.get("id") or "")
        if not qid:
            raise ValueError("question without id cannot be split")
        key = (str(question.get("topic") or ""), _split_tags(question))
        strata.setdefault(key, []).append(question)
    for key in sorted(strata):
        group = strata[key]
        ordered = sorted(
            group,
            key=lambda q: (split_hash(str(q["id"]), seed=seed), str(q["id"])),
        )
        n = len(ordered)
        if n == 1:
            dev_count = 1 if split_hash(str(ordered[0]["id"]), seed=seed) < dev_ratio else 0
        else:
            dev_count = max(1, min(n - 1, int(math.floor(dev_ratio * n + 0.5))))
        for position, question in enumerate(ordered):
            question["split"] = "dev" if position < dev_count else "test"
    return gold_split_counts(gold)


def gold_split_counts(gold: dict[str, Any]) -> dict[str, Any]:
    """Counts per split, overall and for the gold minimum categories."""
    questions = list(gold.get("questions") or [])
    counts: dict[str, Any] = {
        "total": len(questions),
        "answerable": sum(1 for q in questions if q.get("answerable")),
        "out_of_corpus": sum(1 for q in questions if not q.get("answerable")),
        "needs_table": sum(
            1 for q in questions if q.get("answerable") and q.get("needsTable")
        ),
        "numeric": sum(
            1 for q in questions if q.get("answerable") and q.get("numeric")
        ),
        "spans_pages": sum(
            1 for q in questions if q.get("answerable") and q.get("spansPages")
        ),
    }
    for split in ("dev", "test"):
        subset = [q for q in questions if q.get("split") == split]
        counts[split] = len(subset)
        counts[f"{split}_answerable"] = sum(
            1 for q in subset if q.get("answerable")
        )
        counts[f"{split}_out_of_corpus"] = sum(
            1 for q in subset if not q.get("answerable")
        )
        counts[f"{split}_needs_table"] = sum(
            1 for q in subset if q.get("answerable") and q.get("needsTable")
        )
        counts[f"{split}_numeric"] = sum(
            1 for q in subset if q.get("answerable") and q.get("numeric")
        )
        counts[f"{split}_spans_pages"] = sum(
            1 for q in subset if q.get("answerable") and q.get("spansPages")
        )
    counts["unassigned"] = sum(
        1 for q in questions if q.get("split") not in ("dev", "test")
    )
    return counts


def filter_gold_by_split(gold: dict[str, Any], split: str) -> dict[str, Any]:
    """Return a copy of the gold set restricted to one split."""
    if split not in SPLIT_VALUES:
        raise ValueError(f"Unknown split: {split!r}")
    if split == "all":
        return {**gold, "questions": list(gold.get("questions") or [])}
    return {
        **gold,
        "questions": [
            question
            for question in (gold.get("questions") or [])
            if question.get("split") == split
        ],
    }


def wilson_interval(
    hits: int, n: int, *, z: float = CI_Z_95
) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 0.0)
    phat = hits / n
    denominator = 1.0 + z * z / n
    center = (phat + z * z / (2.0 * n)) / denominator
    margin = (
        z
        * math.sqrt(
            (phat * (1.0 - phat) + z * z / (4.0 * n)) / n
        )
        / denominator
    )
    return (max(0.0, center - margin), min(1.0, center + margin))


def mcnemar_exact_p(lost: int, gained: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pair counts."""
    discordant = int(lost) + int(gained)
    if discordant <= 0:
        return 1.0
    tail = sum(
        math.comb(discordant, k)
        for k in range(min(int(lost), int(gained)) + 1)
    )
    p_value = 2.0 * tail * (0.5**discordant)
    return min(1.0, float(p_value))


def paired_comparison(
    strategies: dict[str, dict[str, Any]], baseline_id: str = "S0"
) -> dict[str, Any]:
    """Paired per-question comparison of every strategy against a baseline."""
    if baseline_id not in strategies:
        return {
            "baseline": baseline_id,
            "available": False,
            "reason": f"baseline strategy {baseline_id} not in this run",
            "strategies": {},
        }
    base_metrics = _metrics_of(strategies[baseline_id])
    base_rows = {
        str(row.get("id")): row for row in (base_metrics.get("questions") or [])
    }
    paired_metrics = (
        "recall_at_5_after_rerank",
        "recall_at_10_after_rerank",
        "answer_in_context",
    )
    out: dict[str, dict[str, Any]] = {}
    for sid, entry in strategies.items():
        if sid == baseline_id:
            continue
        metrics = _metrics_of(entry)
        rows = {
            str(row.get("id")): row
            for row in (metrics.get("questions") or [])
            if row.get("answerable")
        }
        comparison: dict[str, Any] = {}
        all_ids = sorted(set(base_rows) | set(rows))
        for metric in paired_metrics:
            gained: list[str] = []
            lost: list[str] = []
            baseline_hits = current_hits = both = counted = 0
            for qid in all_ids:
                base_row = base_rows.get(qid)
                current_row = rows.get(qid)
                answerable_row = current_row or base_row or {}
                if not answerable_row.get("answerable", True):
                    continue
                counted += 1
                base_hit = bool(base_row.get(metric)) if base_row else False
                current_hit = bool(current_row.get(metric)) if current_row else False
                baseline_hits += int(base_hit)
                current_hits += int(current_hit)
                if base_hit and current_hit:
                    both += 1
                elif current_hit:
                    gained.append(qid)
                elif base_hit:
                    lost.append(qid)
            p_value = mcnemar_exact_p(len(lost), len(gained))
            distinguishable = p_value < 0.05
            comparison[metric] = {
                "n": counted,
                "baseline_hits": baseline_hits,
                "current_hits": current_hits,
                "both_hits": both,
                "gained": len(gained),
                "lost": len(lost),
                "net": len(gained) - len(lost),
                "gained_ids": sorted(gained),
                "lost_ids": sorted(lost),
                "mcnemar_p": _round(p_value, 4),
                "distinguishable": distinguishable,
                "noise_statement": (
                    f"distinguishable from noise (exact McNemar p={p_value:.4f})"
                    if distinguishable
                    else "not distinguishable from noise "
                    f"(exact McNemar p={p_value:.4f} >= 0.05)"
                ),
            }
        changed: list[dict[str, Any]] = []
        for qid in all_ids:
            base_row = base_rows.get(qid) or {}
            current_row = rows.get(qid) or {}
            if not (current_row or base_row).get("answerable", True):
                continue
            base_hit = bool(base_row.get("recall_at_5_after_rerank"))
            current_hit = bool(current_row.get("recall_at_5_after_rerank"))
            if base_hit == current_hit:
                continue
            changed.append(
                {
                    "id": qid,
                    "topic": current_row.get("topic", base_row.get("topic", "")),
                    "tags": current_row.get("tags") or base_row.get("tags") or [],
                    "direction": "gained" if current_hit else "lost",
                    "baseline_rank": base_row.get("first_hit_rank"),
                    "current_rank": current_row.get("first_hit_rank"),
                    "baseline_answer_in_context": bool(
                        base_row.get("answer_in_context")
                    ),
                    "current_answer_in_context": bool(
                        current_row.get("answer_in_context")
                    ),
                }
            )
        out[sid] = {
            "metrics": comparison,
            "changed_questions": changed,
        }
    return {
        "baseline": baseline_id,
        "available": True,
        "reason": "",
        "strategies": out,
    }


def _ci_entry(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    hits = sum(1 for row in rows if row.get(key))
    n = len(rows)
    low, high = wilson_interval(hits, n)
    return {
        "hits": hits,
        "n": n,
        "low": _round(low, 4),
        "high": _round(high, 4),
    }


def validate_gold(gold: dict[str, Any]) -> dict[str, Any]:
    """Schema and minimum-count checks for the gold set."""
    errors: list[str] = []
    questions = list(gold.get("questions") or [])
    known_docs = {
        str(doc.get("documentId"))
        for doc in (gold.get("documents") or [])
        if doc.get("documentId")
    }
    seen_ids: set[str] = set()
    for question in questions:
        qid = str(question.get("id") or "")
        if not qid:
            errors.append("question without id")
            continue
        if qid in seen_ids:
            errors.append(f"{qid}: duplicate question id")
        seen_ids.add(qid)
        if str(question.get("reviewer") or "").strip():
            errors.append(f"{qid}: reviewer must stay empty until a clinician signs")
        if question.get("split") not in ("dev", "test"):
            errors.append(
                f"{qid}: split must be 'dev' or 'test' "
                f"(got {question.get('split')!r})"
            )
        expected = list(question.get("expected") or [])
        answerable = bool(question.get("answerable"))
        if answerable:
            if not expected:
                errors.append(f"{qid}: answerable question has no expected units")
            for unit in expected:
                doc = str(unit.get("documentId") or "")
                page = unit.get("page")
                text = str(unit.get("text") or "")
                text_hash = str(unit.get("textHash") or "")
                if not doc or not isinstance(page, int) or page < 1 or not text:
                    errors.append(
                        f"{qid}: expected unit needs documentId, page>=1 and text"
                    )
                    continue
                if known_docs and doc not in known_docs:
                    errors.append(f"{qid}: unknown documentId {doc}")
                want = chunker.content_hash(chunker.normalize(text))[:12]
                if text_hash != want:
                    errors.append(f"{qid}: textHash {text_hash!r} != {want!r}")
            if question.get("spansPages"):
                pages = {int(unit.get("page") or 0) for unit in expected}
                if len(pages) < 2:
                    errors.append(
                        f"{qid}: spansPages needs expected units on >=2 pages"
                    )
        elif expected:
            errors.append(f"{qid}: out-of-corpus question must have no expected units")
    counts = {
        "total": len(questions),
        "answerable": sum(1 for q in questions if q.get("answerable")),
        "out_of_corpus": sum(1 for q in questions if not q.get("answerable")),
        "needs_table": sum(
            1 for q in questions if q.get("answerable") and q.get("needsTable")
        ),
        "numeric": sum(
            1 for q in questions if q.get("answerable") and q.get("numeric")
        ),
        "spans_pages": sum(
            1 for q in questions if q.get("answerable") and q.get("spansPages")
        ),
        "reviewer_signed": sum(1 for q in questions if q.get("reviewer")),
    }
    counts.update(gold_split_counts(gold))
    for key, minimum in GOLD_MINIMUMS.items():
        if counts[key] < minimum:
            errors.append(
                f"gold set needs at least {minimum} {key} questions "
                f"(has {counts[key]})"
            )
    return {"counts": counts, "errors": errors, "ok": not errors}


def expected_matches_unit(expected: dict[str, Any], unit: Unit) -> bool:
    """Gold matching rule from docs/chunking/DECISION.md."""
    if str(expected.get("documentId") or "") != unit.document_id:
        return False
    try:
        page = int(expected.get("page") or 0)
    except (TypeError, ValueError):
        return False
    if not (unit.page_start <= page <= unit.page_end):
        return False
    hash_prefix = str(expected.get("textHash") or "").strip().lower()
    if hash_prefix and (
        unit.normalized_hash.startswith(hash_prefix)
        or unit.content_hash.startswith(hash_prefix)
    ):
        return True
    snippet = chunker.normalize(str(expected.get("text") or ""))
    return bool(snippet) and snippet in unit.normalized_text


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------


def variant_key(strategy: Strategy, *, max_tokens: int = CHUNK_MAX_TOKENS_DEFAULT) -> str:
    return (
        f"{strategy.chunker}|target={strategy.target_tokens}|"
        f"header={strategy.header_content}|max={max_tokens}"
    )


def plan_for_strategy(
    strategy: Strategy, *, max_tokens: int = CHUNK_MAX_TOKENS_DEFAULT
) -> dict[str, Any]:
    return {
        "structureEnabled": True,
        "chunkerStrategy": strategy.chunker,
        "targetTokens": strategy.target_tokens,
        "embeddingHeaderContent": strategy.header_content,
        "maxTokens": max_tokens,
    }


def _unit_from_chunk(
    document_id: str,
    title: str,
    chunk: dict[str, Any],
    *,
    index: int,
    strategy: Strategy,
    counter: Any,
    max_tokens: int,
    page_signals: dict[int, Any] | None = None,
    page_count: int | None = None,
) -> Unit:
    text = str(chunk.get("text") or "").strip()
    page = int(chunk.get("page") or 0)
    page_start = int(chunk.get("pageStart") or page)
    page_end = int(chunk.get("pageEnd") or page)
    unit_type = str(chunk.get("unitType") or "legacy")
    flags = dict(chunk.get("flags") or {})
    section = str(chunk.get("section") or "")
    header = str(chunk.get("contextHeader") or "")
    embedding_input = chunker.embedding_input(
        chunk,
        include_header=strategy.include_header,
        include_semantic=False,
    )
    rerank_input = str(chunk.get("embeddingText") or "").strip()
    if not rerank_input:
        rerank_input = chunker.embedding_text(chunk) or text
    raw_tokens = int(counter.count(text))
    embed_count = int(counter.count(embedding_input))
    limit = int(counter.max_seq_length)
    normalized_text = chunker.normalize(text)
    heading_only = (
        len(text) < HEADING_ONLY_MAX_CHARS and bool(text) and chunker.is_heading(text)
    )
    over_limit = bool(flags.get("overLimit")) or raw_tokens > max_tokens
    reasons: list[str] = []
    if bool(chunk.get("table")):
        reasons.append("table")
    if over_limit:
        reasons.append("overLimit")
    for name in REVIEW_FLAGS:
        if name == "overLimit":
            continue
        if bool(flags.get(name)):
            reasons.append(name)
    if heading_only:
        reasons.append("headingOnly")
    if "evidenceEligible" in chunk:
        evidence_eligible = bool(chunk.get("evidenceEligible", True))
        non_evidence_type = chunk.get("nonEvidenceType")
    else:
        non_evidence_type = evidence_eligibility.classify_unit(
            text,
            section=section or None,
            section_path=[str(part) for part in (chunk.get("sectionPath") or [])]
            or None,
            page_signals=(page_signals or {}).get(page),
            page_number=page or None,
            page_count=page_count,
            is_table=str(chunk.get("unitType") or "") == "table"
            or bool(chunk.get("table")),
        )
        evidence_eligible = non_evidence_type is None
    return Unit(
        id=f"{document_id}#{index}",
        document_id=document_id,
        title=title,
        page=page,
        page_start=page_start,
        page_end=page_end,
        unit_type=unit_type,
        table=bool(chunk.get("table")),
        section=section,
        section_path=[str(part) for part in (chunk.get("sectionPath") or [])],
        recommendation=chunk.get("recommendation"),
        grade=str(chunk.get("grade") or ""),
        strength=str(chunk.get("strength") or ""),
        flags=flags,
        text=text,
        normalized_text=normalized_text,
        context_header=header,
        embedding_input=embedding_input,
        rerank_input=rerank_input,
        content_hash=str(chunk.get("contentHash") or chunker.content_hash(text)),
        normalized_hash=chunker.content_hash(normalized_text),
        parent_id=str(chunk.get("parentId") or ""),
        text_source=str(chunk.get("textSource") or ""),
        boundary_reason=str(chunk.get("boundaryReason") or ""),
        embed_tokens=embed_count,
        raw_tokens=raw_tokens,
        truncated=embed_count > limit,
        heading_only=heading_only,
        over_limit=over_limit,
        review_reasons=tuple(reasons),
        evidence_eligible=evidence_eligible,
        non_evidence_type=non_evidence_type,
    )


def build_strategy_index(
    documents: list[dict[str, Any]],
    strategy: Strategy,
    counter: Any,
    *,
    max_tokens: int = CHUNK_MAX_TOKENS_DEFAULT,
    non_evidence_policy: str = "include",
) -> StrategyIndex:
    """Build embeddable units and parent context units for one strategy.

    ``documents`` is a list of ``{"documentId", "title", "chunks"}`` where each
    chunk is a dict as produced by the chunker (parents included). Optional
    ``page_signals``/``page_count`` let unlabelled chunks be classified with
    the same deterministic evidence-eligibility rules as production.
    Under ``exclude``/``index_but_filter`` non-evidence units are dropped from
    the retrieval index and counted separately.
    """
    policy = str(non_evidence_policy or "include").strip().lower()
    if policy not in {"exclude", "index_but_filter", "include"}:
        policy = "include"
    units: list[Unit] = []
    parents: dict[tuple[str, str], Unit] = {}
    total = 0
    by_type: Counter[str] = Counter()
    non_evidence_units = 0
    non_evidence_by_type: Counter[str] = Counter()
    for document in documents:
        document_id = str(document["documentId"])
        title = str(document.get("title") or document_id)
        page_signals = document.get("page_signals") or {}
        page_count = document.get("page_count")
        for index, chunk in enumerate(document.get("chunks") or []):
            unit = _unit_from_chunk(
                document_id,
                title,
                chunk,
                index=index,
                strategy=strategy,
                counter=counter,
                max_tokens=max_tokens,
                page_signals=page_signals,
                page_count=page_count,
            )
            total += 1
            by_type[unit.unit_type] += 1
            if unit.unit_type == "parent":
                parent_key = str(chunk.get("parentKey") or chunk.get("parentId") or "")
                parents[(document_id, parent_key)] = unit
                continue
            if policy != "include" and not unit.evidence_eligible:
                non_evidence_units += 1
                non_evidence_by_type[unit.non_evidence_type or "unknown"] += 1
                continue
            units.append(unit)
    return StrategyIndex(
        strategy=strategy,
        units=units,
        parents=parents,
        total_units=total,
        by_unit_type=dict(sorted(by_type.items())),
        non_evidence_units=non_evidence_units,
        non_evidence_by_type=dict(sorted(non_evidence_by_type.items())),
        non_evidence_policy=policy,
    )


# ---------------------------------------------------------------------------
# Offline deterministic backend (screening proxy)
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "before", "but",
        "by", "can", "could", "did", "do", "does", "during", "for", "from",
        "had", "has", "have", "here", "how", "if", "in", "into", "is", "it",
        "its", "may", "might", "must", "no", "not", "of", "on", "or", "per",
        "should", "than", "that", "the", "their", "then", "there", "these",
        "this", "those", "to", "via", "vs", "was", "were", "what", "when",
        "where", "which", "who", "whom", "why", "will", "with", "would",
    }
)


def tokenize(text: str) -> list[str]:
    return [
        token
        for token in _TOKEN_RE.findall(str(text or "").lower())
        if len(token) > 1 and token not in STOPWORDS
    ]


def hashed_embedding(tokens: list[str], dim: int = EMBED_DIM) -> list[float]:
    """Signed feature-hashing bag-of-words vector (L2-normalised)."""
    vector = [0.0] * dim
    for token in tokens:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[bucket] += sign
    norm = math.sqrt(sum(value * value for value in vector))
    if norm <= 0:
        return vector
    return [value / norm for value in vector]


def cosine(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    norm = math.sqrt(sum(a * a for a in left)) * math.sqrt(
        sum(b * b for b in right)
    )
    return dot / norm if norm else 0.0


class BM25:
    """Small in-memory BM25 index over token lists (inverted postings)."""

    def __init__(
        self, documents: list[list[str]], *, k1: float = 1.2, b: float = 0.75
    ) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(documents)
        self.term_freqs = [Counter(tokens) for tokens in documents]
        self.doc_lens = [len(tokens) for tokens in documents]
        self.avgdl = (
            sum(self.doc_lens) / self.n_docs if self.n_docs else 0.0
        )
        doc_freq: Counter[str] = Counter()
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for index, freqs in enumerate(self.term_freqs):
            for term, freq in freqs.items():
                doc_freq[term] += 1
                self.postings.setdefault(term, []).append((index, freq))
        self.idf = {
            term: math.log(
                1.0 + (self.n_docs - count + 0.5) / (count + 0.5)
            )
            for term, count in doc_freq.items()
        }
        self.default_idf = (
            math.log(1.0 + (self.n_docs + 0.5) / 0.5) if self.n_docs else 0.0
        )

    def search(self, query_tokens: list[str], limit: int) -> list[tuple[int, float]]:
        scores: dict[int, float] = {}
        for token in query_tokens:
            postings = self.postings.get(token)
            if not postings:
                continue
            idf = self.idf.get(token, self.default_idf)
            for index, freq in postings:
                length = self.doc_lens[index]
                denominator = freq + self.k1 * (
                    1.0 - self.b + self.b * length / (self.avgdl or 1.0)
                )
                scores[index] = scores.get(index, 0.0) + (
                    idf * freq * (self.k1 + 1.0) / denominator
                )
        scored = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return scored[:limit]


class _BackendBase:
    """Shared vector/BM25 search over precomputed unit embeddings."""

    name = "base"
    description = ""

    def __init__(
        self,
        units: list[Unit],
        embeddings: list[list[float]],
        *,
        dim: int = EMBED_DIM,
    ) -> None:
        self.dim = dim
        self.units = units
        self.embeddings = embeddings
        self.embedding_by_id = {
            unit.id: vector
            for unit, vector in zip(units, embeddings, strict=True)
        }
        self.bm25 = BM25(
            [tokenize(f"{unit.text} {unit.section}") for unit in units]
        )
        self._token_cache: dict[str, set[str]] = {}
        self._matrix: Any = None
        try:
            import numpy as np

            if units:
                self._matrix = np.asarray(embeddings, dtype=np.float32)
            self._np = np
        except Exception:
            self._np = None

    def vector_search(self, query_vector: list[float], limit: int) -> list[int]:
        if self._matrix is not None:
            np = self._np
            query = np.asarray(query_vector, dtype=np.float32)
            similarities = self._matrix @ query
            order = np.lexsort((np.arange(similarities.shape[0]), -similarities))
            return [int(index) for index in order[:limit]]
        scored = [
            (index, cosine(query_vector, vector))
            for index, vector in enumerate(self.embeddings)
        ]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return [index for index, _ in scored[:limit]]

    def text_search(self, query: str, limit: int) -> list[int]:
        return [
            index
            for index, _ in self.bm25.search(tokenize(query), limit)
        ]


class OfflineBackend(_BackendBase):
    """Deterministic offline scorer used when no inference server is reachable."""

    name = "offline-proxy"
    description = (
        "hashed bag-of-words cosine (512d) + BM25(k1=1.2,b=0.75) over text+section "
        "+ IDF-weighted query-term coverage rerank on embeddingText"
    )

    def __init__(self, units: list[Unit], *, dim: int = EMBED_DIM) -> None:
        self._embed_cache: dict[str, list[float]] = {}
        embeddings = [
            hashed_embedding(tokenize(unit.embedding_input), dim) for unit in units
        ]
        super().__init__(units, embeddings, dim=dim)

    def embed(self, texts: list[str], mode: str = "document") -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = self._embed_cache.get(text)
            if vector is None:
                vector = hashed_embedding(tokenize(text), self.dim)
                self._embed_cache[text] = vector
            vectors.append(vector)
        return vectors

    def rerank(self, query: str, pairs: list[str]) -> list[float]:
        """IDF-weighted query-term coverage of each rerank input (0..1)."""
        query_tokens = list(dict.fromkeys(tokenize(query)))
        if not query_tokens:
            return [0.0 for _ in pairs]
        weights = {
            token: self.bm25.idf.get(token, self.bm25.default_idf)
            for token in query_tokens
        }
        total = sum(weights.values()) or 1.0
        scores: list[float] = []
        for pair in pairs:
            tokens = self._token_cache.get(pair)
            if tokens is None:
                tokens = set(tokenize(pair))
                self._token_cache[pair] = tokens
            hit = sum(weight for token, weight in weights.items() if token in tokens)
            scores.append(round(hit / total, 6))
        return scores


class LiveDiskCache:
    """SQLite-backed cache for live embeddings and rerank scores.

    Lets a long Colab-backed run resume after a tunnel drop or process
    restart without re-embedding or re-reranking completed items.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS embeddings ("
            "key TEXT PRIMARY KEY, vector BLOB NOT NULL)"
        )
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS rerank ("
            "key TEXT PRIMARY KEY, score REAL NOT NULL)"
        )
        self._conn.commit()

    def get_embedding(self, key: str) -> list[float] | None:
        row = self._conn.execute(
            "SELECT vector FROM embeddings WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        values = array("f")
        values.frombytes(row[0])
        return list(values)

    def put_embeddings(self, items: list[tuple[str, list[float]]]) -> None:
        if not items:
            return
        self._conn.executemany(
            "INSERT OR REPLACE INTO embeddings(key, vector) VALUES (?, ?)",
            [(key, array("f", vector).tobytes()) for key, vector in items],
        )
        self._conn.commit()

    def get_rerank(self, key: str) -> float | None:
        row = self._conn.execute(
            "SELECT score FROM rerank WHERE key = ?", (key,)
        ).fetchone()
        return None if row is None else float(row[0])

    def put_rerank(self, items: list[tuple[str, float]]) -> None:
        if not items:
            return
        self._conn.executemany(
            "INSERT OR REPLACE INTO rerank(key, score) VALUES (?, ?)", items
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()


class LiveBackend(_BackendBase):
    """Real inference backend: embeddings and reranking from the Colab server.

    Uses the same HTTP protocol as ``ColabProvider`` (``POST /embed`` and
    ``POST /rerank`` with the ``X-Inference-Token`` header and at most 64
    items per request).  Rerank scores are sigmoid-normalised to 0..1 exactly
    like the production client.  Batches are length-sorted (scores are per
    document, so order is restored afterwards) and both embedding vectors and
    rerank scores can be shared across strategies through caches.
    """

    name = "colab-live"
    description = "PubMedBERT embeddings + bge-reranker via the Colab inference server"

    def __init__(
        self,
        units: list[Unit],
        *,
        base_url: str,
        token: str,
        timeout: float = 120.0,
        batch_size: int = 64,
        rerank_max_chars: int = RERANK_MAX_CHARS_DEFAULT,
        embed_cache: dict[str, list[float]] | None = None,
        rerank_cache: dict[str, float] | None = None,
        disk_cache: LiveDiskCache | None = None,
        progress: Any = None,
        max_retries: int = 3,
        retry_delay: float = 5.0,
        embedder_id: str | None = None,
        reranker_id: str | None = None,
    ) -> None:
        if not base_url or not token:
            raise ValueError("Live backend requires a Colab base URL and token")
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = float(timeout)
        self.batch_size = max(1, int(batch_size))
        self.rerank_max_chars = int(rerank_max_chars)
        self.max_retries = max(0, int(max_retries))
        self.retry_delay = max(0.0, float(retry_delay))
        self._client = httpx.Client(timeout=self.timeout, verify=False)
        self._embed_cache: dict[str, list[float]] = (
            embed_cache if embed_cache is not None else {}
        )
        self._rerank_cache: dict[str, float] = (
            rerank_cache if rerank_cache is not None else {}
        )
        self._disk_cache = disk_cache
        self._progress = progress
        self._rerank_calls = 0
        self.embed_stats: dict[str, float] = {
            "requests": 0,
            "texts": 0,
            "wall_ms": 0.0,
        }
        self.rerank_stats: dict[str, float] = {
            "requests": 0,
            "pairs": 0,
            "wall_ms": 0.0,
        }
        self.peak_vram_mb = 0.0
        self.health = self._fetch_health()
        self.embedder_profile = self._effective_embedder_profile(
            get_embedder_profile(embedder_id)
        )
        self.reranker_profile = self._effective_reranker_profile(
            get_reranker_profile(reranker_id)
        )
        self._embedding_model = self.embedder_profile.query_model
        self._reranker_model = self.reranker_profile.model
        self.description = (
            f"{self.embedder_profile.id} embeddings + "
            f"{self.reranker_profile.id} via the inference server "
            f"(embedding={self._embedding_model}@"
            f"{self.embedder_profile.document_revision[:8]}, "
            f"reranker={self._reranker_model}@"
            f"{self.reranker_profile.revision[:8]})"
        )
        texts = [unit.embedding_input for unit in units]
        embeddings = self.embed(texts)
        dim = len(embeddings[0]) if embeddings else EMBED_DIM
        super().__init__(units, embeddings, dim=dim)

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        attempts = self.max_retries + 1
        last_error: RuntimeError | None = None
        for attempt in range(attempts):
            try:
                response = self._client.request(
                    method,
                    f"{self.base_url}{path}",
                    headers={
                        "X-Inference-Token": self.token,
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
            except httpx.TransportError as exc:
                last_error = RuntimeError(
                    f"inference {path} request failed: {type(exc).__name__}: {exc}"
                )
            else:
                if response.status_code >= 500:
                    last_error = RuntimeError(
                        f"inference {path} returned HTTP {response.status_code}: "
                        f"{response.text[:300]}"
                    )
                elif response.status_code >= 400:
                    raise RuntimeError(
                        f"inference {path} returned HTTP {response.status_code}: "
                        f"{response.text[:300]}"
                    )
                else:
                    return response.json()
            if attempt < attempts - 1:
                delay = self.retry_delay * (2**attempt)
                if self._progress:
                    self._progress(
                        f"retry {path} in {delay:.0f}s (attempt {attempt + 1}/{attempts})"
                    )
                time.sleep(delay)
        if last_error is not None:
            raise last_error
        raise RuntimeError(f"inference {path} failed without a response")

    def _fetch_health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def _effective_embedder_profile(self, profile: EmbedderProfile) -> EmbedderProfile:
        """Use server-reported profile metadata when present (legacy fallback)."""
        embedders = self.health.get("embedders")
        info = embedders.get(profile.id) if isinstance(embedders, dict) else None
        if isinstance(info, dict):
            updates = {
                name: info[name]
                for name in (
                    "query_model",
                    "document_model",
                    "query_revision",
                    "document_revision",
                    "query_prefix",
                    "document_prefix",
                    "query_max_seq_length",
                    "document_max_seq_length",
                    "pooling",
                    "dtype",
                    "normalize",
                    "loader",
                    "append_eos",
                    "padding_side",
                )
                if info.get(name) is not None
            }
            return replace(profile, **updates) if updates else profile
        legacy = self.health.get("embedding_model")
        if legacy and str(legacy) != profile.document_model:
            return replace(
                profile, query_model=str(legacy), document_model=str(legacy)
            )
        return profile

    def _effective_reranker_profile(self, profile: RerankerProfile) -> RerankerProfile:
        rerankers = self.health.get("rerankers")
        info = rerankers.get(profile.id) if isinstance(rerankers, dict) else None
        if isinstance(info, dict):
            updates = {
                name: info[name]
                for name in (
                    "model",
                    "revision",
                    "max_length",
                    "score_activation",
                    "batch_size",
                    "input_format",
                    "dtype",
                    "loader",
                )
                if info.get(name) is not None
            }
            return replace(profile, **updates) if updates else profile
        legacy = self.health.get("reranker_model")
        if legacy and str(legacy) != profile.model:
            return replace(profile, model=str(legacy))
        return profile

    def _record_peak(self, data: Any) -> None:
        if not isinstance(data, dict):
            return
        value = data.get("peak_vram_mb")
        if value is None:
            return
        try:
            self.peak_vram_mb = max(self.peak_vram_mb, float(value))
        except (TypeError, ValueError):
            return

    def _embed_batch(self, texts: list[str], mode: str = "document") -> list[list[float]]:
        if not texts:
            return []
        started = time.perf_counter()
        data = self._request(
            "POST",
            "/embed",
            {
                "texts": texts,
                "mode": mode,
                "embedder_id": self.embedder_profile.id,
            },
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.embed_stats["requests"] += 1
        self.embed_stats["texts"] += len(texts)
        self.embed_stats["wall_ms"] += elapsed_ms
        self._record_peak(data)
        vectors = data.get("vectors") or []
        if len(vectors) != len(texts):
            raise RuntimeError(
                "Embedding response count does not match input count "
                f"({len(vectors)} != {len(texts)})"
            )
        result = [[float(value) for value in vector] for vector in vectors]
        dim = len(result[0])
        if any(len(vector) != dim for vector in result):
            raise RuntimeError("Embedding response contains inconsistent dimensions")
        return result

    def _embed_key(self, text: str, mode: str = "document") -> str:
        return embedding_cache_key(self.embedder_profile, mode, text)

    def embed(self, texts: list[str], mode: str = "document") -> list[list[float]]:
        missing: list[str] = []
        for text in dict.fromkeys(texts):
            if self._embed_key(text, mode) in self._embed_cache:
                continue
            if self._disk_cache is not None:
                cached = self._disk_cache.get_embedding(self._embed_key(text, mode))
                if cached is not None:
                    self._embed_cache[self._embed_key(text, mode)] = cached
                    continue
            missing.append(text)
        missing.sort(key=len)
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start : start + self.batch_size]
            vectors = self._embed_batch(batch, mode)
            for text, vector in zip(batch, vectors, strict=True):
                self._embed_cache[self._embed_key(text, mode)] = vector
            if self._disk_cache is not None:
                self._disk_cache.put_embeddings(
                    [
                        (self._embed_key(text, mode), vector)
                        for text, vector in zip(batch, vectors, strict=True)
                    ]
                )
            if self._progress and len(missing) > self.batch_size:
                done = min(start + len(batch), len(missing))
                self._progress(f"embed {done}/{len(missing)}")
        return [self._embed_cache[self._embed_key(text, mode)] for text in texts]

    def rerank(self, query: str, pairs: list[str]) -> list[float]:
        if not pairs:
            return []
        keys = [
            rerank_cache_key(
                self.reranker_profile, query, str(pair)[: self.rerank_max_chars]
            )
            for pair in pairs
        ]
        pending_docs: dict[str, str] = {}
        for key, pair in zip(keys, pairs, strict=True):
            if key in self._rerank_cache or key in pending_docs:
                continue
            if self._disk_cache is not None:
                cached = self._disk_cache.get_rerank(key)
                if cached is not None:
                    self._rerank_cache[key] = cached
                    continue
            pending_docs[key] = str(pair)[: self.rerank_max_chars]
        ordered_keys = sorted(pending_docs, key=lambda key: len(pending_docs[key]))
        for start in range(0, len(ordered_keys), self.batch_size):
            batch_keys = ordered_keys[start : start + self.batch_size]
            batch = [pending_docs[key] for key in batch_keys]
            started = time.perf_counter()
            data = self._request(
                "POST",
                "/rerank",
                {
                    "query": query,
                    "documents": batch,
                    "reranker_id": self.reranker_profile.id,
                },
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self.rerank_stats["requests"] += 1
            self.rerank_stats["pairs"] += len(batch)
            self.rerank_stats["wall_ms"] += elapsed_ms
            self._record_peak(data)
            batch_scores = [float(score) for score in data.get("scores", [])]
            if len(batch_scores) != len(batch):
                raise RuntimeError(
                    "Rerank response count does not match document count "
                    f"({len(batch_scores)} != {len(batch)})"
                )
            # New servers return already-activated scores and name the
            # activation; legacy servers returned raw logits.
            if (
                "score_activation" not in data
                and batch_scores
                and (min(batch_scores) < 0 or max(batch_scores) > 1)
            ):
                batch_scores = [
                    1.0 / (1.0 + math.exp(-score)) for score in batch_scores
                ]
            for key, score in zip(batch_keys, batch_scores, strict=True):
                self._rerank_cache[key] = score
            if self._disk_cache is not None:
                self._disk_cache.put_rerank(
                    list(zip(batch_keys, batch_scores, strict=True))
                )
            self._rerank_calls += 1
            if self._progress and self._rerank_calls % 20 == 0:
                self._progress(f"rerank requests {self._rerank_calls}")
        return [float(self._rerank_cache[key]) for key in keys]

    def close(self) -> None:
        self._client.close()


# ---------------------------------------------------------------------------
# Retrieval mirror
# ---------------------------------------------------------------------------


def _parent_stats(
    sources: dict[str, dict[str, Any]],
    allocated: dict[str, str],
    budget_tokens: int,
) -> dict[str, int]:
    """Replay pipeline.allocate_parent_context's loop to record skip reasons."""
    remaining = int(budget_tokens)
    expanded = skipped_budget = skipped_same = skipped_missing = 0
    parent_tokens = 0
    for source_id, source in sources.items():
        if source.get("_parentMissing"):
            skipped_missing += 1
            continue
        text = str(source.get("parentText") or "").strip()
        if not text:
            continue
        if rag_pipeline._norm(text) == rag_pipeline._norm(
            str(source.get("text") or "")
        ):
            skipped_same += 1
            continue
        cost = embed_tokens.estimate_tokens(text)
        if cost > remaining:
            skipped_budget += 1
            continue
        remaining -= cost
        if source_id in allocated:
            expanded += 1
            parent_tokens += cost
        else:
            skipped_budget += 1
    return {
        "expanded": expanded,
        "skipped_budget": skipped_budget,
        "skipped_same_text": skipped_same,
        "skipped_missing": skipped_missing,
        "parent_tokens": parent_tokens,
    }


def retrieve_query(
    index: StrategyIndex,
    backend: OfflineBackend,
    query: str,
    config: BakeoffConfig,
    counter: Any,
) -> dict[str, Any]:
    """Mirror AtlasRetriever.retrieve + drafter context for one question."""
    started = time.perf_counter()
    units = index.units
    by_id = index.by_id
    variants = query_expansion.expand_query(query, max_variants=3)
    query_vectors = backend.embed(variants, mode="query")

    rrf_scores: dict[str, float] = {}
    order: list[str] = []
    seen: set[str] = set()

    def add(unit_id: str) -> None:
        if unit_id not in seen:
            seen.add(unit_id)
            order.append(unit_id)

    for query_vector in query_vectors:
        for rank, position in enumerate(
            backend.vector_search(query_vector, config.candidate_limit)
        ):
            unit_id = units[position].id
            add(unit_id)
            rrf_scores[unit_id] = rrf_scores.get(unit_id, 0.0) + 1.0 / (
                config.rrf_k + rank + 1
            )

    text_positions: list[int] = []
    seen_text: set[int] = set()
    for variant in [query, *variants[1:]]:
        for position in backend.text_search(variant, config.candidate_limit):
            if position in seen_text:
                continue
            seen_text.add(position)
            text_positions.append(position)
    for rank, position in enumerate(text_positions):
        unit_id = units[position].id
        add(unit_id)
        rrf_scores[unit_id] = rrf_scores.get(unit_id, 0.0) + 1.0 / (
            config.rrf_k + rank + 1
        )

    ordered_ids = sorted(order, key=lambda uid: rrf_scores[uid], reverse=True)
    before_rerank = list(ordered_ids)
    if config.rerank_candidate_limit > 0:
        ordered_ids = ordered_ids[: config.rerank_candidate_limit]

    pairs = [
        by_id[uid].rerank_input[: config.rerank_max_chars] for uid in ordered_ids
    ]
    rerank_scores = backend.rerank(query, pairs) if pairs else []
    reranked = sorted(
        zip(ordered_ids, rerank_scores, strict=True),
        key=lambda item: item[1],
        reverse=True,
    )
    after_rerank = [
        {"id": uid, "score": float(score)} for uid, score in reranked
    ]
    latency_ms = (time.perf_counter() - started) * 1000.0

    results: list[dict[str, Any]] = []
    for uid, score in reranked:
        if score < config.min_rerank:
            continue
        unit = by_id[uid]
        results.append(
            {
                "chunk_id": unit.id,
                "document_id": unit.document_id,
                "section": unit.section or "General",
                "page": str(unit.page),
                "text": unit.text,
                "strength": unit.grade or unit.strength or "",
                "rerank_score": float(score),
                "unit": unit,
            }
        )
    results.sort(key=lambda item: item["rerank_score"], reverse=True)
    results, _ = analysis_service._dedupe_evidence_trace(
        results, per_page=config.dedupe_per_page
    )
    results, _ = analysis_service._section_cap_trace(results, config.section_cap)
    if config.mmr_enabled and len(results) > 1:
        results = analysis_service._mmr_select(
            results, backend.embedding_by_id, config.top_k, config.mmr_lambda
        )
    results = results[: config.top_k]

    sources: dict[str, dict[str, Any]] = {}
    for position, result in enumerate(results, 1):
        unit = result["unit"]
        source_id = f"S{position}"
        parent_text = ""
        parent_missing = False
        if unit.parent_id:
            parent = index.parents.get((unit.document_id, unit.parent_id))
            if parent is not None:
                parent_text = parent.text
            else:
                parent_missing = True
        sources[source_id] = {
            "id": source_id,
            "label": "Guideline (FINAL)",
            "section": unit.section or "General",
            "page": str(unit.page),
            "strength": unit.grade or unit.strength or "",
            "text": unit.text.strip(),
            "parentText": parent_text,
            "_parentMissing": parent_missing,
        }

    strategy = index.strategy
    if strategy.parent_expansion:
        allocated = rag_pipeline.allocate_parent_context(
            sources,
            enabled=True,
            budget_tokens=config.parent_budget_tokens,
        )
        parent_stats = _parent_stats(
            sources, allocated, config.parent_budget_tokens
        )
        parent_stats["enabled"] = True
    else:
        allocated = {}
        parent_stats = {
            "enabled": False,
            "expanded": 0,
            "skipped_budget": 0,
            "skipped_same_text": 0,
            "skipped_missing": 0,
            "parent_tokens": 0,
        }
    context = rag_pipeline.context_text(sources, allocated)
    return {
        "before_rerank": before_rerank,
        "after_rerank": after_rerank,
        "final_ids": [result["chunk_id"] for result in results],
        "context": context,
        "context_tokens": int(counter.count(context)),
        "latency_ms": latency_ms,
        "parent_stats": parent_stats,
    }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def index_metrics(
    index: StrategyIndex, counter: Any, *, max_tokens: int
) -> dict[str, Any]:
    units = index.units
    truncated = [unit for unit in units if unit.truncated]
    review = [unit for unit in units if unit.review_reasons]
    reasons: Counter[str] = Counter()
    for unit in units:
        reasons.update(unit.review_reasons)
    return {
        "units_embeddable": len(units),
        "units_embeddable_before_filter": len(units) + index.non_evidence_units,
        "units_parents": index.total_units - len(units) - index.non_evidence_units,
        "units_total": index.total_units,
        "non_evidence_policy": index.non_evidence_policy,
        "non_evidence_units_filtered": index.non_evidence_units,
        "non_evidence_by_type": dict(index.non_evidence_by_type),
        "by_unit_type": dict(index.by_unit_type),
        "merged_units": sum(1 for unit in units if unit.unit_type == "merged"),
        "embedding_truncated_units": len(truncated),
        "truncation_rate_pct": _pct(len(truncated), len(units)),
        "max_embed_tokens": max((unit.embed_tokens for unit in units), default=0),
        "avg_embed_tokens": _round(
            _mean([float(unit.embed_tokens) for unit in units]), 1
        ),
        "units_needing_review": len(review),
        "units_needing_review_pct": _pct(len(review), len(units)),
        "review_by_reason": dict(sorted(reasons.items())),
    }


def match_expected_units(
    index: StrategyIndex, questions: list[dict[str, Any]]
) -> dict[str, list[list[str]]]:
    """For each question, unit ids matching each expected unit."""
    out: dict[str, list[list[str]]] = {}
    for question in questions:
        qid = str(question.get("id") or "")
        per_expected: list[list[str]] = []
        for expected in question.get("expected") or []:
            document_id = str(expected.get("documentId") or "")
            hits = [
                unit.id
                for unit in index.units_by_doc.get(document_id, [])
                if expected_matches_unit(expected, unit)
            ]
            per_expected.append(hits)
        out[qid] = per_expected
    return out


def _hit_at(ranking: list[str], k: int, hit_ids: set[str]) -> bool:
    return any(uid in hit_ids for uid in ranking[:k])


def _question_tags(question: dict[str, Any]) -> list[str]:
    tags: list[str] = []
    if question.get("needsTable"):
        tags.append("table")
    if question.get("numeric"):
        tags.append("numeric")
    if question.get("spansPages"):
        tags.append("spans_pages")
    return tags


def evaluate_strategy(
    index: StrategyIndex,
    gold: dict[str, Any],
    backend: OfflineBackend,
    config: BakeoffConfig,
    counter: Any,
) -> dict[str, Any]:
    """Run every gold question through the retrieval mirror and aggregate."""
    questions = list(gold.get("questions") or [])
    matches = match_expected_units(index, questions)
    answerable_rows: list[dict[str, Any]] = []
    ooc_rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    ctx_answerable: list[float] = []
    ctx_ooc: list[float] = []
    ctx_all: list[float] = []
    parent_expanded = parent_budget = parent_same = parent_missing = 0
    parent_tokens_total = 0
    questions_with_parent = 0
    expanded_question_tokens: list[float] = []
    gold_in_index_count = 0

    for question in questions:
        qid = str(question.get("id") or "")
        query = str(question.get("question") or "")
        result = retrieve_query(index, backend, query, config, counter)
        latency = float(result["latency_ms"])
        latencies.append(latency)
        ctx_tokens = int(result["context_tokens"])
        ctx_all.append(float(ctx_tokens))
        parent = result["parent_stats"]
        parent_expanded += int(parent["expanded"])
        parent_budget += int(parent["skipped_budget"])
        parent_same += int(parent["skipped_same_text"])
        parent_missing += int(parent["skipped_missing"])
        parent_tokens_total += int(parent["parent_tokens"])
        if parent["expanded"]:
            questions_with_parent += 1
            expanded_question_tokens.append(float(parent["parent_tokens"]))

        before = result["before_rerank"]
        after_ids = [item["id"] for item in result["after_rerank"]]
        after_scores = [float(item["score"]) for item in result["after_rerank"]]
        tags = _question_tags(question)
        row: dict[str, Any] = {
            "id": qid,
            "topic": str(question.get("topic") or ""),
            "answerable": bool(question.get("answerable")),
            "tags": tags,
            "context_tokens": ctx_tokens,
            "latency_ms": _round(latency, 3),
            "final_unit_ids": result["final_ids"],
            "parent_expanded": int(parent["expanded"]),
            "parent_skipped_budget": int(parent["skipped_budget"]),
            "parent_skipped_missing": int(parent["skipped_missing"]),
            "parent_tokens": int(parent["parent_tokens"]),
        }
        if question.get("answerable"):
            per_expected = matches.get(qid) or []
            hit_ids = {uid for hits in per_expected for uid in hits}
            gold_in_index = any(bool(hits) for hits in per_expected)
            if gold_in_index:
                gold_in_index_count += 1

            first_rank = next(
                (
                    position
                    for position, uid in enumerate(after_ids, 1)
                    if uid in hit_ids
                ),
                None,
            )
            first_rank_before = next(
                (
                    position
                    for position, uid in enumerate(before, 1)
                    if uid in hit_ids
                ),
                None,
            )
            context_norm = chunker.normalize(result["context"])
            snippets = [
                chunker.normalize(str(expected.get("text") or ""))
                for expected in (question.get("expected") or [])
                if str(expected.get("text") or "").strip()
            ]
            answer_in_context = any(
                snippet and snippet in context_norm for snippet in snippets
            )
            ctx_answerable.append(float(ctx_tokens))
            row.update(
                {
                    "gold_in_index": gold_in_index,
                    "recall_at_5_before_rerank": _hit_at(before, 5, hit_ids),
                    "recall_at_10_before_rerank": _hit_at(before, 10, hit_ids),
                    "recall_at_5_after_rerank": _hit_at(after_ids, 5, hit_ids),
                    "recall_at_10_after_rerank": _hit_at(after_ids, 10, hit_ids),
                    "first_hit_rank": first_rank,
                    "first_hit_rank_before_rerank": first_rank_before,
                    "mrr": _round(1.0 / first_rank, 4) if first_rank else 0.0,
                    "answer_in_context": answer_in_context,
                }
            )
            answerable_rows.append(row)
        else:
            top5 = after_scores[:5]
            ctx_ooc.append(float(ctx_tokens))
            row.update(
                {
                    "false_retrieve_top5": any(
                        score >= config.min_rerank for score in top5
                    ),
                    "false_retrieve_top1": bool(
                        after_scores and after_scores[0] >= config.min_rerank
                    ),
                    "top1_score": _round(after_scores[0], 4)
                    if after_scores
                    else 0.0,
                }
            )
            ooc_rows.append(row)

    n_answerable = len(answerable_rows)
    n_ooc = len(ooc_rows)
    units_info = index_metrics(index, counter, max_tokens=config.chunk_max_tokens)

    def rate(rows: list[dict[str, Any]], key: str) -> float:
        if not rows:
            return 0.0
        return _round(sum(1.0 for row in rows if row.get(key)) / len(rows), 4)

    def rate_pct(rows: list[dict[str, Any]], key: str) -> float:
        if not rows:
            return 0.0
        return _pct(sum(1 for row in rows if row.get(key)), len(rows))

    def tag_breakdown() -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for tag in ("table", "numeric", "spans_pages"):
            rows = [row for row in answerable_rows if tag in row["tags"]]
            out[tag] = {
                "n": len(rows),
                "recall_at_5_after_rerank": rate(rows, "recall_at_5_after_rerank"),
                "recall_at_5_after_rerank_ci95": _ci_entry(
                    rows, "recall_at_5_after_rerank"
                ),
                "recall_at_10_after_rerank": rate(rows, "recall_at_10_after_rerank"),
                "recall_at_10_after_rerank_ci95": _ci_entry(
                    rows, "recall_at_10_after_rerank"
                ),
                "answer_in_context_pct": rate_pct(rows, "answer_in_context"),
                "answer_in_context_ci95": _ci_entry(rows, "answer_in_context"),
            }
        return out

    parent_candidates = parent_expanded + parent_budget + parent_same
    parent_expansion = {
        "enabled": bool(index.strategy.parent_expansion),
        "budget_tokens": int(config.parent_budget_tokens),
        "expanded": parent_expanded,
        "skipped_missing": parent_missing,
        "skipped_budget": parent_budget,
        "skipped_same_text": parent_same,
        "questions_with_expansion": questions_with_parent,
        "avg_parent_tokens_per_question": _round(
            parent_tokens_total / len(questions), 2
        )
        if questions
        else 0.0,
        "avg_parent_tokens_when_expanded": _round(
            _mean(expanded_question_tokens), 2
        ),
        "parent_tokens_total": parent_tokens_total,
        "skipped_budget_pct_of_parent_candidates": _pct(
            parent_budget, parent_candidates
        ),
    }

    metrics: dict[str, Any] = {
        "questions_total": len(questions),
        "questions_answerable": n_answerable,
        "questions_out_of_corpus": n_ooc,
        "recall_at_5_before_rerank": rate(
            answerable_rows, "recall_at_5_before_rerank"
        ),
        "recall_at_10_before_rerank": rate(
            answerable_rows, "recall_at_10_before_rerank"
        ),
        "recall_at_5_after_rerank": rate(
            answerable_rows, "recall_at_5_after_rerank"
        ),
        "recall_at_5_after_rerank_ci95": _ci_entry(
            answerable_rows, "recall_at_5_after_rerank"
        ),
        "recall_at_10_after_rerank": rate(
            answerable_rows, "recall_at_10_after_rerank"
        ),
        "recall_at_10_after_rerank_ci95": _ci_entry(
            answerable_rows, "recall_at_10_after_rerank"
        ),
        "recall_at_5_before_rerank_ci95": _ci_entry(
            answerable_rows, "recall_at_5_before_rerank"
        ),
        "recall_at_10_before_rerank_ci95": _ci_entry(
            answerable_rows, "recall_at_10_before_rerank"
        ),
        "mrr": _round(
            _mean([float(row["mrr"]) for row in answerable_rows]), 4
        ),
        "answer_in_context_pct": rate_pct(answerable_rows, "answer_in_context"),
        "answer_in_context_ci95": _ci_entry(answerable_rows, "answer_in_context"),
        "avg_context_tokens_answerable": _round(_mean(ctx_answerable), 1),
        "avg_context_tokens_out_of_corpus": _round(_mean(ctx_ooc), 1),
        "avg_context_tokens_all": _round(_mean(ctx_all), 1),
        "latency_ms_mean": _round(_mean(latencies), 3),
        "latency_ms_p50": _round(_percentile(latencies, 0.50), 3),
        "latency_ms_p95": _round(_percentile(latencies, 0.95), 3),
        "gold_match_coverage_pct": _pct(gold_in_index_count, n_answerable),
        "out_of_corpus_false_retrieve_top5": sum(
            1 for row in ooc_rows if row.get("false_retrieve_top5")
        ),
        "out_of_corpus_false_retrieve_top5_pct": rate_pct(
            ooc_rows, "false_retrieve_top5"
        ),
        "out_of_corpus_false_retrieve_top1": sum(
            1 for row in ooc_rows if row.get("false_retrieve_top1")
        ),
        "out_of_corpus_false_retrieve_top1_pct": rate_pct(
            ooc_rows, "false_retrieve_top1"
        ),
        "by_tag": tag_breakdown(),
        "parent_expansion": parent_expansion,
        "questions": answerable_rows + ooc_rows,
    }
    metrics.update(units_info)
    return metrics


# ---------------------------------------------------------------------------
# Decision rule and compare mode
# ---------------------------------------------------------------------------


def _metrics_of(entry: dict[str, Any]) -> dict[str, Any]:
    return entry.get("metrics") if "metrics" in entry else entry


def baseline_regressions(
    metrics: dict[str, Any], baseline: dict[str, Any]
) -> list[str]:
    """Regressions of one strategy against S0 (compare mode + decision rule)."""
    flags: list[str] = []
    if metrics["recall_at_5_after_rerank"] < baseline["recall_at_5_after_rerank"]:
        flags.append("recall_at_5_after_rerank_lower_than_S0")
    if metrics["truncation_rate_pct"] > 0:
        flags.append("embedding_truncation_above_0")
    if metrics["avg_context_tokens_all"] > baseline["avg_context_tokens_all"]:
        flags.append("avg_context_tokens_higher_than_S0")
    if (
        metrics["out_of_corpus_false_retrieve_top5"]
        > baseline["out_of_corpus_false_retrieve_top5"]
    ):
        flags.append("out_of_corpus_false_retrieves_higher_than_S0")
    return flags


def previous_regressions(
    metrics: dict[str, Any], previous: dict[str, Any]
) -> list[str]:
    """Regressions of one strategy against its own previous run."""
    flags: list[str] = []
    pairs = (
        ("recall_at_5_after_rerank", "lower", "recall_at_5_after_rerank_lower"),
        ("recall_at_10_after_rerank", "lower", "recall_at_10_after_rerank_lower"),
        ("mrr", "lower", "mrr_lower"),
        ("answer_in_context_pct", "lower", "answer_in_context_pct_lower"),
        ("truncation_rate_pct", "higher", "truncation_rate_higher"),
        ("avg_context_tokens_all", "higher", "avg_context_tokens_higher"),
        (
            "out_of_corpus_false_retrieve_top5",
            "higher",
            "out_of_corpus_false_retrieves_higher",
        ),
        ("units_needing_review", "higher", "units_needing_review_higher"),
    )
    for key, direction, flag in pairs:
        old = previous.get(key)
        new = metrics.get(key)
        if old is None or new is None:
            continue
        if direction == "lower" and new < old:
            flags.append(flag)
        if direction == "higher" and new > old:
            flags.append(flag)
    return flags


def select_winner(strategies: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Apply the fixed decision rule from docs/chunking/DECISION.md."""
    if "S0" not in strategies:
        return {
            "winner": None,
            "rule": "S0 missing; cannot apply decision rule",
            "eligible": [],
            "eligibility": {},
        }
    baseline = _metrics_of(strategies["S0"])
    eligibility: dict[str, dict[str, Any]] = {}
    for sid in STRATEGY_BY_ID:
        if sid not in strategies:
            continue
        metrics = _metrics_of(strategies[sid])
        if sid == "S0":
            eligibility[sid] = {
                "qualifies": False,
                "reasons": ["baseline strategy (kept if no other qualifies)"],
            }
            continue
        reasons: list[str] = []
        if (
            metrics["recall_at_5_after_rerank"]
            < baseline["recall_at_5_after_rerank"]
        ):
            reasons.append("recall@5 after rerank lower than S0")
        if metrics["truncation_rate_pct"] > 0:
            reasons.append("embedding truncation rate above 0")
        if (
            metrics["avg_context_tokens_all"]
            >= baseline["avg_context_tokens_all"]
        ):
            reasons.append("avg context tokens not lower than S0")
        eligibility[sid] = {"qualifies": not reasons, "reasons": reasons}
    eligible = [sid for sid, item in eligibility.items() if item["qualifies"]]
    if not eligible:
        return {
            "winner": "S0",
            "rule": (
                "No strategy satisfied recall@5>=S0, truncation=0 and lower "
                "context tokens; keep S0."
            ),
            "eligible": [],
            "eligibility": eligibility,
        }
    eligible.sort(
        key=lambda sid: (
            -_metrics_of(strategies[sid])["recall_at_5_after_rerank"],
            _metrics_of(strategies[sid])["avg_context_tokens_all"],
            -_metrics_of(strategies[sid])["recall_at_10_after_rerank"],
            _metrics_of(strategies[sid])["out_of_corpus_false_retrieve_top5"],
            _metrics_of(strategies[sid])["units_needing_review"],
        )
    )
    return {
        "winner": eligible[0],
        "rule": (
            "Highest recall@5 after rerank among strategies with "
            "recall@5>=S0, truncation=0 and lower avg context tokens; "
            "tie-breaks: lower context tokens, higher recall@10, fewer "
            "out-of-corpus false retrieves, fewer review units."
        ),
        "eligible": eligible,
        "eligibility": eligibility,
    }


def compare_runs(previous: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """Compare a current run against a previous run and flag regressions."""
    prev_strategies = previous.get("strategies") or {}
    cur_strategies = current.get("strategies") or {}
    baseline = (
        _metrics_of(cur_strategies["S0"]) if "S0" in cur_strategies else None
    )
    rows: dict[str, dict[str, Any]] = {}
    for sid, entry in cur_strategies.items():
        metrics = _metrics_of(entry)
        prev_metrics = (
            _metrics_of(prev_strategies[sid]) if sid in prev_strategies else None
        )
        vs_s0 = (
            baseline_regressions(metrics, baseline)
            if baseline is not None and sid != "S0"
            else []
        )
        vs_prev = (
            previous_regressions(metrics, prev_metrics)
            if prev_metrics is not None
            else []
        )
        rows[sid] = {
            "recall_at_5_after_rerank": {
                "previous": prev_metrics.get("recall_at_5_after_rerank")
                if prev_metrics
                else None,
                "current": metrics["recall_at_5_after_rerank"],
            },
            "recall_at_10_after_rerank": {
                "previous": prev_metrics.get("recall_at_10_after_rerank")
                if prev_metrics
                else None,
                "current": metrics["recall_at_10_after_rerank"],
            },
            "mrr": {
                "previous": prev_metrics.get("mrr") if prev_metrics else None,
                "current": metrics["mrr"],
            },
            "avg_context_tokens_all": {
                "previous": prev_metrics.get("avg_context_tokens_all")
                if prev_metrics
                else None,
                "current": metrics["avg_context_tokens_all"],
            },
            "truncation_rate_pct": {
                "previous": prev_metrics.get("truncation_rate_pct")
                if prev_metrics
                else None,
                "current": metrics["truncation_rate_pct"],
            },
            "out_of_corpus_false_retrieve_top5": {
                "previous": prev_metrics.get(
                    "out_of_corpus_false_retrieve_top5"
                )
                if prev_metrics
                else None,
                "current": metrics["out_of_corpus_false_retrieve_top5"],
            },
            "regressions_vs_s0": vs_s0,
            "regressions_vs_previous": vs_prev,
            "status": "regression" if (vs_s0 or vs_prev) else "ok",
        }
    prev_winner = (previous.get("decision") or {}).get("winner")
    cur_winner = (current.get("decision") or {}).get("winner")
    return {
        "previous_generated_at": previous.get("generated_at"),
        "current_generated_at": current.get("generated_at"),
        "baseline_strategy": "S0" if baseline is not None else None,
        "previous_winner": prev_winner,
        "current_winner": cur_winner,
        "winner_changed": prev_winner != cur_winner,
        "regression_count": sum(
            1 for row in rows.values() if row["status"] == "regression"
        ),
        "strategies": rows,
    }


# ---------------------------------------------------------------------------
# Bake-off run
# ---------------------------------------------------------------------------


def collect_pdf_paths(pdf_args: list[str], pdf_dir: str | None) -> list[Path]:
    paths: list[Path] = []
    for item in pdf_args:
        path = Path(item)
        if not path.is_file():
            raise SystemExit(f"PDF not found: {path}")
        paths.append(path)
    if pdf_dir:
        directory = Path(pdf_dir)
        if not directory.is_dir():
            raise SystemExit(f"PDF directory not found: {directory}")
        paths.extend(sorted(directory.glob("*.pdf")))
    deduped: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        deduped.append(path)
    return deduped


def _rerank_key(model: str, query: str, document: str) -> bytes:
    digest = hashlib.blake2b(digest_size=16)
    digest.update(model.encode("utf-8"))
    digest.update(b"\x00")
    digest.update(query.encode("utf-8"))
    digest.update(b"\x00")
    digest.update(document.encode("utf-8"))
    return digest.digest()


def _prefixed_progress(strategy_id: str, reporter: Any | None) -> Any | None:
    if reporter is None:
        return None
    return lambda message: reporter(f"{strategy_id} {message}")


def run_bakeoff(
    pdf_paths: list[Path],
    gold: dict[str, Any],
    gold_validation: dict[str, Any],
    *,
    strategies: list[str] | None = None,
    settings: Any | None = None,
    counter: Any | None = None,
    config: BakeoffConfig | None = None,
    progress: Any | None = None,
    backend_kind: str = "offline",
    live_config: dict[str, Any] | None = None,
    rerank_candidate_limit: int = 0,
    chunk_cache_path: Path | None = None,
    live_cache_path: Path | str | None = None,
    split: str = "dev",
    final: bool = False,
    baseline: str = "S0",
    non_evidence_policy: str | None = None,
) -> dict[str, Any]:
    """Build every selected strategy, run the gold set and return the report."""
    import chunk_audit

    if backend_kind not in {"offline", "live"}:
        raise SystemExit(f"Unknown backend: {backend_kind}")
    if split not in SPLIT_VALUES:
        raise SystemExit(f"Unknown split: {split}")
    if split in ("test", "all") and not final:
        raise SystemExit(
            "The test split is reserved for milestone runs; pass --final "
            "to report --split test/all."
        )
    eval_gold = filter_gold_by_split(gold, split)
    if not eval_gold.get("questions"):
        raise SystemExit(f"No gold questions in split {split!r}")
    live_options = dict(live_config or {})
    if backend_kind == "live" and (
        not live_options.get("base_url") or not live_options.get("token")
    ):
        raise SystemExit(
            "Live backend requires a Colab base URL and token "
            "(--colab-url/--colab-token or COLAB_BASE_URL/COLAB_TOKEN)."
        )
    live_embed_cache: dict[str, list[float]] = {}
    live_rerank_cache: dict[str, float] = {}
    disk_cache = LiveDiskCache(live_cache_path) if live_cache_path else None

    if settings is None:
        from app.core.config import get_settings

        settings = get_settings()
    if counter is None:
        counter = embed_tokens.get_token_counter(settings.embedding_model)
    if config is None:
        config = BakeoffConfig.from_settings(settings)
    if rerank_candidate_limit:
        config.rerank_candidate_limit = int(rerank_candidate_limit)
    if non_evidence_policy:
        config.non_evidence_policy = str(non_evidence_policy).strip().lower()
    chunk_cache: dict[str, dict[str, list[dict[str, Any]]]] = {}
    if chunk_cache_path is not None:
        chunk_cache_path = Path(chunk_cache_path)
        if chunk_cache_path.exists():
            chunk_cache = json.loads(chunk_cache_path.read_text(encoding="utf-8"))
    selected_ids = list(strategies) if strategies else [s.id for s in STRATEGIES]
    unknown = [sid for sid in selected_ids if sid not in STRATEGY_BY_ID]
    if unknown:
        raise SystemExit(f"Unknown strategies: {', '.join(unknown)}")
    selected = [STRATEGY_BY_ID[sid] for sid in selected_ids]
    started = datetime.now(UTC)

    parsed = []
    for pdf_path in pdf_paths:
        if progress:
            progress(f"parse {pdf_path.name}")
        parsed.append(chunk_audit.parse_pdf_pages(pdf_path))

    variant_cache: dict[tuple[str, str], dict[str, Any]] = {}
    signals_cache: dict[str, tuple[dict[int, Any], int]] = {}

    def page_signals_for(item: Any) -> tuple[dict[int, Any], int]:
        cached_signals = signals_cache.get(item.name)
        if cached_signals is None:
            signals = {
                int(page.get("page") or 0): evidence_eligibility.analyze_page(
                    str(page.get("text") or "")
                )
                for page in item.pages
            }
            cached_signals = (signals, int(item.page_count))
            signals_cache[item.name] = cached_signals
        return cached_signals

    def documents_for(strategy: Strategy) -> list[dict[str, Any]]:
        key = variant_key(strategy, max_tokens=config.chunk_max_tokens)
        documents: list[dict[str, Any]] = []
        for item in parsed:
            cache_key = (item.name, key)
            cached = variant_cache.get(cache_key)
            if cached is None:
                chunks = chunk_cache.get(item.name, {}).get(key)
                if chunks is None:
                    if progress:
                        progress(f"chunk {item.name} [{key}]")
                    built = chunk_audit.build_document_from_pages(
                        item,
                        settings,
                        plan=plan_for_strategy(
                            strategy, max_tokens=config.chunk_max_tokens
                        ),
                        token_counter=counter,
                    )
                    chunks = built.chunks
                    if chunk_cache_path is not None:
                        chunk_cache.setdefault(item.name, {})[key] = chunks
                        chunk_cache_path.parent.mkdir(parents=True, exist_ok=True)
                        chunk_cache_path.write_text(
                            json.dumps(chunk_cache, ensure_ascii=False),
                            encoding="utf-8",
                        )
                elif progress:
                    progress(f"chunk cache hit {item.name} [{key}]")
                signals, page_count = page_signals_for(item)
                cached = {
                    "documentId": item.name,
                    "title": item.title,
                    "chunks": chunks,
                    "pageCount": item.page_count,
                    "page_signals": signals,
                    "page_count": page_count,
                }
                variant_cache[cache_key] = cached
            documents.append(cached)
        return documents

    results: dict[str, dict[str, Any]] = {}
    backend_info: dict[str, Any] = {
        "kind": backend_kind,
        "name": OfflineBackend.name,
        "description": OfflineBackend.description,
    }
    for strategy in selected:
        if progress:
            progress(f"evaluate {strategy.id}")
        index = build_strategy_index(
            documents_for(strategy),
            strategy,
            counter,
            max_tokens=config.chunk_max_tokens,
            non_evidence_policy=config.non_evidence_policy,
        )
        backend: Any
        if backend_kind == "live":
            backend = LiveBackend(
                index.units,
                base_url=str(live_options.get("base_url") or ""),
                token=str(live_options.get("token") or ""),
                timeout=float(live_options.get("timeout", 120.0)),
                batch_size=int(live_options.get("batch_size", 64)),
                rerank_max_chars=config.rerank_max_chars,
                embed_cache=live_embed_cache,
                rerank_cache=live_rerank_cache,
                disk_cache=disk_cache,
                progress=_prefixed_progress(strategy.id, progress),
                max_retries=int(live_options.get("max_retries", 3)),
                retry_delay=float(live_options.get("retry_delay", 5.0)),
                embedder_id=live_options.get("embedder_id"),
                reranker_id=live_options.get("reranker_id"),
            )
            backend_info = {
                "kind": "live",
                "name": backend.name,
                "description": backend.description,
                "health": dict(backend.health),
            }
        else:
            backend = OfflineBackend(index.units)
        try:
            metrics = evaluate_strategy(index, eval_gold, backend, config, counter)
        finally:
            if backend_kind == "live":
                backend.close()
        if progress:
            progress(
                f"{strategy.id} done: recall@5 pre="
                f"{metrics['recall_at_5_before_rerank']:.3f} post="
                f"{metrics['recall_at_5_after_rerank']:.3f} "
                f"ctx={metrics['avg_context_tokens_answerable']:.0f} "
                f"trunc={metrics['truncation_rate_pct']:.1f}%"
            )
        results[strategy.id] = {
            "id": strategy.id,
            "label": strategy.label,
            "chunker": strategy.chunker,
            "target_tokens": strategy.target_tokens,
            "header_content": strategy.header_content,
            "include_header": strategy.include_header,
            "parent_expansion": strategy.parent_expansion,
            "metrics": metrics,
        }

    decision = select_winner(results)
    paired = paired_comparison(results, baseline)
    if disk_cache is not None:
        disk_cache.close()
    split_counts = gold_split_counts(eval_gold)
    return {
        "generated_at": started.isoformat(),
        "phase": "C4",
        "backend": backend_info,
        "embedding": {
            "model": str(getattr(settings, "embedding_model", "")),
            "tokenizer": counter.info() if hasattr(counter, "info") else {},
        },
        "corpus": {
            "documents": [
                {"documentId": item.name, "pages": item.page_count}
                for item in parsed
            ],
            "total_pages": sum(item.page_count for item in parsed),
        },
        "gold": {
            "counts": split_counts,
            "full_counts": gold_validation.get("counts", {}),
            "split": split,
            "final": bool(final),
            "validation": gold_validation,
        },
        "split": {
            "name": split,
            "final": bool(final),
            "baseline": baseline,
            "counts": split_counts,
        },
        "config": asdict(config),
        "strategies": results,
        "decision": decision,
        "paired_vs_baseline": paired,
        "notes": [
            (
                "Live Colab inference backend (PubMedBERT embeddings + "
                "bge-reranker) was used for every strategy."
                if backend_kind == "live"
                else "Offline deterministic backend screens all strategies under the "
                "same scorer; re-confirm the winner with the real PubMedBERT / "
                "bge-reranker inference server before any migration."
            ),
            "No database writes and no migration were performed.",
            "Fresh chunking emits no unitType=merged units; section_cap keys on "
            "(document, section) and the parent budget is shared per problem, "
            "so review-merged chunks cannot bypass either cap.",
        ],
    }


def gold_coverage_report(
    indices: dict[str, StrategyIndex], gold: dict[str, Any]
) -> dict[str, Any]:
    """Per-strategy check that every expected unit exists in the index."""
    questions = [
        question for question in (gold.get("questions") or []) if question.get("answerable")
    ]
    report: dict[str, Any] = {}
    for sid, index in indices.items():
        matches = match_expected_units(index, questions)
        missing: list[str] = []
        for question in questions:
            qid = str(question.get("id") or "")
            per_expected = matches.get(qid) or []
            if not any(per_expected):
                missing.append(qid)
        report[sid] = {
            "answerable": len(questions),
            "covered": len(questions) - len(missing),
            "coverage_pct": _pct(len(questions) - len(missing), len(questions)),
            "unmatched_questions": missing,
        }
    return report


# ---------------------------------------------------------------------------
# Markdown output
# ---------------------------------------------------------------------------


def _fmt_fraction_pct(value: float) -> str:
    return f"{100.0 * float(value):.1f}%"


def _fmt_num(value: Any, digits: int = 1) -> str:
    try:
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return "-"


def _strategy_order(result: dict[str, Any]) -> list[str]:
    strategies = result.get("strategies") or {}
    ordered = [sid for sid in STRATEGY_BY_ID if sid in strategies]
    ordered.extend(sid for sid in strategies if sid not in ordered)
    return ordered


def _fmt_ci_suffix(ci: dict[str, Any] | None) -> str:
    if not ci:
        return ""
    try:
        low = 100.0 * float(ci.get("low", 0.0))
        high = 100.0 * float(ci.get("high", 0.0))
    except (TypeError, ValueError):
        return ""
    return f" [{low:.1f}-{high:.1f}]"


def _fmt_fraction_ci(value: float, ci: dict[str, Any] | None = None) -> str:
    return f"{_fmt_fraction_pct(value)}{_fmt_ci_suffix(ci)}"


def _fmt_percent_ci(value: float, ci: dict[str, Any] | None = None) -> str:
    return f"{_fmt_num(value)}%{_fmt_ci_suffix(ci)}"


def _tag_cell(tags: dict[str, dict[str, Any]], name: str) -> str:
    item = tags.get(name) or {}
    return (
        f"{item.get('n', 0)} / "
        f"{_fmt_fraction_ci(item.get('recall_at_5_after_rerank', 0.0), item.get('recall_at_5_after_rerank_ci95'))} / "
        f"{_fmt_percent_ci(item.get('answer_in_context_pct', 0.0), item.get('answer_in_context_ci95'))}"
    )


def _render_paired_sections(
    lines: list[str], result: dict[str, Any]
) -> None:
    paired = result.get("paired_vs_baseline") or {}
    baseline = paired.get("baseline", "S0")
    if not paired.get("available"):
        if paired:
            lines.append(
                f"Paired comparison vs {baseline}: not available "
                f"({paired.get('reason', 'baseline missing')})."
            )
            lines.append("")
        return
    strategy_rows = paired.get("strategies") or {}
    if not strategy_rows:
        return
    lines.append(f"## Paired comparison vs baseline {baseline}")
    lines.append("")
    lines.append(
        "Per-question paired comparison (same questions, same gold set). "
        "`gained` = hit by this strategy but not by the baseline; `lost` = hit "
        "by the baseline but not by this strategy. The p-value is the two-sided "
        "exact McNemar test on the discordant pairs; p >= 0.05 means the "
        "difference is not distinguishable from noise."
    )
    lines.append("")
    lines.append(
        "| Strategy | Metric | Baseline hits | Current hits | Gained (n) | Lost (n) | Net | Gained ids | Lost ids | Exact McNemar p | Verdict |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for sid in _strategy_order(result):
        entry = strategy_rows.get(sid)
        if not entry:
            continue
        for metric, label in (
            ("recall_at_5_after_rerank", "Recall@5 post"),
            ("recall_at_10_after_rerank", "Recall@10 post"),
            ("answer_in_context", "Answer in context"),
        ):
            item = (entry.get("metrics") or {}).get(metric)
            if not item:
                continue
            gained_ids = ", ".join(item.get("gained_ids") or []) or "-"
            lost_ids = ", ".join(item.get("lost_ids") or []) or "-"
            verdict = (
                "distinguishable from noise"
                if item.get("distinguishable")
                else "not distinguishable from noise"
            )
            lines.append(
                f"| {sid} | {label} | {item.get('baseline_hits', 0)} "
                f"| {item.get('current_hits', 0)} | {item.get('gained', 0)} "
                f"| {item.get('lost', 0)} | {item.get('net', 0):+d} "
                f"| {gained_ids} | {lost_ids} "
                f"| {float(item.get('mcnemar_p', 1.0)):.4f} | {verdict} |"
            )
    lines.append("")
    lines.append(
        f"## Per-question loss/gain vs baseline {baseline} (Recall@5 after rerank)"
    )
    lines.append("")
    lines.append(
        "| Strategy | Question | Topic | Tags | Direction | Baseline rank | Current rank | Answer in context baseline -> current |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    any_changed = False
    for sid in _strategy_order(result):
        entry = strategy_rows.get(sid)
        if not entry:
            continue
        for item in entry.get("changed_questions") or []:
            any_changed = True
            base_rank = item.get("baseline_rank")
            cur_rank = item.get("current_rank")
            tags = ", ".join(item.get("tags") or []) or "-"
            lines.append(
                f"| {sid} | {item.get('id', '')} | {item.get('topic', '')} "
                f"| {tags} | {item.get('direction', '')} "
                f"| {base_rank if base_rank is not None else '-'} "
                f"| {cur_rank if cur_rank is not None else '-'} "
                f"| {'yes' if item.get('baseline_answer_in_context') else 'no'}"
                f" -> {'yes' if item.get('current_answer_in_context') else 'no'} |"
            )
    if not any_changed:
        lines.append("| - | - | - | - | - | - | - | - |")
    lines.append("")


def render_markdown(result: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Chunking bake-off results (Phase C4)")
    lines.append("")
    lines.append(f"Generated: {result.get('generated_at', '')}")
    backend = result.get("backend") or {}
    lines.append(f"Backend: {backend.get('name', '')} — {backend.get('description', '')}")
    embedding = result.get("embedding") or {}
    tokenizer = embedding.get("tokenizer") or {}
    if tokenizer:
        lines.append(
            "Embedding tokenizer: "
            f"{tokenizer.get('name', '')} (max_seq_length={tokenizer.get('maxSeqLength', '')}, "
            f"estimated={tokenizer.get('estimated', '')})"
        )
    corpus = result.get("corpus") or {}
    docs = corpus.get("documents") or []
    lines.append(
        f"Corpus: {len(docs)} documents, {corpus.get('total_pages', 0)} pages"
    )
    gold = result.get("gold") or {}
    counts = gold.get("counts") or {}
    lines.append(
        "Gold set: "
        f"{counts.get('answerable', 0)} answerable, "
        f"{counts.get('out_of_corpus', 0)} out-of-corpus "
        f"(table={counts.get('needs_table', 0)}, numeric={counts.get('numeric', 0)}, "
        f"spans_pages={counts.get('spans_pages', 0)})"
    )
    split = result.get("split") or {}
    split_name = split.get("name") or gold.get("split")
    if split_name:
        final_flag = bool(split.get("final", gold.get("final", False)))
        lines.append(
            f"Split: {split_name}"
            + (" (FINAL: test split reported at milestone)" if final_flag else " (not final)")
            + f"; baseline for paired comparison: {split.get('baseline', 'S0')}"
        )
    policy = (result.get("config") or {}).get("non_evidence_policy")
    if policy:
        lines.append(f"Non-evidence policy: {policy}")
    lines.append(
        "Recall cells show the point estimate and the 95% Wilson confidence "
        "interval in brackets; intervals overlap when a difference is small "
        "relative to the dev split size (see the paired comparison section)."
    )
    lines.append("")

    lines.append("## Strategies")
    lines.append("")
    lines.append("| Id | Chunker | Target tokens | Header content | Header in vector | Parent expansion | Label |")
    lines.append("|---|---|---|---|---|---|---|")
    for sid in _strategy_order(result):
        entry = result["strategies"][sid]
        lines.append(
            f"| {sid} | {entry.get('chunker', '')} | {entry.get('target_tokens', '')} "
            f"| {entry.get('header_content', '')} "
            f"| {'yes' if entry.get('include_header') else 'no'} "
            f"| {'yes' if entry.get('parent_expansion') else 'no'} "
            f"| {entry.get('label', '')} |"
        )
    lines.append("")

    lines.append("## Main metrics")
    lines.append("")
    header = (
        "| Strategy | Recall@5 pre [95% CI] | Recall@5 post [95% CI] "
        "| Recall@10 pre [95% CI] | Recall@10 post [95% CI] "
        "| MRR | Answer in context [95% CI] | Avg context tokens (ans / ooc / all) "
        "| Latency mean / p50 / p95 ms | Units (embeddable / total) "
        "| Truncation | Review units | OOC false top-5 | OOC false top-1 |"
    )
    lines.append(header)
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for sid in _strategy_order(result):
        m = result["strategies"][sid]["metrics"]
        lines.append(
            f"| {sid} "
            f"| {_fmt_fraction_ci(m['recall_at_5_before_rerank'], m.get('recall_at_5_before_rerank_ci95'))} "
            f"| {_fmt_fraction_ci(m['recall_at_5_after_rerank'], m.get('recall_at_5_after_rerank_ci95'))} "
            f"| {_fmt_fraction_ci(m['recall_at_10_before_rerank'], m.get('recall_at_10_before_rerank_ci95'))} "
            f"| {_fmt_fraction_ci(m['recall_at_10_after_rerank'], m.get('recall_at_10_after_rerank_ci95'))} "
            f"| {m['mrr']:.3f} "
            f"| {_fmt_percent_ci(m['answer_in_context_pct'], m.get('answer_in_context_ci95'))} "
            f"| {_fmt_num(m['avg_context_tokens_answerable'])} / "
            f"{_fmt_num(m['avg_context_tokens_out_of_corpus'])} / "
            f"{_fmt_num(m['avg_context_tokens_all'])} "
            f"| {_fmt_num(m['latency_ms_mean'], 2)} / "
            f"{_fmt_num(m['latency_ms_p50'], 2)} / "
            f"{_fmt_num(m['latency_ms_p95'], 2)} "
            f"| {m['units_embeddable']:,} / {m['units_total']:,} "
            f"| {_fmt_num(m['truncation_rate_pct'], 2)}% "
            f"| {m['units_needing_review']:,} ({_fmt_num(m['units_needing_review_pct'])}%) "
            f"| {m['out_of_corpus_false_retrieve_top5']} "
            f"| {m['out_of_corpus_false_retrieve_top1']} |"
        )
    lines.append("")

    lines.append("## Breakdown by question tag (after rerank)")
    lines.append("")
    lines.append("| Strategy | Table n / Recall@5 / in context | Numeric n / Recall@5 / in context | Spans pages n / Recall@5 / in context | Gold units present in index |")
    lines.append("|---|---|---|---|---|")
    for sid in _strategy_order(result):
        m = result["strategies"][sid]["metrics"]
        tags = m.get("by_tag") or {}
        lines.append(
            f"| {sid} | {_tag_cell(tags, 'table')} | {_tag_cell(tags, 'numeric')} "
            f"| {_tag_cell(tags, 'spans_pages')} "
            f"| {_fmt_num(m.get('gold_match_coverage_pct', 0.0))}% |"
        )
    lines.append("")
    _render_paired_sections(lines, result)

    lines.append("## Non-evidence filter")
    lines.append("")
    lines.append("| Strategy | Policy | Units before filter | Non-evidence filtered | By type |")
    lines.append("|---|---|---|---|---|")
    for sid in _strategy_order(result):
        m = result["strategies"][sid]["metrics"]
        by_type = m.get("non_evidence_by_type") or {}
        by_type_text = ", ".join(
            f"{name}={count}" for name, count in sorted(by_type.items())
        ) or "-"
        before = m.get("units_embeddable_before_filter", m["units_embeddable"])
        lines.append(
            f"| {sid} | {m.get('non_evidence_policy', '-')} "
            f"| {_fmt_num(before, 0)} "
            f"| {_fmt_num(m.get('non_evidence_units_filtered', 0), 0)} "
            f"| {by_type_text} |"
        )
    lines.append("")

    lines.append("## Units needing review")
    lines.append("")
    lines.append("| Strategy | Embeddable units | Review units | Table | overLimit | figureAdjacent | headingFontDisagreement | gradeMissing | headingOnly | Merged units |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for sid in _strategy_order(result):
        m = result["strategies"][sid]["metrics"]
        reasons = m.get("review_by_reason") or {}
        lines.append(
            f"| {sid} | {m['units_embeddable']:,} | {m['units_needing_review']:,} "
            f"| {reasons.get('table', 0)} | {reasons.get('overLimit', 0)} "
            f"| {reasons.get('figureAdjacent', 0)} "
            f"| {reasons.get('headingFontDisagreement', 0)} "
            f"| {reasons.get('gradeMissing', 0)} "
            f"| {reasons.get('headingOnly', 0)} | {m.get('merged_units', 0)} |"
        )
    lines.append("")

    lines.append("## Parent expansion (S4)")
    lines.append("")
    lines.append("| Strategy | Enabled | Budget | Expanded | Skipped missing | Skipped budget | Skipped same text | Avg parent tokens/question | Avg when expanded | Budget skips % of parent candidates |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for sid in _strategy_order(result):
        m = result["strategies"][sid]["metrics"]
        parent = m.get("parent_expansion") or {}
        if not parent.get("enabled"):
            continue
        lines.append(
            f"| {sid} | yes | {parent.get('budget_tokens', 0)} "
            f"| {parent.get('expanded', 0)} | {parent.get('skipped_missing', 0)} "
            f"| {parent.get('skipped_budget', 0)} "
            f"| {parent.get('skipped_same_text', 0)} "
            f"| {_fmt_num(parent.get('avg_parent_tokens_per_question', 0), 2)} "
            f"| {_fmt_num(parent.get('avg_parent_tokens_when_expanded', 0), 2)} "
            f"| {_fmt_num(parent.get('skipped_budget_pct_of_parent_candidates', 0), 1)}% |"
        )
    lines.append("")

    decision = result.get("decision") or {}
    lines.append("## Decision (rule fixed in docs/chunking/DECISION.md)")
    lines.append("")
    lines.append(f"**Winner: {decision.get('winner')}** — {decision.get('rule', '')}")
    lines.append("")
    eligibility = decision.get("eligibility") or {}
    if eligibility:
        lines.append("| Strategy | Qualifies | Reasons |")
        lines.append("|---|---|---|")
        for sid in _strategy_order(result):
            item = eligibility.get(sid)
            if not item:
                continue
            reasons = "; ".join(item.get("reasons") or []) or "-"
            lines.append(
                f"| {sid} | {'yes' if item.get('qualifies') else 'no'} | {reasons} |"
            )
        lines.append("")

    compare = result.get("compare")
    if compare:
        lines.append("## Compare vs previous run")
        lines.append("")
        lines.append(
            f"Previous generated: {compare.get('previous_generated_at')}; "
            f"current: {compare.get('current_generated_at')}"
        )
        lines.append(
            f"Winner: {compare.get('previous_winner')} -> "
            f"{compare.get('current_winner')} "
            f"(changed: {'yes' if compare.get('winner_changed') else 'no'})"
        )
        lines.append("")
        lines.append("| Strategy | Recall@5 post prev -> now | Regressions vs S0 | Regressions vs previous | Status |")
        lines.append("|---|---|---|---|---|")
        for sid, row in (compare.get("strategies") or {}).items():
            recall = row.get("recall_at_5_after_rerank") or {}
            prev = recall.get("previous")
            cur = recall.get("current")
            prev_text = _fmt_fraction_pct(prev) if prev is not None else "-"
            cur_text = _fmt_fraction_pct(cur) if cur is not None else "-"
            vs_s0 = ", ".join(row.get("regressions_vs_s0") or []) or "-"
            vs_prev = ", ".join(row.get("regressions_vs_previous") or []) or "-"
            lines.append(
                f"| {sid} | {prev_text} -> {cur_text} | {vs_s0} | {vs_prev} "
                f"| {row.get('status', '')} |"
            )
        lines.append("")

    notes = result.get("notes") or []
    if notes:
        lines.append("## Notes")
        lines.append("")
        for note in notes:
            lines.append(f"- {note}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare chunking strategies (S0-S5b) on the same PDFs and gold "
            "questions; writes JSON + a markdown table and flags regressions."
        )
    )
    parser.add_argument(
        "--gold",
        default=str(REPO_ROOT / "docs" / "chunking" / "bakeoff_gold.json"),
        help="gold question JSON (default docs/chunking/bakeoff_gold.json)",
    )
    parser.add_argument("--pdf", action="append", default=[], help="PDF path (repeatable)")
    parser.add_argument("--pdf-dir", help="directory of guideline PDFs")
    parser.add_argument(
        "--strategies",
        default="",
        help="comma-separated strategy ids (default: all)",
    )
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "docs" / "chunking" / "bakeoff_results.json"),
        help="JSON output path",
    )
    parser.add_argument(
        "--md",
        default=str(REPO_ROOT / "docs" / "chunking" / "bakeoff_results.md"),
        help="markdown output path",
    )
    parser.add_argument("--compare", help="previous results JSON to compare against")
    parser.add_argument(
        "--current",
        help="existing results JSON to compare instead of running the bake-off",
    )
    parser.add_argument(
        "--backend",
        choices=["offline", "live"],
        default="offline",
        help="offline deterministic proxy (default) or live Colab embeddings/reranker",
    )
    parser.add_argument(
        "--colab-url",
        default="",
        help="Colab inference base URL for --backend live (default: COLAB_BASE_URL)",
    )
    parser.add_argument(
        "--colab-token",
        default="",
        help="Colab inference token for --backend live (default: COLAB_TOKEN)",
    )
    parser.add_argument(
        "--embedder-profile",
        default=None,
        help="Embedder profile id for --backend live (default: server baseline)",
    )
    parser.add_argument(
        "--reranker-profile",
        default=None,
        help="Reranker profile id for --backend live (default: server baseline)",
    )
    parser.add_argument(
        "--rerank-candidate-limit",
        type=int,
        default=0,
        help="cap rerank candidates to the top N RRF hits (0 = all; for slow live runs)",
    )
    parser.add_argument(
        "--chunk-cache",
        default="",
        help="JSON file to reuse/store chunk variants across runs",
    )
    parser.add_argument(
        "--live-cache",
        default="",
        help="SQLite file to cache live embeddings and rerank scores across runs",
    )
    parser.add_argument(
        "--live-retries",
        type=int,
        default=3,
        help="retries per live request on HTTP 5xx or transport errors (default: 3)",
    )
    parser.add_argument(
        "--live-retry-delay",
        type=float,
        default=5.0,
        help="initial backoff seconds for live retries, doubled each attempt (default: 5)",
    )
    parser.add_argument(
        "--split",
        choices=list(SPLIT_VALUES),
        default="dev",
        help="gold split to evaluate: dev (default), test or all (test/all require --final)",
    )
    parser.add_argument(
        "--final",
        action="store_true",
        help="milestone flag: allow reporting the test split (--split test/all)",
    )
    parser.add_argument(
        "--baseline",
        default="S0",
        help="baseline strategy id for paired comparisons (default: S0)",
    )
    parser.add_argument(
        "--non-evidence-policy",
        choices=["exclude", "index_but_filter", "include"],
        default=None,
        help=(
            "non-evidence unit policy for the retrieval index (default: from "
            "settings, NON_EVIDENCE_POLICY=exclude; pass include to compare "
            "without the filter)"
        ),
    )
    parser.add_argument(
        "--validate-gold",
        action="store_true",
        help="validate the gold schema (and unit coverage when PDFs are given)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    gold_path = Path(args.gold)
    gold = load_gold(gold_path)
    gold_validation = validate_gold(gold)
    pdf_paths = collect_pdf_paths(args.pdf, args.pdf_dir)

    if args.split in ("test", "all") and not args.final:
        print(
            "The test split is reserved for milestone runs; pass --final "
            "to report --split test/all.",
            file=sys.stderr,
        )
        return 2

    if args.validate_gold:
        report: dict[str, Any] = {"gold": gold_validation}
        eval_gold = filter_gold_by_split(gold, args.split)
        report["split"] = {
            "name": args.split,
            "final": bool(args.final),
            "counts": gold_split_counts(eval_gold),
        }
        if pdf_paths:
            from app.core.config import get_settings

            settings = get_settings()
            counter = embed_tokens.get_token_counter(settings.embedding_model)
            config = BakeoffConfig.from_settings(settings)
            import chunk_audit

            parsed = [chunk_audit.parse_pdf_pages(path) for path in pdf_paths]
            selected_ids = [
                sid.strip() for sid in args.strategies.split(",") if sid.strip()
            ] or [strategy.id for strategy in STRATEGIES]
            indices: dict[str, StrategyIndex] = {}
            for sid in selected_ids:
                strategy = STRATEGY_BY_ID[sid]
                documents = []
                for item in parsed:
                    built = chunk_audit.build_document_from_pages(
                        item,
                        settings,
                        plan=plan_for_strategy(
                            strategy, max_tokens=config.chunk_max_tokens
                        ),
                        token_counter=counter,
                    )
                    documents.append(
                        {
                            "documentId": built.document_id,
                            "title": item.title,
                            "chunks": built.chunks,
                        }
                    )
                indices[sid] = build_strategy_index(
                    documents,
                    strategy,
                    counter,
                    max_tokens=config.chunk_max_tokens,
                )
            report["coverage"] = gold_coverage_report(indices, eval_gold)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        coverage_ok = all(
            item["coverage_pct"] >= 100.0
            for item in (report.get("coverage") or {}).values()
        )
        return 0 if gold_validation["ok"] and coverage_ok else 1

    if not gold_validation["ok"]:
        print(
            "Gold set validation failed:\n- "
            + "\n- ".join(gold_validation["errors"]),
            file=sys.stderr,
        )
        return 2

    if args.current:
        result = json.loads(Path(args.current).read_text(encoding="utf-8"))
    else:
        if not pdf_paths:
            raise SystemExit("Provide --pdf or --pdf-dir (or --current for compare)")
        selected_ids = [
            sid.strip() for sid in args.strategies.split(",") if sid.strip()
        ] or None
        live_config: dict[str, Any] | None = None
        if args.backend == "live":
            from app.core.config import get_settings

            settings = get_settings()
            live_config = {
                "base_url": args.colab_url or settings.colab_base_url,
                "token": args.colab_token or settings.colab_token,
                "timeout": settings.colab_timeout_seconds,
                "max_retries": args.live_retries,
                "retry_delay": args.live_retry_delay,
                "embedder_id": args.embedder_profile,
                "reranker_id": args.reranker_profile,
            }
        result = run_bakeoff(
            pdf_paths,
            gold,
            gold_validation,
            strategies=selected_ids,
            progress=lambda message: print(f"[bakeoff] {message}", file=sys.stderr, flush=True),
            backend_kind=args.backend,
            live_config=live_config,
            rerank_candidate_limit=args.rerank_candidate_limit,
            chunk_cache_path=Path(args.chunk_cache) if args.chunk_cache else None,
            live_cache_path=args.live_cache or None,
            split=args.split,
            final=args.final,
            baseline=args.baseline,
            non_evidence_policy=args.non_evidence_policy,
        )
        result["gold"]["path"] = str(gold_path)

    if args.compare:
        previous = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        result["compare"] = compare_runs(previous, result)

    markdown = render_markdown(result)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if args.md:
        md_path = Path(args.md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(markdown, encoding="utf-8")
    sys.stdout.write(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
