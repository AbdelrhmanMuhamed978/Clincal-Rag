"""Embedder bake-off (PROMPT_A3 E2) on the S2 unit set, dev split only.

Compares embedder profiles (and structured-header variants) with and without
the current reranker using the live Colab inference server.  No database
writes, no migration, no test-split runs without ``--final``; the offline proxy
is never used here because decisions require live numbers.

Usage:
    python scripts/embedder_bakeoff.py \
        --chunk-cache <chunks.json> --pages-json <pages.json> \
        --colab-url <url> --colab-token <token> \
        --embedder-profile pubmedbert_msmarco --header-mode none \
        --live-cache <cache-dir> --out <results.json> --md <results.md>
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
API_DIR = REPO_ROOT / "services" / "api"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _path in (str(API_DIR), str(SCRIPTS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import chunk_bakeoff as bo  # noqa: E402

from app.rag import chunker, embed_tokens, evidence_eligibility, query_expansion  # noqa: E402
from app.rag import pipeline as rag_pipeline  # noqa: E402
from app.rag.embedder_profiles import (  # noqa: E402
    DEFAULT_EMBEDDER_ID,
    DEFAULT_RERANKER_ID,
    EMBEDDER_PROFILES,
    get_embedder_profile,
    get_reranker_profile,
)

DEFAULT_VARIANT_KEY = "structure_v3|target=220|header=basic|max=500"
HEADER_MODES = ("none", "structured")
DEFAULT_BASELINE_EMBEDDER = DEFAULT_EMBEDDER_ID
BOOTSTRAP_SEED = 20261221
BOOTSTRAP_RESAMPLES = 10000
CI_LOW_PERCENTILE = 2.5
CI_HIGH_PERCENTILE = 97.5

# Pre-registered decision rule budgets (written before E2 runs; see E2_PLAN.md).
VRAM_BUDGET_MB = 15360.0
LATENCY_P95_BUDGET_MS = 12000.0
DECISION_MIN_RECALL_GAIN = 0.03
DECISION_MAX_CI_HALF_WIDTH = 0.06

BOOLEAN_PAIR_METRICS = (
    "recall_at_5_before_rerank",
    "recall_at_10_before_rerank",
    "recall_at_20_before_rerank",
    "recall_at_50_before_rerank",
    "recall_at_5_after_rerank",
    "recall_at_10_after_rerank",
    "answer_in_context",
)
CONTINUOUS_PAIR_METRICS = ("mrr_before_rerank", "mrr")
BEFORE_CI_METRICS = (
    "recall_at_5_before_rerank",
    "recall_at_10_before_rerank",
    "recall_at_20_before_rerank",
    "recall_at_50_before_rerank",
    "mrr_before_rerank",
    "answer_in_context",
)
AFTER_CI_METRICS = (
    "recall_at_5_after_rerank",
    "recall_at_10_after_rerank",
    "mrr",
)


# ---------------------------------------------------------------------------
# Corpus and unit sets
# ---------------------------------------------------------------------------


def load_corpus(
    chunk_cache_path: Path | str,
    pages_json_path: Path | str,
    *,
    variant_key: str = DEFAULT_VARIANT_KEY,
) -> list[dict[str, Any]]:
    """Load cached chunks + page text and build the bake-off document list."""
    cache = json.loads(Path(chunk_cache_path).read_text(encoding="utf-8"))
    pages = json.loads(Path(pages_json_path).read_text(encoding="utf-8"))
    pages_by_id = {
        str(item.get("documentId")): item for item in (pages or [])
    }
    documents: list[dict[str, Any]] = []
    for doc_id, variants in cache.items():
        chunks = (variants or {}).get(variant_key)
        if chunks is None:
            raise SystemExit(
                f"chunk cache has no variant {variant_key!r} for {doc_id}"
            )
        page_item = pages_by_id.get(doc_id)
        if page_item is None:
            raise SystemExit(f"pages JSON has no entry for {doc_id}")
        title = ""
        for chunk in chunks:
            header = str(chunk.get("contextHeader") or "")
            if " · " in header:
                title = header.split(" · ", 1)[0].strip()
                break
        page_signals = {
            int(page.get("page") or 0): evidence_eligibility.analyze_page(
                str(page.get("text") or "")
            )
            for page in (page_item.get("pages") or [])
        }
        page_count = int(page_item.get("pageCount") or len(page_signals))
        documents.append(
            {
                "documentId": doc_id,
                "title": title or doc_id,
                "chunks": chunks,
                "pageCount": page_count,
                "page_signals": page_signals,
                "page_count": page_count,
            }
        )
    return documents


def build_base_index(
    documents: list[dict[str, Any]],
    counter: Any,
    *,
    max_tokens: int = bo.CHUNK_MAX_TOKENS_DEFAULT,
    non_evidence_policy: str = "exclude",
) -> bo.StrategyIndex:
    """Build the S2 index once; header modes reuse the same units."""
    return bo.build_strategy_index(
        documents,
        bo.STRATEGY_BY_ID["S2"],
        counter,
        max_tokens=max_tokens,
        non_evidence_policy=non_evidence_policy,
    )


def apply_header_mode(
    index: bo.StrategyIndex,
    documents: list[dict[str, Any]],
    header_mode: str,
    *,
    max_tokens: int = bo.CHUNK_MAX_TOKENS_DEFAULT,
) -> bo.StrategyIndex:
    """Return the same unit set with only ``embedding_input`` changed."""
    mode = str(header_mode or "none").strip().lower()
    if mode not in HEADER_MODES:
        raise SystemExit(f"Unknown header mode: {header_mode}")
    if mode == "none":
        return index
    docs_by_id = {str(doc["documentId"]): doc for doc in documents}
    units: list[bo.Unit] = []
    for unit in index.units:
        doc = docs_by_id[unit.document_id]
        chunk_index = int(unit.id.rsplit("#", 1)[1])
        chunk = doc["chunks"][chunk_index]
        header = chunker.context_header(
            {"title": doc.get("title") or unit.document_id},
            chunk,
            content="structured",
        )
        embedding_input = chunker.embedding_input(
            {**chunk, "contextHeader": header},
            include_header=True,
            include_semantic=False,
        )
        units.append(replace(unit, embedding_input=embedding_input))
    return bo.StrategyIndex(
        strategy=index.strategy,
        units=units,
        parents=index.parents,
        total_units=index.total_units,
        by_unit_type=index.by_unit_type,
        non_evidence_units=index.non_evidence_units,
        non_evidence_by_type=index.non_evidence_by_type,
        non_evidence_policy=index.non_evidence_policy,
    )


# ---------------------------------------------------------------------------
# Retrieval mirrors
# ---------------------------------------------------------------------------


def _context_from_ids(
    index: bo.StrategyIndex,
    unit_ids: list[str],
    counter: Any,
    config: bo.BakeoffConfig,
) -> tuple[str, int]:
    sources: dict[str, dict[str, Any]] = {}
    for position, uid in enumerate(unit_ids, 1):
        unit = index.by_id[uid]
        source_id = f"S{position}"
        parent_text = ""
        if unit.parent_id:
            parent = index.parents.get((unit.document_id, unit.parent_id))
            if parent is not None:
                parent_text = parent.text
        sources[source_id] = {
            "id": source_id,
            "label": "Guideline (FINAL)",
            "section": unit.section or "General",
            "page": str(unit.page),
            "strength": unit.grade or unit.strength or "",
            "text": unit.text.strip(),
            "parentText": parent_text,
            "_parentMissing": False,
        }
    if index.strategy.parent_expansion:
        allocated = rag_pipeline.allocate_parent_context(
            sources,
            enabled=True,
            budget_tokens=config.parent_budget_tokens,
        )
    else:
        allocated = {}
    context = rag_pipeline.context_text(sources, allocated)
    return context, int(counter.count(context))


def retrieve_no_rerank(
    index: bo.StrategyIndex,
    backend: Any,
    query: str,
    config: bo.BakeoffConfig,
    counter: Any,
) -> dict[str, Any]:
    """First stage only: BM25 + dense cosine -> RRF (k) -> top_k context."""
    import time

    started = time.perf_counter()
    units = index.units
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
    final_ids = ordered_ids[: config.top_k]
    top1_cosine = 0.0
    if ordered_ids and query_vectors:
        top1_cosine = float(
            bo.cosine(query_vectors[0], backend.embedding_by_id[ordered_ids[0]])
        )
    context, context_tokens = _context_from_ids(index, final_ids, counter, config)
    latency_ms = (time.perf_counter() - started) * 1000.0
    return {
        "before_rerank": list(ordered_ids),
        "final_ids": final_ids,
        "context": context,
        "context_tokens": context_tokens,
        "latency_ms": latency_ms,
        "top1_cosine": top1_cosine,
    }


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals and paired comparison
# ---------------------------------------------------------------------------


def _bootstrap_indices(
    n: int, resamples: int, seed: int
) -> np.ndarray | None:
    if n <= 0 or resamples <= 0:
        return None
    rng = np.random.default_rng(int(seed))
    return rng.integers(0, n, size=(int(resamples), n))


def bootstrap_ci(
    values: list[float] | np.ndarray,
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    indices: np.ndarray | None = None,
) -> dict[str, float]:
    """Percentile 95% bootstrap CI of the mean over questions."""
    vals = np.asarray(list(values), dtype=np.float64)
    n = int(vals.shape[0])
    if n == 0:
        return {
            "point": 0.0,
            "low": 0.0,
            "high": 0.0,
            "half_width": 0.0,
            "resamples": int(resamples),
        }
    point = float(vals.mean())
    if n == 1 or resamples <= 0:
        rounded = bo._round(point, 4)
        return {
            "point": rounded,
            "low": rounded,
            "high": rounded,
            "half_width": 0.0,
            "resamples": int(resamples),
        }
    idx = indices if indices is not None else _bootstrap_indices(n, resamples, seed)
    assert idx is not None
    means = vals[idx].mean(axis=1)
    low, high = np.percentile(means, [CI_LOW_PERCENTILE, CI_HIGH_PERCENTILE])
    low_f = float(low)
    high_f = float(high)
    return {
        "point": bo._round(point, 4),
        "low": bo._round(low_f, 4),
        "high": bo._round(high_f, 4),
        "half_width": bo._round((high_f - low_f) / 2.0, 4),
        "resamples": int(resamples),
    }


def _answerable_by_id(metrics: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(row.get("id")): row
        for row in (metrics.get("questions") or [])
        if row.get("answerable")
    }


def _metric_value(row: dict[str, Any], metric: str, *, boolean: bool) -> float:
    value = row.get(metric)
    if boolean:
        return 1.0 if value else 0.0
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def paired_vs_baseline(
    current: dict[str, Any],
    baseline: dict[str, Any],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Per-question paired comparison of a config against the baseline config."""
    cur = _answerable_by_id(current)
    base = _answerable_by_id(baseline)
    ids = sorted(set(cur) & set(base))
    out: dict[str, Any] = {"n": len(ids), "metrics": {}}
    if not ids:
        return out
    idx = _bootstrap_indices(len(ids), resamples, seed)
    for metric in (*BOOLEAN_PAIR_METRICS, *CONTINUOUS_PAIR_METRICS):
        if not any(
            metric in cur[qid] or metric in base[qid] for qid in ids
        ):
            continue
        boolean = metric in BOOLEAN_PAIR_METRICS
        cur_vals = np.asarray(
            [_metric_value(cur[qid], metric, boolean=boolean) for qid in ids],
            dtype=np.float64,
        )
        base_vals = np.asarray(
            [_metric_value(base[qid], metric, boolean=boolean) for qid in ids],
            dtype=np.float64,
        )
        diff = cur_vals - base_vals
        diff_ci = bootstrap_ci(
            diff, resamples=resamples, seed=seed, indices=idx
        )
        entry: dict[str, Any] = {
            "n": len(ids),
            "baseline_mean": bo._round(float(base_vals.mean()), 4),
            "current_mean": bo._round(float(cur_vals.mean()), 4),
            "diff": bo._round(float(diff.mean()), 4),
            "diff_ci95": diff_ci,
        }
        if boolean:
            gained = [
                qid
                for qid, b, c in zip(ids, base_vals, cur_vals, strict=True)
                if c and not b
            ]
            lost = [
                qid
                for qid, b, c in zip(ids, base_vals, cur_vals, strict=True)
                if b and not c
            ]
            p_value = bo.mcnemar_exact_p(len(lost), len(gained))
            entry.update(
                {
                    "baseline_hits": int(base_vals.sum()),
                    "current_hits": int(cur_vals.sum()),
                    "gained": len(gained),
                    "lost": len(lost),
                    "net": len(gained) - len(lost),
                    "gained_ids": gained,
                    "lost_ids": lost,
                    "mcnemar_p": bo._round(p_value, 4),
                    "distinguishable": p_value < 0.05,
                }
            )
        out["metrics"][metric] = entry
    return out


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def _rate(rows: list[dict[str, Any]], key: str) -> float:
    if not rows:
        return 0.0
    return bo._round(
        sum(1.0 for row in rows if row.get(key)) / len(rows), 4
    )


def _rate_pct(rows: list[dict[str, Any]], key: str) -> float:
    if not rows:
        return 0.0
    return bo._pct(sum(1 for row in rows if row.get(key)), len(rows))


def _metric_values(
    rows: list[dict[str, Any]], key: str, *, boolean: bool
) -> list[float]:
    return [_metric_value(row, key, boolean=boolean) for row in rows]


def evaluate_config(
    index: bo.StrategyIndex,
    gold: dict[str, Any],
    backend: Any,
    config: bo.BakeoffConfig,
    counter: Any,
    *,
    use_reranker: bool,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Run every gold question through the retrieval mirror and aggregate."""
    questions = list(gold.get("questions") or [])
    matches = bo.match_expected_units(index, questions)
    answerable_rows: list[dict[str, Any]] = []
    ooc_rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    ctx_all: list[float] = []
    gold_in_index_count = 0

    for question in questions:
        qid = str(question.get("id") or "")
        query = str(question.get("question") or "")
        if use_reranker:
            result = bo.retrieve_query(index, backend, query, config, counter)
            before = result["before_rerank"]
            after_ids = [item["id"] for item in result["after_rerank"]]
            after_scores = [float(item["score"]) for item in result["after_rerank"]]
            final_ids = result["final_ids"]
            context = result["context"]
            top1_cosine = 0.0
        else:
            result = retrieve_no_rerank(index, backend, query, config, counter)
            before = result["before_rerank"]
            after_ids = []
            after_scores = []
            final_ids = result["final_ids"]
            context = result["context"]
            top1_cosine = float(result["top1_cosine"])
        latency = float(result["latency_ms"])
        latencies.append(latency)
        ctx_tokens = int(result["context_tokens"])
        ctx_all.append(float(ctx_tokens))
        tags = bo._question_tags(question)
        row: dict[str, Any] = {
            "id": qid,
            "topic": str(question.get("topic") or ""),
            "answerable": bool(question.get("answerable")),
            "tags": tags,
            "context_tokens": ctx_tokens,
            "latency_ms": bo._round(latency, 3),
            "final_unit_ids": final_ids,
        }
        if question.get("answerable"):
            per_expected = matches.get(qid) or []
            hit_ids = {uid for hits in per_expected for uid in hits}
            gold_in_index = any(bool(hits) for hits in per_expected)
            if gold_in_index:
                gold_in_index_count += 1
            first_rank_before = next(
                (
                    position
                    for position, uid in enumerate(before, 1)
                    if uid in hit_ids
                ),
                None,
            )
            context_norm = chunker.normalize(context)
            snippets = [
                chunker.normalize(str(expected.get("text") or ""))
                for expected in (question.get("expected") or [])
                if str(expected.get("text") or "").strip()
            ]
            answer_in_context = any(
                snippet and snippet in context_norm for snippet in snippets
            )
            row.update(
                {
                    "gold_in_index": gold_in_index,
                    "recall_at_5_before_rerank": bo._hit_at(before, 5, hit_ids),
                    "recall_at_10_before_rerank": bo._hit_at(before, 10, hit_ids),
                    "recall_at_20_before_rerank": bo._hit_at(before, 20, hit_ids),
                    "recall_at_50_before_rerank": bo._hit_at(before, 50, hit_ids),
                    "first_hit_rank_before_rerank": first_rank_before,
                    "mrr_before_rerank": bo._round(
                        1.0 / first_rank_before, 4
                    )
                    if first_rank_before
                    else 0.0,
                    "answer_in_context": answer_in_context,
                }
            )
            if use_reranker:
                first_rank = next(
                    (
                        position
                        for position, uid in enumerate(after_ids, 1)
                        if uid in hit_ids
                    ),
                    None,
                )
                row.update(
                    {
                        "recall_at_5_after_rerank": bo._hit_at(
                            after_ids, 5, hit_ids
                        ),
                        "recall_at_10_after_rerank": bo._hit_at(
                            after_ids, 10, hit_ids
                        ),
                        "first_hit_rank": first_rank,
                        "mrr": bo._round(1.0 / first_rank, 4)
                        if first_rank
                        else 0.0,
                    }
                )
            answerable_rows.append(row)
        else:
            row["top1_cosine"] = bo._round(top1_cosine, 4)
            if use_reranker:
                top5 = after_scores[:5]
                row.update(
                    {
                        "false_retrieve_top5": any(
                            score >= config.min_rerank for score in top5
                        ),
                        "false_retrieve_top1": bool(
                            after_scores
                            and after_scores[0] >= config.min_rerank
                        ),
                        "top1_score": bo._round(after_scores[0], 4)
                        if after_scores
                        else 0.0,
                    }
                )
            else:
                row.update(
                    {
                        "false_retrieve_top5": len(final_ids) >= 5,
                        "false_retrieve_top1": bool(final_ids),
                        "top1_score": bo._round(top1_cosine, 4),
                    }
                )
            ooc_rows.append(row)

    n_answerable = len(answerable_rows)
    n_ooc = len(ooc_rows)
    idx = _bootstrap_indices(n_answerable, resamples, seed)
    ci_keys = list(BEFORE_CI_METRICS) + (
        list(AFTER_CI_METRICS) if use_reranker else []
    )
    metrics: dict[str, Any] = {
        "questions_total": len(questions),
        "questions_answerable": n_answerable,
        "questions_out_of_corpus": n_ooc,
        "reranked": bool(use_reranker),
        "min_rerank": float(config.min_rerank) if use_reranker else None,
        "recall_at_5_before_rerank": _rate(
            answerable_rows, "recall_at_5_before_rerank"
        ),
        "recall_at_10_before_rerank": _rate(
            answerable_rows, "recall_at_10_before_rerank"
        ),
        "recall_at_20_before_rerank": _rate(
            answerable_rows, "recall_at_20_before_rerank"
        ),
        "recall_at_50_before_rerank": _rate(
            answerable_rows, "recall_at_50_before_rerank"
        ),
        "mrr_before_rerank": bo._round(
            bo._mean(
                [
                    float(row["mrr_before_rerank"])
                    for row in answerable_rows
                ]
            ),
            4,
        ),
        "answer_in_context_pct": _rate_pct(
            answerable_rows, "answer_in_context"
        ),
        "avg_context_tokens_answerable": bo._round(bo._mean(ctx_all), 1),
        "latency_ms_mean": bo._round(bo._mean(latencies), 3),
        "latency_ms_p50": bo._round(bo._percentile(latencies, 0.50), 3),
        "latency_ms_p95": bo._round(bo._percentile(latencies, 0.95), 3),
        "gold_match_coverage_pct": bo._pct(
            gold_in_index_count, n_answerable
        ),
        "out_of_corpus_false_retrieve_top5": sum(
            1 for row in ooc_rows if row.get("false_retrieve_top5")
        ),
        "out_of_corpus_false_retrieve_top5_pct": _rate_pct(
            ooc_rows, "false_retrieve_top5"
        ),
        "out_of_corpus_false_retrieve_top1": sum(
            1 for row in ooc_rows if row.get("false_retrieve_top1")
        ),
        "out_of_corpus_false_retrieve_top1_pct": _rate_pct(
            ooc_rows, "false_retrieve_top1"
        ),
        "out_of_corpus_top1_cosine_mean": bo._round(
            bo._mean([float(row.get("top1_cosine") or 0.0) for row in ooc_rows]),
            4,
        ),
        "ooc_exposure_by_construction": not use_reranker,
        "bootstrap": {
            "resamples": int(resamples),
            "seed": int(seed),
            "level": 0.95,
        },
    }
    if use_reranker:
        metrics.update(
            {
                "recall_at_5_after_rerank": _rate(
                    answerable_rows, "recall_at_5_after_rerank"
                ),
                "recall_at_10_after_rerank": _rate(
                    answerable_rows, "recall_at_10_after_rerank"
                ),
                "mrr": bo._round(
                    bo._mean(
                        [float(row.get("mrr") or 0.0) for row in answerable_rows]
                    ),
                    4,
                ),
            }
        )
    for key in ci_keys:
        boolean = key not in ("mrr", "mrr_before_rerank")
        values = _metric_values(answerable_rows, key, boolean=boolean)
        metrics[f"{key}_ci95"] = bootstrap_ci(
            values, resamples=resamples, seed=seed, indices=idx
        )

    tag_breakdown: dict[str, dict[str, Any]] = {}
    for tag in ("table", "numeric", "spans_pages"):
        rows = [row for row in answerable_rows if tag in row["tags"]]
        tag_entry: dict[str, Any] = {
            "n": len(rows),
            "recall_at_5_before_rerank": _rate(
                rows, "recall_at_5_before_rerank"
            ),
            "recall_at_10_before_rerank": _rate(
                rows, "recall_at_10_before_rerank"
            ),
            "answer_in_context_pct": _rate_pct(rows, "answer_in_context"),
        }
        tag_idx = _bootstrap_indices(len(rows), resamples, seed)
        tag_entry["recall_at_10_before_rerank_ci95"] = bootstrap_ci(
            _metric_values(rows, "recall_at_10_before_rerank", boolean=True),
            resamples=resamples,
            seed=seed,
            indices=tag_idx,
        )
        if use_reranker:
            tag_entry.update(
                {
                    "recall_at_5_after_rerank": _rate(
                        rows, "recall_at_5_after_rerank"
                    ),
                    "recall_at_10_after_rerank": _rate(
                        rows, "recall_at_10_after_rerank"
                    ),
                }
            )
            tag_entry["recall_at_10_after_rerank_ci95"] = bootstrap_ci(
                _metric_values(rows, "recall_at_10_after_rerank", boolean=True),
                resamples=resamples,
                seed=seed,
                indices=tag_idx,
            )
        tag_breakdown[tag] = tag_entry
    metrics["by_tag"] = tag_breakdown
    metrics["questions"] = answerable_rows + ooc_rows
    return metrics


def rank_and_shortlist(
    results: dict[str, dict[str, Any]],
    baseline_embedder: str = DEFAULT_BASELINE_EMBEDDER,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Rank configs and shortlist baseline + two best candidate embedders."""
    ranking = sorted(
        results.values(),
        key=lambda item: (
            -float(item["metrics"].get("recall_at_10_before_rerank", 0.0)),
            -float(item["metrics"].get("recall_at_10_after_rerank", 0.0)),
            -float(item["metrics"].get("mrr", 0.0)),
            float(item["metrics"].get("latency_ms_p95", 0.0)),
        ),
    )
    shortlist: list[dict[str, Any]] = []
    best_by_embedder: dict[str, dict[str, Any]] = {}
    for entry in ranking:
        best_by_embedder.setdefault(entry["embedder_id"], entry)
    baseline_best = best_by_embedder.get(baseline_embedder)
    if baseline_best is not None:
        shortlist.append(
            {
                "embedder_id": baseline_embedder,
                "config_id": baseline_best["id"],
                "is_baseline": True,
                "recall_at_10_before_rerank": baseline_best["metrics"].get(
                    "recall_at_10_before_rerank"
                ),
                "recall_at_10_after_rerank": baseline_best["metrics"].get(
                    "recall_at_10_after_rerank"
                ),
                "mrr": baseline_best["metrics"].get("mrr"),
            }
        )
    others = [
        entry
        for entry in ranking
        if entry["embedder_id"] != baseline_embedder
        and best_by_embedder.get(entry["embedder_id"]) is entry
    ]
    for entry in others[:2]:
        shortlist.append(
            {
                "embedder_id": entry["embedder_id"],
                "config_id": entry["id"],
                "is_baseline": False,
                "recall_at_10_before_rerank": entry["metrics"].get(
                    "recall_at_10_before_rerank"
                ),
                "recall_at_10_after_rerank": entry["metrics"].get(
                    "recall_at_10_after_rerank"
                ),
                "mrr": entry["metrics"].get("mrr"),
            }
        )
    return [entry["id"] for entry in ranking], shortlist


def evaluate_decision(
    entry: dict[str, Any],
    baseline_entry: dict[str, Any],
    *,
    vram_budget_mb: float = VRAM_BUDGET_MB,
    latency_p95_budget_ms: float = LATENCY_P95_BUDGET_MS,
) -> dict[str, Any]:
    """Apply the pre-registered embedder decision rule to one config."""
    metrics = entry["metrics"]
    base = baseline_entry["metrics"]
    paired = entry.get("paired_vs_baseline") or {}
    r10 = (paired.get("metrics") or {}).get("recall_at_10_before_rerank") or {}
    diff_ci = r10.get("diff_ci95") or {}
    gain = float(metrics["recall_at_10_before_rerank"]) - float(
        base["recall_at_10_before_rerank"]
    )
    checks: dict[str, bool | None] = {
        "recall_gain_at_least_3pp": gain >= DECISION_MIN_RECALL_GAIN - 1e-9,
        "paired_ci_positive": bool(diff_ci)
        and float(diff_ci.get("low", 0.0)) > 0.0,
    }
    base_table = (base.get("by_tag") or {}).get("table", {})
    cur_table = (metrics.get("by_tag") or {}).get("table", {})
    table_before_ok = float(
        cur_table.get("recall_at_10_before_rerank", 0.0)
    ) >= float(base_table.get("recall_at_10_before_rerank", 0.0)) - 1e-9
    if metrics.get("reranked") and base.get("reranked"):
        table_after_ok = float(
            cur_table.get("recall_at_10_after_rerank", 0.0)
        ) >= float(base_table.get("recall_at_10_after_rerank", 0.0)) - 1e-9
    else:
        table_after_ok = True
    checks["no_table_tag_loss"] = table_before_ok and table_after_ok
    if metrics.get("reranked"):
        checks["ooc_false_top5_zero"] = (
            int(metrics.get("out_of_corpus_false_retrieve_top5", 0)) == 0
        )
    else:
        checks["ooc_false_top5_zero"] = None
    peak = float((entry.get("embedding") or {}).get("peak_vram_mb", 0.0))
    p95 = float(metrics.get("latency_ms_p95", 0.0))
    checks["within_vram_budget"] = peak <= float(vram_budget_mb)
    checks["within_latency_budget"] = p95 <= float(latency_p95_budget_ms)
    half = float(diff_ci.get("half_width", 0.0)) if diff_ci else 0.0
    needs_e5 = half > DECISION_MAX_CI_HALF_WIDTH + 1e-9
    reasons: list[str] = []
    for name, ok in checks.items():
        if ok is False:
            reasons.append(f"failed: {name}")
    if checks["ooc_false_top5_zero"] is None:
        reasons.append("ooc_false_top5_zero not applicable without reranker threshold")
    if needs_e5:
        reasons.append("ci_half_width_above_6pp: run E5 synthetic screening")
    eligible = (
        all(value is not False for value in checks.values())
        and checks["ooc_false_top5_zero"] is True
    )
    return {
        "eligible": bool(eligible),
        "checks": checks,
        "recall_at_10_gain_pp": bo._round(gain * 100.0, 2),
        "diff_ci95": diff_ci,
        "ci_half_width_pp": bo._round(half * 100.0, 2),
        "needs_e5_screening": bool(needs_e5),
        "reasons": reasons,
        "vram_budget_mb": float(vram_budget_mb),
        "latency_p95_budget_ms": float(latency_p95_budget_ms),
    }


# ---------------------------------------------------------------------------
# Live HTTP helpers (unload / warmup / health)
# ---------------------------------------------------------------------------


def _http_json(
    method: str,
    base_url: str,
    token: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    with httpx.Client(timeout=float(timeout), verify=False) as client:
        response = client.request(
            method,
            f"{base_url.rstrip('/')}{path}",
            headers={
                "X-Inference-Token": token,
                "Content-Type": "application/json",
            },
            json=payload,
        )
        if response.status_code >= 400:
            raise RuntimeError(
                f"inference {path} returned HTTP {response.status_code}: "
                f"{response.text[:300]}"
            )
        return response.json()


def post_unload(
    base_url: str,
    token: str,
    *,
    kind: str = "embedder",
    profile_id: str | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"kind": kind}
    if profile_id:
        payload["id"] = profile_id
    return _http_json("POST", base_url, token, "/unload", payload, timeout)


def warmup_embedder(
    base_url: str,
    token: str,
    embedder_id: str,
    *,
    timeout: float = 600.0,
) -> dict[str, Any]:
    """Load the embedder weights before timing unit embeddings."""
    return _http_json(
        "POST",
        base_url,
        token,
        "/embed",
        {"texts": ["warmup"], "mode": "document", "embedder_id": embedder_id},
        timeout,
    )


def _config_key(
    embedder_id: str, header_mode: str, reranker_id: str | None
) -> str:
    return (
        f"{embedder_id}|header={header_mode}|rerank="
        f"{reranker_id or 'none'}"
    )


def _parse_profile_ids(values: list[str] | None) -> list[str]:
    if not values:
        return list(EMBEDDER_PROFILES)
    parsed: list[str] = []
    for value in values:
        for part in str(value).split(","):
            name = part.strip()
            if name and name not in parsed:
                parsed.append(name)
    return parsed or list(EMBEDDER_PROFILES)


def header_modes_for(header_mode: str) -> list[str]:
    mode = str(header_mode or "both").strip().lower()
    if mode == "both":
        return ["structured", "none"]
    if mode not in HEADER_MODES:
        raise SystemExit(f"Unknown header mode: {header_mode}")
    return [mode]


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_embedder_bakeoff(
    documents: list[dict[str, Any]],
    gold: dict[str, Any],
    *,
    embedder_ids: list[str] | None = None,
    header_modes: list[str] | None = None,
    reranker_id: str | None = DEFAULT_RERANKER_ID,
    include_no_rerank: bool = True,
    settings: Any | None = None,
    counter: Any | None = None,
    config: bo.BakeoffConfig | None = None,
    live_config: dict[str, Any] | None = None,
    disk_cache_dir: Path | str | None = None,
    progress: Any | None = None,
    split: str = "dev",
    final: bool = False,
    baseline_embedder: str = DEFAULT_BASELINE_EMBEDDER,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    unload_between: bool = True,
    warmup: bool = True,
    variant_key: str = DEFAULT_VARIANT_KEY,
) -> dict[str, Any]:
    if split not in bo.SPLIT_VALUES:
        raise SystemExit(f"Unknown split: {split}")
    if split in ("test", "all") and not final:
        raise SystemExit(
            "The test split is reserved for milestone runs; pass --final "
            "to report --split test/all."
        )
    eval_gold = bo.filter_gold_by_split(gold, split)
    if not eval_gold.get("questions"):
        raise SystemExit(f"No gold questions in split {split!r}")
    live_options = dict(live_config or {})
    base_url = str(live_options.get("base_url") or "")
    token = str(live_options.get("token") or "")
    if not base_url or not token:
        raise SystemExit(
            "Live backend requires a Colab base URL and token "
            "(--colab-url/--colab-token or COLAB_BASE_URL/COLAB_TOKEN)."
        )
    if settings is None:
        from app.core.config import get_settings

        settings = get_settings()
    if counter is None:
        counter = embed_tokens.get_token_counter(settings.embedding_model)
    if config is None:
        config = bo.BakeoffConfig.from_settings(settings)
    timeout = float(live_options.get("timeout", 600.0))
    max_retries = int(live_options.get("max_retries", 3))
    retry_delay = float(live_options.get("retry_delay", 5.0))

    selected_embedders = _parse_profile_ids(embedder_ids)
    for embedder_id in selected_embedders:
        try:
            get_embedder_profile(embedder_id)
        except KeyError as exc:
            raise SystemExit(f"Unknown embedder profile: {embedder_id}") from exc
    modes = list(header_modes) if header_modes else ["none"]
    for mode in modes:
        if mode not in HEADER_MODES:
            raise SystemExit(f"Unknown header mode: {mode}")
    reranker_profile = None
    rerank_min_score: float | None = None
    if reranker_id:
        try:
            reranker_profile = get_reranker_profile(reranker_id)
        except KeyError as exc:
            raise SystemExit(f"Unknown reranker profile: {reranker_id}") from exc
        rerank_min_score = reranker_profile.calibrated_min_score
        if not include_no_rerank and rerank_min_score is None:
            raise SystemExit(
                f"Reranker profile {reranker_id} has no calibrated_min_score; "
                "calibrate it in E3 before using it (never reuse 0.30)."
            )
    settings_list: list[str | None] = []
    if include_no_rerank:
        settings_list.append(None)
    if reranker_id:
        if rerank_min_score is None:
            raise SystemExit(
                f"Reranker profile {reranker_id} has no calibrated_min_score; "
                "calibrate it in E3 before using it (never reuse 0.30)."
            )
        settings_list.append(reranker_id)
    if not settings_list:
        raise SystemExit("Nothing to run: enable reranker or --no-rerank")

    started = datetime.now(UTC)
    if progress:
        progress("build S2 unit index")
    base_index = build_base_index(
        documents,
        counter,
        max_tokens=config.chunk_max_tokens,
        non_evidence_policy=config.non_evidence_policy,
    )
    indexes: dict[str, bo.StrategyIndex] = {}
    for mode in modes:
        indexes[mode] = apply_header_mode(
            base_index,
            documents,
            mode,
            max_tokens=config.chunk_max_tokens,
        )
    cache_root = Path(disk_cache_dir) if disk_cache_dir else None
    if cache_root is not None:
        cache_root.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, Any]] = {}
    ordered_keys: list[str] = []
    embed_timing: dict[tuple[str, str], dict[str, Any]] = {}

    for embedder_id in selected_embedders:
        if progress:
            progress(f"embedder {embedder_id}")
        if warmup:
            if progress:
                progress(f"warmup {embedder_id}")
            warmup_embedder(base_url, token, embedder_id, timeout=timeout)
        for header_mode in modes:
            index = indexes[header_mode]
            for selected_reranker in settings_list:
                use_reranker = selected_reranker is not None
                key = _config_key(embedder_id, header_mode, selected_reranker)
                if progress:
                    progress(f"config {key}")
                run_config = replace(config)
                run_config.min_rerank = (
                    float(rerank_min_score or 0.0)
                    if use_reranker
                    else 0.0
                )
                disk_cache = None
                if cache_root is not None:
                    # Settings (a) and (b) share one file per (embedder,
                    # header): unit embeddings are identical, so setting (b)
                    # reuses them, while setting (a) never writes rerank scores
                    # so rerank stays cold for setting (b). Header modes use
                    # separate files because their embedding inputs differ.
                    cache_path = cache_root / f"{embedder_id}__{header_mode}.sqlite"
                    disk_cache = bo.LiveDiskCache(cache_path)
                backend = bo.LiveBackend(
                    index.units,
                    base_url=base_url,
                    token=token,
                    timeout=timeout,
                    batch_size=int(live_options.get("batch_size", 64)),
                    rerank_max_chars=run_config.rerank_max_chars,
                    disk_cache=disk_cache,
                    progress=(
                        (lambda message, _key=key: progress(f"{_key}: {message}"))
                        if progress
                        else None
                    ),
                    max_retries=max_retries,
                    retry_delay=retry_delay,
                    embedder_id=embedder_id,
                    reranker_id=selected_reranker,
                )
                health_peak_before = float(
                    backend.health.get("peak_vram_mb") or 0.0
                )
                unit_embed_stats = dict(backend.embed_stats)
                embed_peak = float(backend.peak_vram_mb)
                try:
                    metrics = evaluate_config(
                        index,
                        eval_gold,
                        backend,
                        run_config,
                        counter,
                        use_reranker=use_reranker,
                        resamples=resamples,
                        seed=seed,
                    )
                    rerank_stats = dict(backend.rerank_stats)
                    response_peak = float(backend.peak_vram_mb)
                    health_after = _http_json(
                        "GET", base_url, token, "/health", None, 60.0
                    )
                    health_peak_after = float(
                        health_after.get("peak_vram_mb") or 0.0
                    )
                    peak_vram_mb = max(
                        response_peak,
                        health_peak_after
                        if health_peak_after > health_peak_before
                        else 0.0,
                        embed_peak,
                    )
                finally:
                    backend.close()
                    if disk_cache is not None:
                        disk_cache.close()
                embed_texts = int(unit_embed_stats.get("texts", 0))
                embed_wall = float(unit_embed_stats.get("wall_ms", 0.0))
                scope = (embedder_id, header_mode)
                embed_timing_fields: dict[str, Any] = {
                    "embed_requests": int(unit_embed_stats.get("requests", 0)),
                    "embed_texts": embed_texts,
                    "embed_wall_ms": bo._round(embed_wall, 2),
                    "embed_ms_per_1000_units": bo._round(
                        embed_wall / embed_texts * 1000.0, 2
                    )
                    if embed_texts
                    else None,
                    "embed_peak_vram_mb": bo._round(embed_peak, 2),
                }
                if embed_texts > 0:
                    embed_timing[scope] = {
                        **embed_timing_fields,
                        "source_config": key,
                    }
                elif scope in embed_timing:
                    carried = embed_timing[scope]
                    embed_timing_fields = {
                        "embed_requests": carried["embed_requests"],
                        "embed_texts": carried["embed_texts"],
                        "embed_wall_ms": carried["embed_wall_ms"],
                        "embed_ms_per_1000_units": carried[
                            "embed_ms_per_1000_units"
                        ],
                        "embed_peak_vram_mb": carried["embed_peak_vram_mb"],
                        "embed_timing_carried_from": carried["source_config"],
                    }
                rerank_pairs = int(rerank_stats.get("pairs", 0))
                rerank_wall = float(rerank_stats.get("wall_ms", 0.0))
                entry: dict[str, Any] = {
                    "id": key,
                    "embedder_id": embedder_id,
                    "header_mode": header_mode,
                    "reranker_id": selected_reranker,
                    "is_baseline": embedder_id == baseline_embedder,
                    "profile": get_embedder_profile(embedder_id).info(),
                    "reranker_profile": reranker_profile.info()
                    if reranker_profile is not None and use_reranker
                    else None,
                    "embedding": {
                        "embedder_id": embedder_id,
                        "document_model": backend.embedder_profile.document_model,
                        "query_model": backend.embedder_profile.query_model,
                        "document_revision": backend.embedder_profile.document_revision,
                        "query_revision": backend.embedder_profile.query_revision,
                        "dim": int(backend.dim),
                        "vector_bytes_f32": int(backend.dim) * 4,
                        "units": len(index.units),
                        **embed_timing_fields,
                        "peak_vram_mb": bo._round(peak_vram_mb, 2),
                        "health_peak_vram_mb": bo._round(
                            health_peak_after, 2
                        ),
                        "rerank_requests": int(rerank_stats.get("requests", 0)),
                        "rerank_pairs": rerank_pairs,
                        "rerank_wall_ms": bo._round(rerank_wall, 2),
                        "rerank_ms_per_100_pairs": bo._round(
                            rerank_wall / rerank_pairs * 100.0, 2
                        )
                        if rerank_pairs
                        else None,
                    },
                    "metrics": metrics,
                    "paired_vs_baseline": None,
                    "decision": None,
                }
                results[key] = entry
                ordered_keys.append(key)
                if progress:
                    progress(
                        f"{key} done: R@10 pre="
                        f"{metrics['recall_at_10_before_rerank']:.4f} "
                        f"R@10 post="
                        f"{metrics.get('recall_at_10_after_rerank', 0.0):.4f} "
                        f"MRR pre={metrics['mrr_before_rerank']:.4f}"
                    )
        if unload_between:
            post_unload(
                base_url,
                token,
                kind="embedder",
                profile_id=embedder_id,
                timeout=timeout,
            )

    for key in ordered_keys:
        entry = results[key]
        if entry["is_baseline"]:
            continue
        baseline_key = _config_key(
            baseline_embedder, entry["header_mode"], entry["reranker_id"]
        )
        baseline_entry = results.get(baseline_key)
        if baseline_entry is None:
            continue
        entry["paired_vs_baseline"] = paired_vs_baseline(
            entry["metrics"],
            baseline_entry["metrics"],
            resamples=resamples,
            seed=seed,
        )
        entry["decision"] = evaluate_decision(entry, baseline_entry)

    ranking, shortlist = rank_and_shortlist(results, baseline_embedder)

    split_counts = bo.gold_split_counts(eval_gold)
    return {
        "generated_at": started.isoformat(),
        "phase": "E2",
        "backend": {
            "kind": "live",
            "name": "colab-live",
            "base_url": base_url,
        },
        "split": {
            "name": split,
            "final": bool(final),
            "baseline_embedder": baseline_embedder,
            "counts": split_counts,
        },
        "gold": {"counts": split_counts},
        "corpus": {
            "variant_key": variant_key,
            "documents": [
                {
                    "documentId": doc["documentId"],
                    "title": doc.get("title"),
                    "chunks": len(doc.get("chunks") or []),
                }
                for doc in documents
            ],
            "units": len(base_index.units),
            "units_total": base_index.total_units,
            "non_evidence_units_filtered": base_index.non_evidence_units,
            "non_evidence_policy": base_index.non_evidence_policy,
        },
        "config": asdict(config),
        "bootstrap": {
            "resamples": int(resamples),
            "seed": int(seed),
            "level": 0.95,
        },
        "reranker": {
            "id": reranker_id,
            "profile": reranker_profile.info() if reranker_profile else None,
            "min_rerank": rerank_min_score,
        },
        "results": results,
        "ranking": ranking,
        "shortlist": shortlist,
        "notes": [
            "Dev split only; no test-split questions were scored.",
            "Live Colab embeddings and reranker were used; the offline proxy "
            "was not used (proxy, not for decisions).",
            "No database writes and no migration were performed.",
            "Header modes share the same unit set; only the vector embedding "
            "input changes (structured header vs plain text).",
            "Setting (a) has no reranker threshold, so OOC top-5 exposure is "
            "by construction and reported as a diagnostic only.",
        ],
    }


# ---------------------------------------------------------------------------
# Merge separate per-embedder runs (used when a tunnel drops mid-E2)
# ---------------------------------------------------------------------------


def merge_result_files(
    paths: list[Path | str],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Combine per-embedder E2 result JSONs and recompute all paired stats."""
    if not paths:
        raise SystemExit("merge needs at least one result JSON")
    runs: list[dict[str, Any]] = []
    for path in paths:
        runs.append(json.loads(Path(path).read_text(encoding="utf-8")))
    first = runs[0]
    if first.get("phase") != "E2":
        raise SystemExit("merge inputs must be E2 result JSON files")
    if any(run.get("split", {}).get("final") for run in runs):
        raise SystemExit("refusing to merge a --final test-split run")
    baseline_embedder = str(
        first.get("split", {}).get("baseline_embedder")
        or DEFAULT_BASELINE_EMBEDDER
    )
    results: dict[str, dict[str, Any]] = {}
    source_runs: list[dict[str, Any]] = []
    for run in runs:
        source_runs.append(
            {
                "generated_at": run.get("generated_at"),
                "colab_url": (run.get("backend") or {}).get("base_url"),
                "split": (run.get("split") or {}).get("name"),
                "final": bool((run.get("split") or {}).get("final")),
            }
        )
        generated = str(run.get("generated_at") or "")
        for key, entry in (run.get("results") or {}).items():
            previous = results.get(key)
            if previous is None or generated >= str(
                previous.get("_generated_at") or ""
            ):
                results[key] = {**entry, "_generated_at": generated}
    for entry in results.values():
        entry.pop("_generated_at", None)
        entry["paired_vs_baseline"] = None
        entry["decision"] = None

    # Warm-cache resume runs have embed_texts=0 (no cold embedding performed).
    # Carry the cold embedding timing from the sibling setting for the same
    # (embedder, header) so reported throughput is comparable across configs.
    timing_fields = (
        "embed_requests",
        "embed_texts",
        "embed_wall_ms",
        "embed_ms_per_1000_units",
        "embed_peak_vram_mb",
        "embed_timing_carried_from",
    )
    scopes: dict[tuple[str, str], dict[str, Any]] = {}
    for entry in results.values():
        emb = entry.get("embedding") or {}
        if (emb.get("embed_texts") or 0) > 0:
            scope = (entry["embedder_id"], entry["header_mode"])
            prev = scopes.get(scope)
            if prev is None or (emb.get("embed_texts") or 0) > (
                prev.get("embed_texts") or 0
            ):
                scopes[scope] = {**emb, "source_config": entry["id"]}
    for entry in results.values():
        emb = entry.get("embedding") or {}
        if (emb.get("embed_texts") or 0) == 0:
            source = scopes.get((entry["embedder_id"], entry["header_mode"]))
            if source is not None:
                for field in timing_fields:
                    emb.pop(field, None)
                for field in timing_fields[:-1]:
                    if field in source:
                        emb[field] = source[field]
                emb["embed_timing_carried_from"] = source["source_config"]
        if not (emb.get("peak_vram_mb") or 0):
            # A fully cache-served config recorded no VRAM sample; carry the
            # sibling setting's peak and label it so it is not mistaken for a
            # fresh measurement.
            for sibling in results.values():
                if (
                    sibling["embedder_id"] == entry["embedder_id"]
                    and sibling["header_mode"] == entry["header_mode"]
                    and (sibling.get("embedding", {}).get("peak_vram_mb") or 0)
                ):
                    emb["peak_vram_mb"] = sibling["embedding"]["peak_vram_mb"]
                    emb["peak_vram_mb_carried_from"] = sibling["id"]
                    break

    for entry in results.values():
        if entry.get("is_baseline"):
            continue
        baseline_key = _config_key(
            baseline_embedder,
            entry["header_mode"],
            entry.get("reranker_id"),
        )
        baseline_entry = results.get(baseline_key)
        if baseline_entry is None:
            continue
        entry["paired_vs_baseline"] = paired_vs_baseline(
            entry["metrics"],
            baseline_entry["metrics"],
            resamples=resamples,
            seed=seed,
        )
        entry["decision"] = evaluate_decision(entry, baseline_entry)
    ranking, shortlist = rank_and_shortlist(results, baseline_embedder)
    merged: dict[str, Any] = {
        **first,
        "generated_at": datetime.now(UTC).isoformat(),
        "results": results,
        "ranking": ranking,
        "shortlist": shortlist,
        "source_runs": source_runs,
        "bootstrap": {"resamples": int(resamples), "seed": int(seed), "level": 0.95},
        "notes": [
            *(first.get("notes") or []),
            "Combined from separate per-embedder live runs; paired comparisons "
            "and decisions were recomputed on the merged config set.",
        ],
    }
    return merged


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------


def _fmt_pct(value: Any, digits: int = 1) -> str:
    try:
        return f"{float(value) * 100.0:.{digits}f}"
    except (TypeError, ValueError):
        return "n/a"


def _fmt_ci(entry: dict[str, Any] | None) -> str:
    if not entry:
        return "n/a"
    return (
        f"{float(entry.get('point', 0.0)) * 100.0:.1f} "
        f"[{float(entry.get('low', 0.0)) * 100.0:.1f}, "
        f"{float(entry.get('high', 0.0)) * 100.0:.1f}]"
    )


def _fmt_num(value: Any, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "n/a"


def _label(entry: dict[str, Any]) -> str:
    return (
        f"{entry['embedder_id']} / {entry['header_mode']} / "
        f"{entry['reranker_id'] or 'none'}"
    )


def render_markdown(result: dict[str, Any]) -> str:
    counts = (result.get("split") or {}).get("counts") or {}
    lines: list[str] = []
    lines.append("# E2 Embedder bake-off — dev split")
    lines.append("")
    lines.append(f"- Generated: {result.get('generated_at')}")
    lines.append(
        f"- Split: {result['split']['name']} (final={result['split']['final']}) — "
        f"{counts.get('total', 0)} questions "
        f"({counts.get('answerable', 0)} answerable, "
        f"{counts.get('out_of_corpus', 0)} out-of-corpus; tags: "
        f"{counts.get('needs_table', 0)} table, "
        f"{counts.get('numeric', 0)} numeric, "
        f"{counts.get('spans_pages', 0)} spans pages)"
    )
    corpus = result.get("corpus") or {}
    lines.append(
        f"- Corpus: {corpus.get('units', 0)} units "
        f"({corpus.get('variant_key')}; non-evidence policy "
        f"{corpus.get('non_evidence_policy')}, "
        f"{corpus.get('non_evidence_units_filtered', 0)} filtered)"
    )
    boot = result.get("bootstrap") or {}
    lines.append(
        f"- Bootstrap: {boot.get('resamples')} resamples, seed {boot.get('seed')}, "
        "95% percentile CIs over questions"
    )
    lines.append(
        "- Live Colab inference only; offline proxy not used (proxy, not for decisions). "
        "No test split, no database writes."
    )
    lines.append("")

    results = list((result.get("results") or {}).values())
    order = result.get("ranking") or [entry["id"] for entry in results]
    by_id = {entry["id"]: entry for entry in results}
    ordered = [by_id[key] for key in order if key in by_id]
    for entry in results:
        if entry["id"] not in order:
            ordered.append(entry)

    lines.append("## Headline metrics")
    lines.append("")
    lines.append(
        "| Embedder | Header | Reranker | R@5 pre | R@10 pre | R@20 pre | "
        "R@50 pre | MRR pre | R@5 post | R@10 post | MRR post | AIC % | "
        "p95 ms | VRAM MB | dim | vec B | emb ms/1k |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for entry in ordered:
        m = entry["metrics"]
        emb = entry.get("embedding") or {}
        reranked = bool(m.get("reranked"))
        lines.append(
            "| "
            + " | ".join(
                [
                    entry["embedder_id"],
                    entry["header_mode"],
                    entry["reranker_id"] or "none",
                    _fmt_pct(m.get("recall_at_5_before_rerank")),
                    _fmt_pct(m.get("recall_at_10_before_rerank")),
                    _fmt_pct(m.get("recall_at_20_before_rerank")),
                    _fmt_pct(m.get("recall_at_50_before_rerank")),
                    f"{float(m.get('mrr_before_rerank', 0.0)):.4f}",
                    _fmt_pct(m.get("recall_at_5_after_rerank")) if reranked else "—",
                    _fmt_pct(m.get("recall_at_10_after_rerank")) if reranked else "—",
                    f"{float(m.get('mrr', 0.0)):.4f}" if reranked else "—",
                    _fmt_num(m.get("answer_in_context_pct"), 1),
                    _fmt_num(m.get("latency_ms_p95"), 1),
                    _fmt_num(emb.get("peak_vram_mb"), 1),
                    str(emb.get("dim", "n/a")),
                    str(emb.get("vector_bytes_f32", "n/a")),
                    _fmt_num(emb.get("embed_ms_per_1000_units"), 1),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append(
        "AIC = answer-in-context (expected snippet in the assembled drafter "
        "context); setting (a) uses the top-12 RRF units, setting (b) uses "
        "the post-rerank, thresholded top-12."
    )
    lines.append("")

    lines.append("## 95% bootstrap CIs")
    lines.append("")
    lines.append(
        "| Embedder | Header | Reranker | R@10 pre (CI) | MRR pre (CI) | "
        "R@10 post (CI) | MRR post (CI) | AIC (CI) |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for entry in ordered:
        m = entry["metrics"]
        reranked = bool(m.get("reranked"))
        lines.append(
            "| "
            + " | ".join(
                [
                    entry["embedder_id"],
                    entry["header_mode"],
                    entry["reranker_id"] or "none",
                    _fmt_ci(m.get("recall_at_10_before_rerank_ci95")),
                    _fmt_ci(m.get("mrr_before_rerank_ci95")),
                    _fmt_ci(m.get("recall_at_10_after_rerank_ci95"))
                    if reranked
                    else "—",
                    _fmt_ci(m.get("mrr_ci95")) if reranked else "—",
                    _fmt_ci(m.get("answer_in_context_ci95")),
                ]
            )
            + " |"
        )
    lines.append("")

    lines.append("## Tag breakdown (recall@10 before / after rerank)")
    lines.append("")
    lines.append(
        "| Embedder | Header | Reranker | table n | table pre | table post | "
        "numeric pre | numeric post | spans pre | spans post |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for entry in ordered:
        m = entry["metrics"]
        tags = m.get("by_tag") or {}
        reranked = bool(m.get("reranked"))
        cells = [entry["embedder_id"], entry["header_mode"], entry["reranker_id"] or "none"]
        table = tags.get("table") or {}
        cells.append(str(table.get("n", 0)))
        cells.append(_fmt_pct(table.get("recall_at_10_before_rerank")))
        cells.append(_fmt_pct(table.get("recall_at_10_after_rerank")) if reranked else "—")
        for tag in ("numeric", "spans_pages"):
            t = tags.get(tag) or {}
            cells.append(_fmt_pct(t.get("recall_at_10_before_rerank")))
            cells.append(_fmt_pct(t.get("recall_at_10_after_rerank")) if reranked else "—")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("## Out-of-corpus false retrieves")
    lines.append("")
    lines.append(
        "| Embedder | Header | Reranker | false top-5 | false top-1 | "
        "mean top-1 diagnostic | note |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for entry in ordered:
        m = entry["metrics"]
        note = (
            "threshold applied (min_rerank="
            f"{_fmt_num(m.get('min_rerank'), 2)})"
            if m.get("reranked")
            else "no threshold; top-5 exposure by construction (diagnostic only)"
        )
        diag = (
            _fmt_num(m.get("out_of_corpus_top1_cosine_mean"), 3)
            if not m.get("reranked")
            else "n/a"
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    entry["embedder_id"],
                    entry["header_mode"],
                    entry["reranker_id"] or "none",
                    f"{m.get('out_of_corpus_false_retrieve_top5', 0)}/"
                    f"{m.get('questions_out_of_corpus', 0)}",
                    f"{m.get('out_of_corpus_false_retrieve_top1', 0)}/"
                    f"{m.get('questions_out_of_corpus', 0)}",
                    diag,
                    note,
                ]
            )
            + " |"
        )
    lines.append("")

    lines.append("## Paired comparison vs baseline")
    lines.append("")
    lines.append(
        "| Embedder | Header | Reranker | Metric | base hits | cur hits | "
        "gained | lost | net | diff pp [95% CI] | McNemar p |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    paired_metrics = (
        "recall_at_10_before_rerank",
        "recall_at_5_before_rerank",
        "recall_at_10_after_rerank",
        "answer_in_context",
    )
    for entry in ordered:
        paired = entry.get("paired_vs_baseline")
        if not paired:
            continue
        for metric in paired_metrics:
            item = (paired.get("metrics") or {}).get(metric)
            if not item:
                continue
            ci = item.get("diff_ci95") or {}
            diff_pp = float(item.get("diff", 0.0)) * 100.0
            ci_text = (
                f"{diff_pp:+.1f} "
                f"[{float(ci.get('low', 0.0)) * 100.0:+.1f}, "
                f"{float(ci.get('high', 0.0)) * 100.0:+.1f}]"
            )
            lines.append(
                "| "
                + " | ".join(
                    [
                        entry["embedder_id"],
                        entry["header_mode"],
                        entry["reranker_id"] or "none",
                        metric,
                        str(item.get("baseline_hits", "")),
                        str(item.get("current_hits", "")),
                        str(item.get("gained", "")),
                        str(item.get("lost", "")),
                        str(item.get("net", "")),
                        ci_text,
                        f"{float(item.get('mcnemar_p', 1.0)):.4f}",
                    ]
                )
                + " |"
            )
    lines.append("")
    lines.append("### Gained / lost question ids (recall@10 before rerank)")
    lines.append("")
    for entry in ordered:
        paired = entry.get("paired_vs_baseline")
        if not paired:
            continue
        item = (paired.get("metrics") or {}).get("recall_at_10_before_rerank")
        if not item:
            continue
        lines.append(
            f"- {_label(entry)}: gained={item.get('gained_ids') or []}; "
            f"lost={item.get('lost_ids') or []}"
        )
    lines.append("")

    lines.append("## Decision rule (pre-registered)")
    lines.append("")
    lines.append(
        "| Embedder | Header | Reranker | gain pp | CI low | CI high | "
        "half-width pp | +3pp | CI>0 | no table loss | OOC top5=0 | VRAM ok | "
        "p95 ok | eligible | needs E5 |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for entry in ordered:
        decision = entry.get("decision")
        if not decision:
            if entry.get("is_baseline"):
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            entry["embedder_id"],
                            entry["header_mode"],
                            entry["reranker_id"] or "none",
                            "baseline",
                            "—",
                            "—",
                            "—",
                            "—",
                            "—",
                            "—",
                            "—",
                            "—",
                            "—",
                            "baseline",
                            "—",
                        ]
                    )
                    + " |"
                )
            continue
        checks = decision.get("checks") or {}
        ci = decision.get("diff_ci95") or {}
        def flag(value: Any) -> str:
            if value is None:
                return "n/a"
            return "yes" if value else "no"
        lines.append(
            "| "
            + " | ".join(
                [
                    entry["embedder_id"],
                    entry["header_mode"],
                    entry["reranker_id"] or "none",
                    _fmt_num(decision.get("recall_at_10_gain_pp"), 2),
                    _fmt_pct(ci.get("low")),
                    _fmt_pct(ci.get("high")),
                    _fmt_num(decision.get("ci_half_width_pp"), 2),
                    flag(checks.get("recall_gain_at_least_3pp")),
                    flag(checks.get("paired_ci_positive")),
                    flag(checks.get("no_table_tag_loss")),
                    flag(checks.get("ooc_false_top5_zero")),
                    flag(checks.get("within_vram_budget")),
                    flag(checks.get("within_latency_budget")),
                    flag(decision.get("eligible")),
                    flag(decision.get("needs_e5_screening")),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append(
        f"Budgets: peak VRAM <= {VRAM_BUDGET_MB:.0f} MB, query p95 <= "
        f"{LATENCY_P95_BUDGET_MS:.0f} ms, recall@10 gain >= "
        f"{DECISION_MIN_RECALL_GAIN * 100.0:.0f} pp, CI half-width > "
        f"{DECISION_MAX_CI_HALF_WIDTH * 100.0:.0f} pp triggers E5."
    )
    lines.append("")

    lines.append("## Shortlist for E3")
    lines.append("")
    shortlist = result.get("shortlist") or []
    if not shortlist:
        lines.append("- (no shortlist: baseline config was not part of this run)")
    for item in shortlist:
        lines.append(
            f"- {item.get('embedder_id')} ({'baseline' if item.get('is_baseline') else 'candidate'}) "
            f"config={item.get('config_id')} R@10 pre="
            f"{_fmt_pct(item.get('recall_at_10_before_rerank'))} "
            f"R@10 post={_fmt_pct(item.get('recall_at_10_after_rerank'))} "
            f"MRR={_fmt_num(item.get('mrr'), 4)}"
        )
    lines.append("")

    lines.append("## Notes")
    lines.append("")
    for note in result.get("notes") or []:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "E2 embedder bake-off on the S2 unit set (dev split only) using "
            "the live Colab inference server."
        )
    )
    parser.add_argument(
        "--gold",
        default=str(REPO_ROOT / "docs" / "chunking" / "bakeoff_gold.json"),
        help="gold question JSON (default docs/chunking/bakeoff_gold.json)",
    )
    parser.add_argument(
        "--chunk-cache",
        default="",
        help="JSON chunk cache (document -> variant key -> chunks)",
    )
    parser.add_argument(
        "--pages-json",
        default="",
        help="JSON page text dump (documentId -> pages with text)",
    )
    parser.add_argument(
        "--merge",
        action="append",
        default=[],
        help=(
            "merge existing per-embedder E2 result JSONs (repeatable or "
            "comma-separated) instead of calling the live server"
        ),
    )
    parser.add_argument(
        "--variant-key",
        default=DEFAULT_VARIANT_KEY,
        help=f"chunk cache variant key (default: {DEFAULT_VARIANT_KEY})",
    )
    parser.add_argument(
        "--embedder-profile",
        action="append",
        default=[],
        help="embedder profile id (repeatable or comma-separated; default: all)",
    )
    parser.add_argument(
        "--header-mode",
        choices=["none", "structured", "both"],
        default="both",
        help="header setting in the vector (default: both; runs structured then none)",
    )
    parser.add_argument(
        "--reranker-profile",
        default=DEFAULT_RERANKER_ID,
        help=f"reranker profile id for setting (b) (default: {DEFAULT_RERANKER_ID})",
    )
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="only setting (a): first stage only, no reranker",
    )
    parser.add_argument(
        "--skip-no-rerank",
        action="store_true",
        help="only setting (b): reranked config; useful for short resume runs",
    )
    parser.add_argument(
        "--baseline-embedder",
        default=DEFAULT_BASELINE_EMBEDDER,
        help=f"baseline embedder for paired comparisons (default: {DEFAULT_BASELINE_EMBEDDER})",
    )
    parser.add_argument(
        "--colab-url",
        default="",
        help="Colab inference base URL (default: COLAB_BASE_URL)",
    )
    parser.add_argument(
        "--colab-token",
        default="",
        help="Colab inference token (default: COLAB_TOKEN)",
    )
    parser.add_argument(
        "--live-timeout",
        type=float,
        default=600.0,
        help="per-request timeout seconds (default: 600; covers first weight load)",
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
        help="initial backoff seconds for live retries (default: 5)",
    )
    parser.add_argument(
        "--live-cache",
        default="",
        help=(
            "directory for per-config SQLite live caches "
            "(<embedder>__<header>__<rerank|none>.sqlite)"
        ),
    )
    parser.add_argument(
        "--no-unload",
        action="store_true",
        help="do not call /unload for the embedder between profiles",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="skip the per-profile warmup /embed call before timing",
    )
    parser.add_argument(
        "--split",
        choices=list(bo.SPLIT_VALUES),
        default="dev",
        help="gold split to evaluate: dev (default); test/all require --final",
    )
    parser.add_argument(
        "--final",
        action="store_true",
        help="milestone flag: allow reporting the test split (--split test/all)",
    )
    parser.add_argument(
        "--resamples",
        type=int,
        default=BOOTSTRAP_RESAMPLES,
        help=f"bootstrap resamples (default: {BOOTSTRAP_RESAMPLES})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=BOOTSTRAP_SEED,
        help=f"bootstrap seed (default: {BOOTSTRAP_SEED})",
    )
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "docs" / "chunking" / "e2_embedder_results.json"),
        help="JSON output path",
    )
    parser.add_argument(
        "--md",
        default=str(REPO_ROOT / "docs" / "chunking" / "e2_embedder_results.md"),
        help="markdown output path",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    if args.merge:
        paths: list[str] = []
        for value in args.merge:
            paths.extend(part.strip() for part in value.split(",") if part.strip())
        result = merge_result_files(
            paths, resamples=args.resamples, seed=args.seed
        )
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
    if args.split in ("test", "all") and not args.final:
        print(
            "The test split is reserved for milestone runs; pass --final "
            "to report --split test/all.",
            file=sys.stderr,
        )
        return 2
    gold_path = Path(args.gold)
    gold = bo.load_gold(gold_path)
    validation = bo.validate_gold(gold)
    if not validation["ok"]:
        print(
            "Gold set validation failed:\n- "
            + "\n- ".join(validation["errors"]),
            file=sys.stderr,
        )
        return 2
    if not args.chunk_cache or not args.pages_json:
        print(
            "--chunk-cache and --pages-json are required",
            file=sys.stderr,
        )
        return 2
    documents = load_corpus(
        args.chunk_cache,
        args.pages_json,
        variant_key=args.variant_key,
    )
    from app.core.config import get_settings

    settings = get_settings()
    live_config = {
        "base_url": args.colab_url or settings.colab_base_url,
        "token": args.colab_token or settings.colab_token,
        "timeout": args.live_timeout,
        "max_retries": args.live_retries,
        "retry_delay": args.live_retry_delay,
    }
    try:
        result = run_embedder_bakeoff(
            documents,
            gold,
            embedder_ids=args.embedder_profile or None,
            header_modes=header_modes_for(args.header_mode),
            reranker_id=args.reranker_profile,
            include_no_rerank=not (args.no_rerank or args.skip_no_rerank),
            settings=settings,
            live_config=live_config,
            disk_cache_dir=args.live_cache or None,
            progress=lambda message: print(
                f"[e2] {message}", file=sys.stderr, flush=True
            ),
            split=args.split,
            final=args.final,
            baseline_embedder=args.baseline_embedder,
            resamples=args.resamples,
            seed=args.seed,
            unload_between=not args.no_unload,
            warmup=not args.no_warmup,
            variant_key=args.variant_key,
        )
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    result["gold"]["path"] = str(gold_path)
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
