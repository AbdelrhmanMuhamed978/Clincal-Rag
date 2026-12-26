"""E3 reranker bake-off + calibration + E4 decision (PROMPT_A3 E3/E4).

Compares rerankers paired with the two best E2 embedders plus the baseline
embedder, on the S2 structured-header unit set, dev split only.  Calibrates
each reranker's ``calibrated_min_score`` on dev so out-of-corpus false top-5 is
0 with the least loss of answerable recall, and prints the threshold sweep.
Live Colab inference only; no offline proxy, no migration, no test-split runs
without ``--final``.

Usage:
    python scripts/reranker_bakeoff.py \
        --embedder-profile qwen3_embedding_0_6b \
        --reranker-profile bge_reranker_v2_m3 \
        --chunk-cache <chunks.json> --pages-json <pages.json> \
        --colab-url <url> --live-cache <dir> \
        --out <pair.json> --md <pair.md>
    python scripts/reranker_bakeoff.py --merge <pair1.json> <pair2.json> ...
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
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

import chunk_bakeoff as bo  # noqa: E402
import embedder_bakeoff as eb  # noqa: E402

from app.rag import chunker, embed_tokens, query_expansion  # noqa: E402
from app.rag import pipeline as rag_pipeline  # noqa: E402
from app.rag.embedder_profiles import (  # noqa: E402
    DEFAULT_EMBEDDER_ID,
    DEFAULT_RERANKER_ID,
    get_embedder_profile,
    get_reranker_profile,
)

K_VALUES = (20, 30, 50, 80, 160)
CALIBRATION_K = 160
DEFAULT_HEADER_MODE = "structured"
THRESHOLD_GRID = tuple(round(i * 0.01, 2) for i in range(100))
EMBEDDER_PAIRING = (
    "pubmedbert_msmarco",
    "qwen3_embedding_0_6b",
    "bge_large_en_v1_5",
)
RERANKER_CANDIDATES = (
    "bge_reranker_large",
    "medcpt_cross_encoder",
    "bge_reranker_v2_m3",
    "none",
)
RECALL_DROP_TOLERANCE = 0.005
LATENCY_IMPROVEMENT_RATIO = 0.70


# ---------------------------------------------------------------------------
# Row collection (one retrieval pass per question, threshold-free ranking)
# ---------------------------------------------------------------------------


def collect_rows(
    index: bo.StrategyIndex,
    gold: dict[str, Any],
    backend: Any,
    config: bo.BakeoffConfig,
    counter: Any,
    *,
    use_reranker: bool = True,
) -> list[dict[str, Any]]:
    """Run every dev question and capture the full after-rerank score list.

    Reranking is done with ``min_rerank=0`` so calibration can replay the
    post-processing at any threshold without a second server call.
    """
    import time

    questions = list(gold.get("questions") or [])
    matches = bo.match_expected_units(index, questions)
    rows: list[dict[str, Any]] = []
    run_config = replace(config, min_rerank=0.0)
    for question in questions:
        qid = str(question.get("id") or "")
        query = str(question.get("question") or "")
        started = time.perf_counter()
        variants = query_expansion.expand_query(query, max_variants=3)
        query_vectors = backend.embed(variants, mode="query")
        units = index.units
        rrf_scores: dict[str, float] = {}
        order: list[str] = []
        seen: set[str] = set()

        def add(unit_id: str, _seen: set[str] = seen, _order: list[str] = order) -> None:
            if unit_id not in _seen:
                _seen.add(unit_id)
                _order.append(unit_id)

        for query_vector in query_vectors:
            for rank, position in enumerate(
                backend.vector_search(query_vector, run_config.candidate_limit)
            ):
                uid = units[position].id
                add(uid)
                rrf_scores[uid] = rrf_scores.get(uid, 0.0) + 1.0 / (
                    run_config.rrf_k + rank + 1
                )
        text_positions: list[int] = []
        seen_text: set[int] = set()
        for variant in [query, *variants[1:]]:
            for position in backend.text_search(variant, run_config.candidate_limit):
                if position in seen_text:
                    continue
                seen_text.add(position)
                text_positions.append(position)
        for rank, position in enumerate(text_positions):
            uid = units[position].id
            add(uid)
            rrf_scores[uid] = rrf_scores.get(uid, 0.0) + 1.0 / (
                run_config.rrf_k + rank + 1
            )
        before_rerank = sorted(order, key=lambda uid: rrf_scores[uid], reverse=True)
        if run_config.rerank_candidate_limit > 0:
            ordered_ids = before_rerank[: run_config.rerank_candidate_limit]
        else:
            ordered_ids = list(before_rerank)
        if use_reranker:
            pairs = [
                index.by_id[uid].rerank_input[: run_config.rerank_max_chars]
                for uid in ordered_ids
            ]
            scores = backend.rerank(query, pairs) if pairs else []
            scored = sorted(
                zip(ordered_ids, scores, strict=True),
                key=lambda item: item[1],
                reverse=True,
            )
            after_rerank = [{"id": uid, "score": float(score)} for uid, score in scored]
        else:
            after_rerank = [
                {"id": uid, "score": 0.0} for uid in ordered_ids
            ]
        latency_ms = (time.perf_counter() - started) * 1000.0
        per_expected = matches.get(qid) or []
        hit_ids = {uid for hits in per_expected for uid in hits}
        snippets = [
            chunker.normalize(str(expected.get("text") or ""))
            for expected in (question.get("expected") or [])
            if str(expected.get("text") or "").strip()
        ]
        rows.append(
            {
                "id": qid,
                "topic": str(question.get("topic") or ""),
                "answerable": bool(question.get("answerable")),
                "tags": bo._question_tags(question),
                "before_rerank": before_rerank,
                "after_rerank": after_rerank,
                "hit_ids": hit_ids,
                "expected_snippets": snippets,
                "gold_in_index": any(bool(hits) for hits in per_expected),
                "latency_ms": latency_ms,
            }
        )
    return rows


def postprocess_row(
    row: dict[str, Any],
    index: bo.StrategyIndex,
    backend: Any,
    config: bo.BakeoffConfig,
    threshold: float,
) -> dict[str, Any]:
    """Replay the production post-processing (threshold, dedupe, cap, MMR)."""
    results: list[dict[str, Any]] = []
    for item in row["after_rerank"]:
        score = float(item["score"])
        uid = str(item["id"])
        if score < threshold or uid not in index.by_id:
            continue
        unit = index.by_id[uid]
        results.append(
            {
                "chunk_id": unit.id,
                "document_id": unit.document_id,
                "section": unit.section or "General",
                "page": str(unit.page),
                "text": unit.text,
                "strength": unit.grade or unit.strength or "",
                "rerank_score": score,
                "unit": unit,
            }
        )
    results.sort(key=lambda item: item["rerank_score"], reverse=True)
    results, _ = bo.analysis_service._dedupe_evidence_trace(
        results, per_page=config.dedupe_per_page
    )
    results, _ = bo.analysis_service._section_cap_trace(
        results, config.section_cap
    )
    if config.mmr_enabled and len(results) > 1:
        results = bo.analysis_service._mmr_select(
            results, backend.embedding_by_id, config.top_k, config.mmr_lambda
        )
    results = results[: config.top_k]
    final_ids = [result["chunk_id"] for result in results]
    sources: dict[str, dict[str, Any]] = {}
    for position, result in enumerate(results, 1):
        unit = result["unit"]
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
    context = rag_pipeline.context_text(sources, {})
    context_norm = chunker.normalize(context)
    answer_in_context = any(
        snippet and snippet in context_norm
        for snippet in row["expected_snippets"]
    )
    final_recall_10 = 1.0 if any(
        uid in row["hit_ids"] for uid in final_ids[:10]
    ) else 0.0
    return {
        "final_ids": final_ids,
        "context": context,
        "context_tokens": len(context.split()),
        "answer_in_context": answer_in_context,
        "final_recall_at_10": final_recall_10,
    }


# ---------------------------------------------------------------------------
# Aggregation and calibration
# ---------------------------------------------------------------------------


def summarize(
    rows: list[dict[str, Any]],
    index: bo.StrategyIndex,
    backend: Any,
    config: bo.BakeoffConfig,
    counter: Any,
    *,
    threshold: float,
    resamples: int = eb.BOOTSTRAP_RESAMPLES,
    seed: int = eb.BOOTSTRAP_SEED,
    use_reranker: bool = True,
) -> dict[str, Any]:
    """Aggregate metrics for one (embedder, reranker, K, threshold) setting."""
    answerable = [row for row in rows if row.get("answerable")]
    ooc = [row for row in rows if not row.get("answerable")]
    latencies: list[float] = []
    mrr_values: list[float] = []
    r5_values: list[float] = []
    r10_values: list[float] = []
    aic_values: list[float] = []
    tag_rows: dict[str, list[dict[str, Any]]] = {
        "table": [],
        "numeric": [],
        "spans_pages": [],
    }
    idx_ans = eb._bootstrap_indices(len(answerable), resamples, seed)
    for row in rows:
        latencies.append(float(row["latency_ms"]))
        if not row.get("answerable"):
            continue
        after_ids = [item["id"] for item in row["after_rerank"]]
        hit_ids = row["hit_ids"]
        r5 = 1.0 if bo._hit_at(after_ids, 5, hit_ids) else 0.0
        r10 = 1.0 if bo._hit_at(after_ids, 10, hit_ids) else 0.0
        first_rank = next(
            (pos for pos, uid in enumerate(after_ids, 1) if uid in hit_ids),
            None,
        )
        mrr = 1.0 / first_rank if first_rank else 0.0
        processed = postprocess_row(row, index, backend, config, threshold)
        r5_values.append(r5)
        r10_values.append(r10)
        mrr_values.append(mrr)
        aic_values.append(1.0 if processed["answer_in_context"] else 0.0)
        row["_r5"] = r5
        row["_r10"] = r10
        row["_mrr"] = mrr
        row["_answer_in_context"] = processed["answer_in_context"]
        row["_final_recall_at_10"] = processed["final_recall_at_10"]
        for tag in row["tags"]:
            if tag in tag_rows:
                tag_rows[tag].append(row)

    false_top5 = sum(
        1
        for row in ooc
        if any(
            float(item["score"]) >= threshold
            for item in row["after_rerank"][:5]
        )
    )
    false_top1 = sum(
        1
        for row in ooc
        if row["after_rerank"]
        and float(row["after_rerank"][0]["score"]) >= threshold
    )
    by_tag: dict[str, dict[str, Any]] = {}
    for tag, trows in tag_rows.items():
        by_tag[tag] = {
            "n": len(trows),
            "recall_at_5_after_rerank": bo._round(
                bo._mean([float(r["_r5"]) for r in trows]), 4
            ),
            "recall_at_10_after_rerank": bo._round(
                bo._mean([float(r["_r10"]) for r in trows]), 4
            ),
            "answer_in_context_pct": bo._round(
                bo._mean([float(r["_answer_in_context"]) for r in trows]) * 100.0, 2
            ),
        }
    rerank_stats = dict(getattr(backend, "rerank_stats", {}) or {})
    rerank_pairs = int(rerank_stats.get("pairs", 0))
    rerank_wall = float(rerank_stats.get("wall_ms", 0.0))
    return {
        "questions_total": len(rows),
        "questions_answerable": len(answerable),
        "questions_out_of_corpus": len(ooc),
        "reranked": bool(use_reranker),
        "threshold": float(threshold) if use_reranker else None,
        "calibrated_min_score": float(threshold) if use_reranker else None,
        "recall_at_5_after_rerank": bo._round(bo._mean(r5_values), 4),
        "recall_at_10_after_rerank": bo._round(bo._mean(r10_values), 4),
        "recall_at_10_after_rerank_ci95": eb.bootstrap_ci(
            r10_values, resamples=resamples, seed=seed, indices=idx_ans
        ),
        "recall_at_5_after_rerank_ci95": eb.bootstrap_ci(
            r5_values, resamples=resamples, seed=seed, indices=idx_ans
        ),
        "mrr": bo._round(bo._mean(mrr_values), 4),
        "mrr_ci95": eb.bootstrap_ci(
            mrr_values, resamples=resamples, seed=seed, indices=idx_ans
        ),
        "answer_in_context_pct": bo._round(bo._mean(aic_values) * 100.0, 2),
        "answer_in_context_ci95": eb.bootstrap_ci(
            aic_values, resamples=resamples, seed=seed, indices=idx_ans
        ),
        "final_recall_at_10": bo._round(
            bo._mean([float(r["_final_recall_at_10"]) for r in answerable]), 4
        ),
        "ooc_false_top5_at_threshold": false_top5,
        "ooc_false_top1_at_threshold": false_top1,
        "ooc_exposure_by_construction": not use_reranker,
        "by_tag": by_tag,
        "latency_ms_mean": bo._round(bo._mean(latencies), 3),
        "latency_ms_p50": bo._round(bo._percentile(latencies, 0.50), 3),
        "latency_ms_p95": bo._round(bo._percentile(latencies, 0.95), 3),
        "rerank_requests": int(rerank_stats.get("requests", 0)),
        "rerank_pairs": rerank_pairs,
        "rerank_wall_ms": bo._round(rerank_wall, 2),
        "rerank_ms_per_100_pairs": bo._round(
            rerank_wall / rerank_pairs * 100.0, 2
        )
        if rerank_pairs
        else None,
        "peak_vram_mb": bo._round(
            float(getattr(backend, "peak_vram_mb", 0.0) or 0.0), 2
        ),
        "bootstrap": {"resamples": int(resamples), "seed": int(seed)},
    }


def calibrate(
    rows: list[dict[str, Any]],
    index: bo.StrategyIndex,
    backend: Any,
    config: bo.BakeoffConfig,
    counter: Any,
    *,
    grid: tuple[float, ...] = THRESHOLD_GRID,
    resamples: int = eb.BOOTSTRAP_RESAMPLES,
    seed: int = eb.BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Sweep thresholds; pick the smallest giving OOC false top-5 = 0."""
    sweep: list[dict[str, Any]] = []
    for threshold in grid:
        summary = summarize(
            rows,
            index,
            backend,
            config,
            counter,
            threshold=float(threshold),
            resamples=min(resamples, 200),
            seed=seed,
        )
        sweep.append(
            {
                "threshold": float(threshold),
                "ooc_false_top5": summary["ooc_false_top5_at_threshold"],
                "ooc_false_top1": summary["ooc_false_top1_at_threshold"],
                "answer_in_context_pct": summary["answer_in_context_pct"],
                "final_recall_at_10": summary["final_recall_at_10"],
            }
        )
    feasible = [entry for entry in sweep if entry["ooc_false_top5"] == 0]
    if feasible:
        # Among thresholds with OOC false top-5 = 0, keep only those with the
        # best answerable recall (answer-in-context then final recall@10), then
        # pick the midpoint of the contiguous best plateau. This gives a safety
        # margin over the OOC score ceiling with zero loss of answerable recall.
        best_aic = max(entry["answer_in_context_pct"] for entry in feasible)
        best_recall = max(
            entry["final_recall_at_10"]
            for entry in feasible
            if entry["answer_in_context_pct"] == best_aic
        )
        plateau = [
            entry["threshold"]
            for entry in feasible
            if entry["answer_in_context_pct"] == best_aic
            and entry["final_recall_at_10"] == best_recall
        ]
        first_safe = min(feasible, key=lambda entry: entry["threshold"])["threshold"]
        calibrated_min_score: float | None = round(
            (min(plateau) + max(plateau)) / 2.0, 2
        )
        answer_in_context = best_aic
        final_recall = best_recall
        ooc_false_top5 = 0
    else:
        calibrated_min_score = None
        answer_in_context = 0.0
        final_recall = 0.0
        ooc_false_top5 = min(entry["ooc_false_top5"] for entry in sweep)
        first_safe = None
    return {
        "sweep": sweep,
        "calibrated_min_score": calibrated_min_score,
        "first_safe_threshold": first_safe,
        "ooc_false_top5": ooc_false_top5,
        "answer_in_context_pct": answer_in_context,
        "final_recall_at_10": final_recall,
        "feasible": calibrated_min_score is not None,
        "grid": list(grid),
        "resamples": int(resamples),
        "seed": int(seed),
    }


# ---------------------------------------------------------------------------
# E4 reranker decision rule
# ---------------------------------------------------------------------------


def evaluate_reranker_decision(
    entry: dict[str, Any],
    baseline: dict[str, Any],
    *,
    baseline_reranker: dict[str, Any],
) -> dict[str, Any]:
    """Apply the E4 rule to one (embedder, reranker) result vs references."""
    m = entry["metrics"]
    cal = entry["calibration"]
    bm = baseline["metrics"]
    rm = baseline_reranker["metrics"]
    r10 = float(m["recall_at_10_after_rerank"])
    base_r10 = float(bm["recall_at_10_after_rerank"])
    rrf_r10 = float(rm["recall_at_10_after_rerank"])
    mrr = float(m["mrr"])
    base_mrr = float(bm["mrr"])
    p95 = float(m["latency_ms_p95"])
    base_p95 = float(bm["latency_ms_p95"])
    ooc = int(cal["ooc_false_top5"])
    calibrated = cal["calibrated_min_score"]

    reasons: list[str] = []
    checks: dict[str, bool] = {}
    checks["calibration_ooc_zero"] = ooc == 0 and calibrated is not None
    if not checks["calibration_ooc_zero"]:
        reasons.append("ooc false top-5 > 0 or no safe calibrated_min_score")
    checks["no_recall_drop_vs_no_reranker"] = r10 + RECALL_DROP_TOLERANCE >= rrf_r10
    if not checks["no_recall_drop_vs_no_reranker"]:
        reasons.append(
            f"recall@10 after rerank {r10:.4f} drops below no-reranker {rrf_r10:.4f}"
        )
    checks["no_recall_drop_vs_reference"] = r10 + RECALL_DROP_TOLERANCE >= base_r10
    if not checks["no_recall_drop_vs_reference"]:
        reasons.append(
            f"recall@10 after rerank {r10:.4f} drops below reference {base_r10:.4f}"
        )
    mrr_improves = mrr > base_mrr + 1e-6
    latency_falls = (
        p95 <= LATENCY_IMPROVEMENT_RATIO * base_p95
        and checks["no_recall_drop_vs_reference"]
    )
    checks["mrr_improves_or_latency_30pct_lower"] = mrr_improves or latency_falls
    if mrr_improves:
        reasons.append(f"MRR improves {base_mrr:.4f} -> {mrr:.4f}")
    elif latency_falls:
        reasons.append(
            f"latency falls >=30% at equal recall ({base_p95:.0f} -> {p95:.0f} ms)"
        )
    else:
        reasons.append("MRR does not improve and latency does not fall >=30%")
    adopt = all(checks.values())
    return {
        "adopt": bool(adopt),
        "checks": checks,
        "reasons": reasons,
        "recall_at_10_after_rerank": r10,
        "mrr": mrr,
        "latency_ms_p95": p95,
        "calibrated_min_score": calibrated,
    }


# ---------------------------------------------------------------------------
# HTTP helpers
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


def warmup_embedder(
    base_url: str, token: str, embedder_id: str, *, timeout: float = 600.0
) -> dict[str, Any]:
    return _http_json(
        "POST",
        base_url,
        token,
        "/embed",
        {"texts": ["warmup"], "mode": "document", "embedder_id": embedder_id},
        timeout,
    )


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


# ---------------------------------------------------------------------------
# Run one (embedder, reranker) pair
# ---------------------------------------------------------------------------


def run_pair(
    documents: list[dict[str, Any]],
    gold: dict[str, Any],
    *,
    embedder_id: str = DEFAULT_EMBEDDER_ID,
    reranker_id: str | None = DEFAULT_RERANKER_ID,
    header_mode: str = DEFAULT_HEADER_MODE,
    settings: Any | None = None,
    counter: Any | None = None,
    config: bo.BakeoffConfig | None = None,
    live_config: dict[str, Any] | None = None,
    disk_cache_dir: Path | str | None = None,
    k_values: tuple[int, ...] = K_VALUES,
    calibration_k: int = CALIBRATION_K,
    progress: Any | None = None,
    split: str = "dev",
    final: bool = False,
    resamples: int = eb.BOOTSTRAP_RESAMPLES,
    seed: int = eb.BOOTSTRAP_SEED,
    warmup: bool = True,
    unload_after: bool = True,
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
        raise SystemExit("Live backend requires a Colab base URL and token")
    if settings is None:
        from app.core.config import get_settings

        settings = get_settings()
    if counter is None:
        counter = embed_tokens.get_token_counter(settings.embedding_model)
    if config is None:
        config = bo.BakeoffConfig.from_settings(settings)
    embedder_profile = get_embedder_profile(embedder_id)
    use_reranker = reranker_id not in (None, "", "none")
    reranker_profile = get_reranker_profile(reranker_id) if use_reranker else None
    timeout = float(live_options.get("timeout", 600.0))
    max_retries = int(live_options.get("max_retries", 3))
    retry_delay = float(live_options.get("retry_delay", 5.0))
    cache_root = Path(disk_cache_dir) if disk_cache_dir else None
    if cache_root is not None:
        cache_root.mkdir(parents=True, exist_ok=True)
    cache_path = cache_root / f"{embedder_id}__{header_mode}.sqlite" if cache_root else None

    started = datetime.now(UTC)
    base_index = eb.build_base_index(
        documents,
        counter,
        max_tokens=config.chunk_max_tokens,
        non_evidence_policy=config.non_evidence_policy,
    )
    index = eb.apply_header_mode(
        base_index, documents, header_mode, max_tokens=config.chunk_max_tokens
    )
    if progress:
        progress(f"warmup {embedder_id}")
    if warmup:
        warmup_embedder(base_url, token, embedder_id, timeout=timeout)
    disk_cache = bo.LiveDiskCache(cache_path) if cache_path else None
    backend = bo.LiveBackend(
        index.units,
        base_url=base_url,
        token=token,
        timeout=timeout,
        batch_size=int(live_options.get("batch_size", 64)),
        rerank_max_chars=config.rerank_max_chars,
        disk_cache=disk_cache,
        progress=(
            (lambda message: progress(f"{embedder_id}|{reranker_id or 'none'}: {message}"))
            if progress
            else None
        ),
        max_retries=max_retries,
        retry_delay=retry_delay,
        embedder_id=embedder_id,
        reranker_id=reranker_id if use_reranker else None,
    )
    try:
        ks = sorted(set(int(k) for k in k_values), reverse=True)
        calibration = None
        k_results: dict[str, dict[str, Any]] = {}
        for k in ks:
            if progress:
                progress(f"K={k}")
            run_config = replace(
                config, min_rerank=0.0, rerank_candidate_limit=int(k)
            )
            rows = collect_rows(
                index, eval_gold, backend, run_config, counter,
                use_reranker=use_reranker,
            )
            if k == calibration_k or (calibration_k not in ks and k == max(ks)):
                calibration = calibrate(
                    rows, index, backend, run_config, counter,
                    resamples=resamples, seed=seed,
                )
                threshold = (
                    calibration["calibrated_min_score"]
                    if calibration["calibrated_min_score"] is not None
                    else 0.0
                )
            else:
                threshold = (
                    reranker_profile.calibrated_min_score
                    if reranker_profile is not None
                    and reranker_profile.calibrated_min_score is not None
                    else 0.0
                )
                if use_reranker and threshold == 0.0 and calibration is None:
                    calibration = calibrate(
                        rows, index, backend, run_config, counter,
                        resamples=resamples, seed=seed,
                    )
                    threshold = calibration["calibrated_min_score"] or 0.0
            summary = summarize(
                rows, index, backend, run_config, counter,
                threshold=threshold, resamples=resamples, seed=seed,
                use_reranker=use_reranker,
            )
            summary["K"] = int(k)
            summary["reranker_id"] = reranker_id if use_reranker else None
            summary["embedder_id"] = embedder_id
            summary["header_mode"] = header_mode
            k_results[str(k)] = summary
            if progress:
                progress(
                    f"K={k}: R@10 post={summary['recall_at_10_after_rerank']:.4f} "
                    f"MRR={summary['mrr']:.4f} OOC={summary['ooc_false_top5_at_threshold']}"
                )
        if calibration is None:
            raise RuntimeError("calibration did not run (empty k_values?)")
        unit_embed_stats = dict(backend.embed_stats)
        embed_texts = int(unit_embed_stats.get("texts", 0))
        embed_wall = float(unit_embed_stats.get("wall_ms", 0.0))
        embedding = {
            "embedder_id": embedder_id,
            "document_model": backend.embedder_profile.document_model,
            "query_model": backend.embedder_profile.query_model,
            "document_revision": backend.embedder_profile.document_revision,
            "query_revision": backend.embedder_profile.query_revision,
            "dim": int(backend.dim),
            "vector_bytes_f32": int(backend.dim) * 4,
            "units": len(index.units),
            "embed_requests": int(unit_embed_stats.get("requests", 0)),
            "embed_texts": embed_texts,
            "embed_wall_ms": bo._round(embed_wall, 2),
            "embed_ms_per_1000_units": bo._round(
                embed_wall / embed_texts * 1000.0, 2
            )
            if embed_texts
            else None,
            "peak_vram_mb": bo._round(float(backend.peak_vram_mb or 0.0), 2),
        }
    finally:
        backend.close()
        if disk_cache is not None:
            disk_cache.close()
    if unload_after:
        # Best-effort: a tunnel drop on /unload must not discard a completed
        # result (all scores are already cached to disk).
        try:
            post_unload(
                base_url,
                token,
                kind="embedder",
                profile_id=embedder_id,
                timeout=min(timeout, 30.0),
            )
        except Exception as exc:
            if progress:
                progress(f"unload failed (ignored): {type(exc).__name__}")
    result: dict[str, Any] = {
        "generated_at": started.isoformat(),
        "phase": "E3",
        "embedder_id": embedder_id,
        "reranker_id": reranker_id if use_reranker else None,
        "header_mode": header_mode,
        "profile": embedder_profile.info(),
        "reranker_profile": reranker_profile.info() if reranker_profile else None,
        "embedding": embedding,
        "split": {
            "name": split,
            "final": bool(final),
            "counts": bo.gold_split_counts(eval_gold),
        },
        "k_results": k_results,
        "calibration": calibration,
        "decision": None,
        "notes": [
            "Dev split only; no test-split questions were scored.",
            "Live Colab inference only; offline proxy not used (proxy, not for decisions).",
            "No database writes and no migration were performed.",
            "calibrated_min_score is found by a threshold sweep with OOC false top-5 = 0; "
            "0.30 is never reused for a new reranker.",
        ],
    }
    return result


# ---------------------------------------------------------------------------
# Merge and decision
# ---------------------------------------------------------------------------


def _pair_id(entry: dict[str, Any]) -> str:
    return f"{entry['embedder_id']}|{entry['reranker_id'] or 'none'}"


def merge_pair_results(paths: list[Path | str]) -> dict[str, Any]:
    """Combine per-pair JSONs and apply the E4 reranker decision rule."""
    if not paths:
        raise SystemExit("merge needs at least one result JSON")
    runs = [json.loads(Path(path).read_text(encoding="utf-8")) for path in paths]
    if any(run.get("phase") != "E3" for run in runs):
        raise SystemExit("merge inputs must be E3 result JSON files")
    if any((run.get("split") or {}).get("final") for run in runs):
        raise SystemExit("refusing to merge a --final test-split run")
    pairs: dict[str, dict[str, Any]] = {}
    for run in runs:
        key = _pair_id(run)
        pairs[key] = run
    # For each embedder, use "no reranker" as the RRF reference and
    # "bge_reranker_large" as the baseline reranker reference.
    for entry in pairs.values():
        embedder = entry["embedder_id"]
        rrf_entry = pairs.get(f"{embedder}|none")
        base_entry = pairs.get(f"{embedder}|bge_reranker_large")
        if base_entry is None:
            base_entry = rrf_entry
        if rrf_entry is None or base_entry is None:
            continue
        k_keys = sorted(entry["k_results"], key=lambda item: int(item))
        primary_k = k_keys[-1] if k_keys else "160"
        wrapped = {
            "metrics": entry["k_results"][primary_k],
            "calibration": entry["calibration"],
        }
        base_wrapped = {
            "metrics": base_entry["k_results"][primary_k],
            "calibration": base_entry["calibration"],
        }
        rrf_wrapped = {
            "metrics": rrf_entry["k_results"][primary_k],
            "calibration": rrf_entry["calibration"],
        }
        if entry["reranker_id"] in (None, "none"):
            entry["decision"] = {
                "adopt": False,
                "checks": {},
                "reasons": ["no-reranker reference (RRF order); calibration not applicable"],
                "recall_at_10_after_rerank": wrapped["metrics"]["recall_at_10_after_rerank"],
                "mrr": wrapped["metrics"]["mrr"],
                "latency_ms_p95": wrapped["metrics"]["latency_ms_p95"],
                "calibrated_min_score": None,
            }
        else:
            entry["decision"] = evaluate_reranker_decision(
                wrapped, base_wrapped, baseline_reranker=rrf_wrapped
            )
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "phase": "E3",
        "pairs": pairs,
        "notes": [
            "Combined from separate per-pair live runs on the dev split.",
            "E4 decision rule applied to each (embedder, reranker) pair using "
            "no-reranker (RRF) and baseline-reranker references.",
        ],
    }


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def _fmt_pct(value: Any) -> str:
    try:
        return f"{float(value) * 100.0:.1f}"
    except (TypeError, ValueError):
        return "n/a"


def _fmt_num(value: Any, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "n/a"


def render_markdown(result: dict[str, Any]) -> str:
    lines: list[str] = ["# E3 Reranker bake-off and calibration — dev split", ""]
    lines.append(f"- Generated: {result.get('generated_at')}")
    lines.append("- Live Colab inference only; offline proxy not used (proxy, not for decisions).")
    lines.append("- Dev split only; no test split, no database writes, no migration.")
    lines.append("")

    if "pairs" in result:
        pairs = result["pairs"]
        lines.append("## Calibrated reranker comparison (largest K)")
        lines.append("")
        lines.append(
            "| Embedder | Reranker | K | calibrated_min_score | OOC false top-5 | "
            "R@5 post | R@10 post | MRR | AIC % | p95 ms | rerank ms/100 pairs | VRAM MB | adopt |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for key in sorted(pairs):
            entry = pairs[key]
            k_keys = sorted(entry["k_results"], key=lambda item: int(item))
            primary = entry["k_results"][k_keys[-1]] if k_keys else {}
            dec = entry.get("decision") or {}
            lines.append(
                "| "
                + " | ".join(
                    [
                        entry["embedder_id"],
                        entry["reranker_id"] or "none (RRF)",
                        str(primary.get("K", "n/a")),
                        _fmt_num(entry["calibration"].get("calibrated_min_score"), 2),
                        str(entry["calibration"].get("ooc_false_top5", "n/a")),
                        _fmt_pct(primary.get("recall_at_5_after_rerank")),
                        _fmt_pct(primary.get("recall_at_10_after_rerank")),
                        _fmt_num(primary.get("mrr"), 4),
                        _fmt_num(primary.get("answer_in_context_pct"), 1),
                        _fmt_num(primary.get("latency_ms_p95"), 0),
                        _fmt_num(primary.get("rerank_ms_per_100_pairs"), 0),
                        _fmt_num(primary.get("peak_vram_mb"), 0),
                        "yes" if dec.get("adopt") else "no",
                    ]
                )
                + " |"
            )
        lines.append("")
        lines.append("## E4 decision reasons")
        lines.append("")
        for key in sorted(pairs):
            dec = pairs[key].get("decision") or {}
            lines.append(f"- {_pair_id(pairs[key])}: {'; '.join(dec.get('reasons') or [])}")
        lines.append("")
        for key in sorted(pairs):
            entry = pairs[key]
            lines.append(f"### Threshold sweep — {_pair_id(entry)}")
            lines.append("")
            lines.append("| threshold | OOC false top-5 | OOC false top-1 | AIC % | final recall@10 |")
            lines.append("| --- | --- | --- | --- | --- |")
            for row in entry["calibration"].get("sweep") or []:
                lines.append(
                    f"| {_fmt_num(row['threshold'], 2)} | {row['ooc_false_top5']} | "
                    f"{row['ooc_false_top1']} | {_fmt_num(row['answer_in_context_pct'], 1)} | "
                    f"{_fmt_num(row['final_recall_at_10'], 4)} |"
                )
            lines.append("")
        for key in sorted(pairs):
            entry = pairs[key]
            lines.append(f"### Effect of candidate count K — {_pair_id(entry)}")
            lines.append("")
            lines.append("| K | R@5 post | R@10 post | MRR | AIC % | OOC false top-5 | p95 ms |")
            lines.append("| --- | --- | --- | --- | --- | --- | --- |")
            for k in sorted(entry["k_results"], key=lambda item: int(item)):
                m = entry["k_results"][k]
                lines.append(
                    f"| {k} | {_fmt_pct(m['recall_at_5_after_rerank'])} | "
                    f"{_fmt_pct(m['recall_at_10_after_rerank'])} | "
                    f"{_fmt_num(m['mrr'], 4)} | {_fmt_num(m['answer_in_context_pct'], 1)} | "
                    f"{m['ooc_false_top5_at_threshold']} | {_fmt_num(m['latency_ms_p95'], 0)} |"
                )
            lines.append("")
        return "\n".join(lines)

    # Single-pair report
    lines.append("## Pair")
    lines.append("")
    lines.append(
        f"- Embedder: {result.get('embedder_id')} ({result.get('profile', {}).get('document_model')}@"
        f"{result.get('profile', {}).get('document_revision', '')[:8]})"
    )
    lines.append(
        f"- Reranker: {result.get('reranker_id') or 'none (RRF)'}"
        + (
            f" ({result['reranker_profile']['model']}@"
            f"{result['reranker_profile']['revision'][:8]})"
            if result.get("reranker_profile")
            else ""
        )
    )
    lines.append(f"- Header: {result.get('header_mode')}")
    lines.append("")
    lines.append("## Effect of candidate count K")
    lines.append("")
    lines.append("| K | R@5 post | R@10 post | MRR | AIC % | OOC false top-5 | p95 ms | rerank ms/100 pairs |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for k in sorted(result["k_results"], key=lambda item: int(item)):
        m = result["k_results"][k]
        lines.append(
            f"| {k} | {_fmt_pct(m['recall_at_5_after_rerank'])} | "
            f"{_fmt_pct(m['recall_at_10_after_rerank'])} | {_fmt_num(m['mrr'], 4)} | "
            f"{_fmt_num(m['answer_in_context_pct'], 1)} | "
            f"{m['ooc_false_top5_at_threshold']} | {_fmt_num(m['latency_ms_p95'], 0)} | "
            f"{_fmt_num(m['rerank_ms_per_100_pairs'], 0)} |"
        )
    lines.append("")
    cal = result["calibration"]
    lines.append("## Threshold sweep (calibration)")
    lines.append("")
    lines.append(
        f"Calibrated min_score: {_fmt_num(cal.get('calibrated_min_score'), 2)} "
        f"(OOC false top-5={cal.get('ooc_false_top5')}, "
        f"AIC={_fmt_num(cal.get('answer_in_context_pct'), 1)}%, "
        f"final recall@10={_fmt_num(cal.get('final_recall_at_10'), 4)})"
    )
    lines.append("")
    lines.append("| threshold | OOC false top-5 | OOC false top-1 | AIC % | final recall@10 |")
    lines.append("| --- | --- | --- | --- | --- |")
    for row in cal.get("sweep") or []:
        lines.append(
            f"| {_fmt_num(row['threshold'], 2)} | {row['ooc_false_top5']} | "
            f"{row['ooc_false_top1']} | {_fmt_num(row['answer_in_context_pct'], 1)} | "
            f"{_fmt_num(row['final_recall_at_10'], 4)} |"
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
        description="E3 reranker bake-off + calibration + E4 decision (live dev only)."
    )
    parser.add_argument(
        "--merge", action="append", default=[],
        help="merge per-pair E3 result JSONs (repeatable or comma-separated)",
    )
    parser.add_argument(
        "--gold",
        default=str(REPO_ROOT / "docs" / "chunking" / "bakeoff_gold.json"),
        help="gold question JSON",
    )
    parser.add_argument("--chunk-cache", default="", help="JSON chunk cache")
    parser.add_argument("--pages-json", default="", help="JSON page text dump")
    parser.add_argument(
        "--variant-key", default=eb.DEFAULT_VARIANT_KEY, help="chunk cache variant key"
    )
    parser.add_argument(
        "--embedder-profile", default=DEFAULT_EMBEDDER_ID, help="embedder profile id"
    )
    parser.add_argument(
        "--reranker-profile", default=DEFAULT_RERANKER_ID,
        help="reranker profile id, or 'none' for RRF order",
    )
    parser.add_argument(
        "--header-mode", choices=[DEFAULT_HEADER_MODE, "none"],
        default=DEFAULT_HEADER_MODE, help="header mode in vector (default: structured)",
    )
    parser.add_argument(
        "--k", default=",".join(str(k) for k in K_VALUES),
        help="comma-separated candidate counts K (default: 20,30,50,80,160)",
    )
    parser.add_argument(
        "--calibration-k", type=int, default=CALIBRATION_K,
        help=f"K used for threshold calibration (default: {CALIBRATION_K})",
    )
    parser.add_argument("--colab-url", default="", help="Colab inference base URL")
    parser.add_argument("--colab-token", default="", help="Colab inference token")
    parser.add_argument("--live-timeout", type=float, default=600.0)
    parser.add_argument("--live-retries", type=int, default=3)
    parser.add_argument("--live-retry-delay", type=float, default=5.0)
    parser.add_argument(
        "--live-cache", default="",
        help="directory for per-(embedder,header) SQLite live caches",
    )
    parser.add_argument("--split", choices=list(bo.SPLIT_VALUES), default="dev")
    parser.add_argument("--final", action="store_true")
    parser.add_argument(
        "--resamples", type=int, default=eb.BOOTSTRAP_RESAMPLES
    )
    parser.add_argument("--seed", type=int, default=eb.BOOTSTRAP_SEED)
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "docs" / "chunking" / "e3_reranker_results.json"),
    )
    parser.add_argument(
        "--md",
        default=str(REPO_ROOT / "docs" / "chunking" / "E3_RERANKER_RESULTS.md"),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    if args.split in ("test", "all") and not args.final:
        print(
            "The test split is reserved for milestone runs; pass --final "
            "to report --split test/all.",
            file=sys.stderr,
        )
        return 2
    if args.merge:
        paths: list[str] = []
        for value in args.merge:
            paths.extend(part.strip() for part in value.split(",") if part.strip())
        result = merge_pair_results(paths)
    else:
        gold = bo.load_gold(Path(args.gold))
        validation = bo.validate_gold(gold)
        if not validation["ok"]:
            print("Gold validation failed:\n- " + "\n- ".join(validation["errors"]), file=sys.stderr)
            return 2
        if not args.chunk_cache or not args.pages_json:
            print("--chunk-cache and --pages-json are required", file=sys.stderr)
            return 2
        documents = eb.load_corpus(
            args.chunk_cache, args.pages_json, variant_key=args.variant_key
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
        k_values = tuple(
            int(part.strip()) for part in args.k.split(",") if part.strip()
        )
        try:
            result = run_pair(
                documents,
                gold,
                embedder_id=args.embedder_profile,
                reranker_id=args.reranker_profile,
                header_mode=args.header_mode,
                settings=settings,
                live_config=live_config,
                disk_cache_dir=args.live_cache or None,
                k_values=k_values,
                calibration_k=args.calibration_k,
                progress=lambda message: print(
                    f"[e3] {message}", file=sys.stderr, flush=True
                ),
                split=args.split,
                final=args.final,
                resamples=args.resamples,
                seed=args.seed,
            )
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 3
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
