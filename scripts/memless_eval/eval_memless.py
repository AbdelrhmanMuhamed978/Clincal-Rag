"""Phase 0: Evaluate Memless retrieval against our actual corpus.

Loads all 281 chunks from our workspace into a throwaway MemlessDB,
runs the cross-guideline gold set, and scores evidence coverage.
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from memless import MemlessDB  # noqa: E402

CHUNKS_FILE = HERE / "chunks_export.json"
GOLD_FILE = HERE / "cross_guideline_gold.json"

DOC_DATES = {
    "dbde1c163bea44c2ac9f0d2d85876415": datetime(2010, 1, 15, tzinfo=timezone.utc),
    "7cc6cf013e204ac599a6391193b116cc": datetime(2025, 1, 1, tzinfo=timezone.utc),
}
DOC_NAMES = {
    "dbde1c163bea44c2ac9f0d2d85876415": "CID2010",
    "7cc6cf013e204ac599a6391193b116cc": "ESC-Dyslip",
}


def load_chunks(db: MemlessDB, chunks: list[dict]) -> int:
    loaded = 0
    for i, chunk in enumerate(chunks):
        text = chunk.get("text") or ""
        if not text.strip():
            continue
        doc_id = chunk["documentId"]
        doc_date = DOC_DATES.get(doc_id)
        prefix = f"[{DOC_NAMES.get(doc_id, doc_id[:8])} chunk {chunk.get('_id', '?')[:8]}] "
        db.remember(prefix + text[:2000], valid_from=doc_date)
        loaded += 1
        if (i + 1) % 50 == 0:
            print(f"  loaded {i + 1}/{len(chunks)} chunks...", flush=True)
    return loaded


def to_dict(obj) -> dict:
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if isinstance(obj, dict):
        return obj
    return {}


def score_case(result, case: dict) -> dict:
    r = to_dict(result)
    answer_text = (r.get("answer") or "").lower()
    evidence = case.get("evidence") or []
    claims = case.get("claims") or []

    evidence_hits = [phrase for phrase in evidence if phrase.lower() in answer_text]
    claim_hits = [phrase for phrase in claims if phrase.lower() in answer_text]

    evidence_coverage = len(evidence_hits) / len(evidence) if evidence else None
    claim_recall = len(claim_hits) / len(claims) if claims else None

    subgraph = r.get("subgraph") or {}
    if hasattr(subgraph, "model_dump"):
        subgraph = subgraph.model_dump()
    nodes = subgraph.get("nodes", []) if isinstance(subgraph, dict) else []
    retrieved_docs = set()
    for node in nodes:
        if hasattr(node, "model_dump"):
            node = node.model_dump()
        name = (node.get("name", "") if isinstance(node, dict) else str(node))
        for doc_key, doc_name in DOC_NAMES.items():
            if doc_name in name:
                retrieved_docs.add(doc_key)

    return {
        "id": case["id"],
        "answer_snippet": answer_text[:300],
        "claimRecall": claim_recall,
        "evidenceCoverage": evidence_coverage,
        "claimHits": claim_hits,
        "evidenceHits": evidence_hits,
        "missingClaims": [c for c in claims if c.lower() not in [h.lower() for h in claim_hits]],
        "missingEvidence": [e for e in evidence if e.lower() not in [h.lower() for h in evidence_hits]],
        "retrievedDocs": list(retrieved_docs),
        "nodesRetrieved": len(nodes),
        "strategy": r.get("strategy_used"),
        "reasoning_trace": r.get("reasoning_trace", []),
    }


def main() -> int:
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        chunks = json.load(f)
    with open(GOLD_FILE, encoding="utf-8") as f:
        gold = json.load(f)

    cases = gold.get("cases", [])
    print(f"Memless Phase 0 Evaluation")
    print(f"  Chunks to load: {len(chunks)}")
    print(f"  Cases to run: {len(cases)}")
    print()

    wal_path = str(HERE / "eval.wal")
    if os.path.exists(wal_path):
        os.remove(wal_path)

    db = MemlessDB(wal_path)
    print("Loading chunks into Memless...")
    t0 = time.time()
    loaded = load_chunks(db, chunks)
    load_time = time.time() - t0
    stats = db.stats()
    print(f"  Loaded {loaded} chunks in {load_time:.2f}s")
    print(f"  DB stats: {stats}")
    print()

    print("Running questions...")
    results = []
    for case in cases:
        question = case["question"]
        print(f"  [{case['id']}] {question[:80]}...")
        t0 = time.time()
        result = db.ask(question)
        elapsed = time.time() - t0
        scored = score_case(result, case)
        scored["latencyMs"] = round(elapsed * 1000, 3)
        results.append(scored)
        print(
            f"    claim={scored['claimRecall']:.2f} "
            f"evidence={scored['evidenceCoverage']:.2f} "
            f"nodes={scored['nodesRetrieved']} "
            f"latency={scored['latencyMs']:.1f}ms"
        )

    print()
    print("=" * 80)
    print("AGGREGATE RESULTS")
    print("=" * 80)

    scored_results = [r for r in results if r["evidenceCoverage"] is not None]
    n = len(scored_results)
    avg_claim = sum(r["claimRecall"] for r in scored_results) / n if n else 0
    avg_evidence = sum(r["evidenceCoverage"] for r in scored_results) / n if n else 0
    avg_latency = sum(r["latencyMs"] for r in results) / len(results) if results else 0

    cross_cases = [r for r in results if any(
        c.get("id") == r["id"] and c.get("requiresBothDocs")
        for c in cases
    )]
    single_cases = [r for r in results if r not in cross_cases]

    cross_avg_evidence = (
        sum(r["evidenceCoverage"] for r in cross_cases if r["evidenceCoverage"] is not None)
        / len([r for r in cross_cases if r["evidenceCoverage"] is not None])
        if cross_cases
        else 0
    )
    single_avg_evidence = (
        sum(r["evidenceCoverage"] for r in single_cases if r["evidenceCoverage"] is not None)
        / len([r for r in single_cases if r["evidenceCoverage"] is not None])
        if single_cases
        else 0
    )

    print(f"Total cases: {len(results)}")
    print(f"Average claim recall:    {avg_claim:.3f}")
    print(f"Average evidence coverage: {avg_evidence:.3f}")
    print(f"Average latency:         {avg_latency:.1f} ms")
    print()
    print(f"Cross-guideline cases ({len(cross_cases)}): evidence={cross_avg_evidence:.3f}")
    print(f"Single-doc cases ({len(single_cases)}):      evidence={single_avg_evidence:.3f}")
    print()
    print("Our PubMedBERT+Atlas baseline (WS5):")
    print("  Retrieval: recall=1.000 precision=0.740 MRR=1.000")
    print("  Answer:    claimRecall=1.000 evidenceCoverage=0.917 citationPrecision=0.763")
    print()

    print(f"{'case':<28} {'claim':>6} {'evid':>6} {'nodes':>5} {'lat(ms)':>8} {'docs retrieved'}")
    print("-" * 90)
    for r in results:
        def fmt(v):
            return "  -  " if v is None else f"{v:>5.2f}"
        docs_str = ",".join(DOC_NAMES.get(d, d[:8]) for d in r["retrievedDocs"]) or "none"
        print(
            f"{r['id']:<28} {fmt(r['claimRecall'])} {fmt(r['evidenceCoverage'])} "
            f"{r['nodesRetrieved']:>5} {r['latencyMs']:>8.1f} {docs_str}"
        )

    report = {
        "metrics": {
            "claimRecall": avg_claim,
            "evidenceCoverage": avg_evidence,
            "avgLatencyMs": avg_latency,
            "crossGuidelineEvidence": cross_avg_evidence,
            "singleDocEvidence": single_avg_evidence,
        },
        "results": results,
        "chunksLoaded": loaded,
        "dbStats": stats,
        "loadTimeSec": round(load_time, 2),
    }
    out_path = HERE / "eval_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nFull report saved to {out_path}")

    if os.path.exists(wal_path):
        os.remove(wal_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
