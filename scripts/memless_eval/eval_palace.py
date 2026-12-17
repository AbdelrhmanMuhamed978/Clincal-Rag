"""Phase 0b: Evaluate RustMemoryPalace directly (bypassing graph extraction).

This tests the retrieval engine in isolation — no entity extraction,
no graph expansion, just pure multi-hop text retrieval.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from memless._core import RustMemoryPalace

HERE = Path(__file__).resolve().parent
CHUNKS_FILE = HERE / "chunks_export.json"
GOLD_FILE = HERE / "cross_guideline_gold.json"

DOC_NAMES = {
    "dbde1c163bea44c2ac9f0d2d85876415": "CID2010",
    "7cc6cf013e204ac599a6391193b116cc": "ESC-Dyslip",
}


def main() -> int:
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        chunks = json.load(f)
    with open(GOLD_FILE, encoding="utf-8") as f:
        gold = json.load(f)

    cases = gold.get("cases", [])
    print(f"RustMemoryPalace Evaluation (no graph extraction)")
    print(f"  Chunks: {len(chunks)}, Cases: {len(cases)}")
    print()

    palace = RustMemoryPalace()
    chunk_map: dict[int, dict] = {}
    t0 = time.time()
    idx = 0
    for chunk in chunks:
        text = (chunk.get("text") or "")[:2000]
        if not text.strip():
            continue
        doc_id = chunk["documentId"]
        doc_name = DOC_NAMES.get(doc_id, "unknown")
        palace.add_locus(
            f"{doc_name}_{idx}", text, float(idx), False,
            session_id=0 if "dbde" in doc_id else 1,
        )
        chunk_map[idx] = {**chunk, "doc_name": doc_name}
        idx += 1
    palace.build_entity_bridges()
    load_time = time.time() - t0
    print(f"Loaded {idx} chunks in {load_time:.2f}s")
    print()

    results = []
    for case in cases:
        question = case["question"]
        evidence = case.get("evidence") or []
        claims = case.get("claims") or []

        t0 = time.time()
        hits = palace.query(
            question, top_k=10,
            enable_spreading=True, temporal_bias=False, max_per_session=5,
        )
        elapsed_ms = (time.time() - t0) * 1000

        retrieved_text = " ".join(
            chunk_map.get(int(doc_id), {}).get("text", "")
            for doc_id, score in hits
        )
        docs_found = set()
        for doc_id, score in hits:
            info = chunk_map.get(int(doc_id))
            if info:
                docs_found.add(info["doc_name"])

        evidence_hits = [e for e in evidence if e.lower() in retrieved_text.lower()]
        claim_hits = [c for c in claims if c.lower() in retrieved_text.lower()]
        evidence_coverage = len(evidence_hits) / len(evidence) if evidence else None
        claim_recall = len(claim_hits) / len(claims) if claims else None

        results.append({
            "id": case["id"],
            "requiresBothDocs": case.get("requiresBothDocs", False),
            "claimRecall": claim_recall,
            "evidenceCoverage": evidence_coverage,
            "evidenceHits": evidence_hits,
            "missingEvidence": [e for e in evidence if e.lower() not in [h.lower() for h in evidence_hits]],
            "docsRetrieved": sorted(docs_found),
            "nodesRetrieved": len(hits),
            "latencyMs": round(elapsed_ms, 3),
            "topScores": [(int(d), round(s, 4)) for d, s in hits[:5]],
        })

    print(f"{'case':<28} {'claim':>6} {'evid':>6} {'nodes':>5} {'lat':>7} {'docs':>12}")
    print("-" * 75)
    for r in results:
        def fmt(v):
            return "  -  " if v is None else f"{v:>5.2f}"
        docs_str = ",".join(r["docsRetrieved"]) or "none"
        print(
            f"{r['id']:<28} {fmt(r['claimRecall'])} {fmt(r['evidenceCoverage'])} "
            f"{r['nodesRetrieved']:>5} {r['latencyMs']:>6.1f}ms {docs_str:>12}"
        )

    scored = [r for r in results if r["evidenceCoverage"] is not None]
    n = len(scored)
    avg_claim = sum(r["claimRecall"] for r in scored) / n if n else 0
    avg_evidence = sum(r["evidenceCoverage"] for r in scored) / n if n else 0
    avg_latency = sum(r["latencyMs"] for r in results) / len(results) if results else 0

    cross = [r for r in results if r["requiresBothDocs"]]
    single = [r for r in results if not r["requiresBothDocs"]]
    cross_ev = sum(r["evidenceCoverage"] for r in cross if r["evidenceCoverage"]) / max(len([r for r in cross if r["evidenceCoverage"]]), 1)
    single_ev = sum(r["evidenceCoverage"] for r in single if r["evidenceCoverage"]) / max(len([r for r in single if r["evidenceCoverage"]]), 1)

    cross_both = sum(1 for r in cross if len(r["docsRetrieved"]) >= 2)
    cross_total = len(cross)

    print()
    print("=" * 75)
    print("AGGREGATE")
    print(f"  Claim recall:      {avg_claim:.3f}")
    print(f"  Evidence coverage: {avg_evidence:.3f}")
    print(f"  Avg latency:       {avg_latency:.2f} ms")
    print(f"  Cross-guideline:   {cross_ev:.3f} ({cross_both}/{cross_total} retrieved from both docs)")
    print(f"  Single-doc:        {single_ev:.3f}")
    print()
    print("Our PubMedBERT+Atlas baseline (WS5):")
    print("  Retrieval: recall=1.000 precision=0.740 MRR=1.000")
    print("  Answer:    claimRecall=1.000 evidenceCoverage=0.917 citationPrecision=0.763")
    print()

    report = {
        "mode": "RustMemoryPalace (no graph extraction)",
        "metrics": {
            "claimRecall": avg_claim,
            "evidenceCoverage": avg_evidence,
            "avgLatencyMs": avg_latency,
            "crossGuidelineEvidence": cross_ev,
            "singleDocEvidence": single_ev,
            "crossGuidelineBothDocsRetrieved": f"{cross_both}/{cross_total}",
        },
        "results": results,
        "chunksLoaded": idx,
        "loadTimeSec": round(load_time, 2),
    }
    out_path = HERE / "eval_report_palace.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Report saved to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
