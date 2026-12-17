"""Phase 0.5: Memless + neural medical embeddings.

Wires a local sentence-transformers model into MemlessDB via
OpenAICompatEmbeddingProvider and re-runs the cross-guideline eval.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent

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


class LocalEmbedder:
    """Wraps sentence-transformers as an OpenAI-compatible embedder for Memless."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        print(f"  Loading embedding model: {model_name}...")
        t0 = time.time()
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()
        print(f"  Model loaded in {time.time()-t0:.1f}s, dim={self.dim}")

    def embed(self, texts: list[str]) -> list[list[float]]:
        embeddings = self.model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        return [e.tolist() for e in embeddings]


def run_eval(model_name: str) -> dict:
    from memless import MemlessDB

    print(f"\n{'='*80}")
    print(f"Model: {model_name}")
    print(f"{'='*80}")

    embedder = LocalEmbedder(model_name)

    with open(CHUNKS_FILE, encoding="utf-8") as f:
        chunks = json.load(f)
    with open(GOLD_FILE, encoding="utf-8") as f:
        gold = json.load(f)

    cases = gold.get("cases", [])

    wal_path = str(HERE / f"eval_{model_name.replace('/', '_')}.wal")
    import os
    if os.path.exists(wal_path):
        os.remove(wal_path)

    db = MemlessDB(wal_path, embedder=embedder)

    print(f"\nLoading {len(chunks)} chunks...")
    t0 = time.time()
    loaded = 0
    for chunk in chunks:
        text = chunk.get("text") or ""
        if not text.strip():
            continue
        doc_id = chunk["documentId"]
        doc_date = DOC_DATES.get(doc_id)
        doc_name = DOC_NAMES.get(doc_id, "unknown")
        db.remember(f"[{doc_name}] {text[:2000]}", valid_from=doc_date)
        loaded += 1
        if (loaded) % 50 == 0:
            print(f"  {loaded}/{len(chunks)}...", flush=True)
    load_time = time.time() - t0
    stats = db.stats()
    print(f"  Loaded {loaded} chunks in {load_time:.1f}s")
    print(f"  DB stats: {stats}")

    print(f"\nRunning {len(cases)} questions...")
    results = []
    for case in cases:
        question = case["question"]
        evidence = case.get("evidence") or []
        claims = case.get("claims") or []

        t0 = time.time()
        result = db.ask(question)
        elapsed_ms = (time.time() - t0) * 1000

        r = result.model_dump() if hasattr(result, "model_dump") else result
        answer_text = (r.get("answer") or "").lower()

        evidence_hits = [e for e in evidence if e.lower() in answer_text]
        claim_hits = [c for c in claims if c.lower() in answer_text]
        evidence_coverage = len(evidence_hits) / len(evidence) if evidence else None
        claim_recall = len(claim_hits) / len(claims) if claims else None

        subgraph = r.get("subgraph") or {}
        if hasattr(subgraph, "model_dump"):
            subgraph = subgraph.model_dump()
        nodes = subgraph.get("nodes", []) if isinstance(subgraph, dict) else []

        docs_found = set()
        for node in nodes:
            if hasattr(node, "model_dump"):
                node = node.model_dump()
            name = str(node.get("name", "") if isinstance(node, dict) else node)
            for doc_key, doc_name in DOC_NAMES.items():
                if doc_name in name:
                    docs_found.add(doc_key)

        results.append({
            "id": case["id"],
            "requiresBothDocs": case.get("requiresBothDocs", False),
            "claimRecall": claim_recall,
            "evidenceCoverage": evidence_coverage,
            "evidenceHits": evidence_hits,
            "missingEvidence": [e for e in evidence if e.lower() not in [h.lower() for h in evidence_hits]],
            "docsRetrieved": sorted(docs_found),
            "nodesRetrieved": len(nodes),
            "latencyMs": round(elapsed_ms, 1),
            "strategy": r.get("strategy_used"),
        })

        def fmt(v):
            return "  -  " if v is None else f"{v:>5.2f}"
        docs_str = ",".join(docs_found) or "none"
        print(f"  [{case['id'][:24]:<24}] claim={fmt(claim_recall)} evid={fmt(evidence_coverage)} nodes={len(nodes):>3} lat={elapsed_ms:>6.1f}ms docs={docs_str}")

    scored = [r for r in results if r["evidenceCoverage"] is not None]
    n = len(scored)
    avg_claim = sum(r["claimRecall"] for r in scored) / n if n else 0
    avg_evidence = sum(r["evidenceCoverage"] for r in scored) / n if n else 0
    avg_latency = sum(r["latencyMs"] for r in results) / len(results) if results else 0

    cross = [r for r in results if r["requiresBothDocs"]]
    single = [r for r in results if not r["requiresBothDocs"]]
    cross_n = len([r for r in cross if r["evidenceCoverage"] is not None])
    single_n = len([r for r in single if r["evidenceCoverage"] is not None])
    cross_ev = sum(r["evidenceCoverage"] for r in cross if r["evidenceCoverage"] is not None) / max(cross_n, 1)
    single_ev = sum(r["evidenceCoverage"] for r in single if r["evidenceCoverage"] is not None) / max(single_n, 1)
    cross_both = sum(1 for r in cross if len(r["docsRetrieved"]) >= 2)

    print(f"\n  AGGREGATE ({model_name}):")
    print(f"    Claim recall:      {avg_claim:.3f}")
    print(f"    Evidence coverage: {avg_evidence:.3f}")
    print(f"    Avg latency:       {avg_latency:.1f} ms")
    print(f"    Cross-guideline:   {cross_ev:.3f} ({cross_both}/{len(cross)} both docs)")
    print(f"    Single-doc:        {single_ev:.3f}")

    report = {
        "model": model_name,
        "metrics": {
            "claimRecall": avg_claim,
            "evidenceCoverage": avg_evidence,
            "avgLatencyMs": avg_latency,
            "crossGuidelineEvidence": cross_ev,
            "singleDocEvidence": single_ev,
            "crossBothDocs": f"{cross_both}/{len(cross)}",
        },
        "results": results,
        "chunksLoaded": loaded,
        "dbStats": stats,
        "loadTimeSec": round(load_time, 1),
    }

    if os.path.exists(wal_path):
        os.remove(wal_path)

    return report


def main() -> int:
    models = [
        "pritamdeka/S-PubMedBert-MS-MARCO",
        "BAAI/bge-large-en-v1.5",
    ]

    reports = []
    for model_name in models:
        try:
            report = run_eval(model_name)
            reports.append(report)
        except Exception as e:
            print(f"  ERROR with {model_name}: {e}")
            reports.append({"model": model_name, "error": str(e)})

    print(f"\n{'='*80}")
    print("COMPARISON")
    print(f"{'='*80}")
    print(f"{'Model':<40} {'claim':>6} {'evid':>6} {'cross':>6} {'lat':>8}")
    print("-" * 70)
    for r in reports:
        if "error" in r:
            print(f"{r['model']:<40} ERROR: {r['error']}")
            continue
        m = r["metrics"]
        print(
            f"{r['model']:<40} {m['claimRecall']:>5.3f} {m['evidenceCoverage']:>5.3f} "
            f"{m['crossGuidelineEvidence']:>5.3f} {m['avgLatencyMs']:>7.1f}ms"
        )
    print()
    print("Our PubMedBERT+Atlas baseline (WS5):")
    print("  claimRecall=1.000 evidenceCoverage=0.917")

    out_path = HERE / "eval_report_neural.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(reports, f, indent=2, ensure_ascii=False)
    print(f"\nReport saved to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
