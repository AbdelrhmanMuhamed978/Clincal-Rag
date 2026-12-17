"""
Phase 0.5: Memless + Neural Medical Embeddings (Colab Cell)

Paste this into a cell in your Colab notebook:
https://colab.research.google.com/drive/1lWO62XkysLO7N4epENiUHWZPOklU7gIU

This evaluates Memless retrieval with PubMedBERT embeddings against our
cross-guideline gold set (CID 2010 intra-abdominal + ESC Dyslipidemia).
"""

# =============================================================================
# STEP 1: Install memless
# =============================================================================
!pip install -q memless

# =============================================================================
# STEP 2: Import and connect to MongoDB
# =============================================================================
import json
import time
from datetime import datetime, timezone
from pymongo import MongoClient

# Use the same MongoDB connection as your Colab server
MONGODB_URI = "mongodb://root:change-me@mongo:27017/?authSource=admin"  # Adjust if your Colab uses a different URI
WORKSPACE_ID = "2233ebf77b2a4830bb89f09a3f85cb9e"

client = MongoClient(MONGODB_URI)
db = client.clinical_rag

# =============================================================================
# STEP 3: Load chunks from MongoDB
# =============================================================================
print("Loading chunks from MongoDB...")
chunks = list(db.chunks.find({"workspaceId": WORKSPACE_ID}))
print(f"Loaded {len(chunks)} chunks")

DOC_NAMES = {
    "dbde1c163bea44c2ac9f0d2d85876415": "CID2010",
    "7cc6cf013e204ac599a6391193b116cc": "ESC-Dyslip",
}
DOC_DATES = {
    "dbde1c163bea44c2ac9f0d2d85876415": datetime(2010, 1, 15, tzinfo=timezone.utc),
    "7cc6cf013e204ac599a6391193b116cc": datetime(2025, 1, 1, tzinfo=timezone.utc),
}

# =============================================================================
# STEP 4: Cross-guideline gold set
# =============================================================================
cases = [
    {
        "id": "cross-statin-periop",
        "question": "How should statin therapy be managed perioperatively in a patient on chronic lipid-lowering therapy who now requires emergency abdominal surgery for complicated intra-abdominal infection?",
        "claims": ["statin", "perioperative", "surgery"],
        "evidence": ["statin", "lipid", "surgery", "perioperative"],
        "requiresBothDocs": True,
    },
    {
        "id": "cross-sepsis-lipid",
        "question": "What is the effect of severe intra-abdominal sepsis on lipid metabolism and should lipid-lowering therapy be adjusted during acute infection?",
        "claims": ["sepsis", "lipid metabolism"],
        "evidence": ["sepsis", "lipid", "inflammation", "infection"],
        "requiresBothDocs": True,
    },
    {
        "id": "cross-critical-illness-lipid",
        "question": "Should lipid-lowering therapy be continued or withheld in a critically ill patient with septic shock secondary to intra-abdominal infection?",
        "claims": ["critical illness", "lipid-lowering"],
        "evidence": ["critical", "shock", "lipid", "therapy"],
        "requiresBothDocs": True,
    },
    {
        "id": "cross-cvr-post-sepsis",
        "question": "What is the long-term cardiovascular risk for a patient who survives severe intra-abdominal sepsis and how should dyslipidemia be managed post-recovery?",
        "claims": ["cardiovascular risk", "post-sepsis"],
        "evidence": ["cardiovascular", "risk", "sepsis", "dyslipidemia"],
        "requiresBothDocs": True,
    },
    {
        "id": "cross-inflammation-ldl",
        "question": "How does chronic inflammation from recurrent intra-abdominal infections affect LDL cholesterol targets and cardiovascular risk stratification?",
        "claims": ["inflammation", "LDL"],
        "evidence": ["inflammation", "LDL", "cholesterol", "risk"],
        "requiresBothDocs": True,
    },
    {
        "id": "cross-antibiotic-statins",
        "question": "Are there drug interactions between the empiric antibiotics recommended for complicated intra-abdominal infection and statin therapy for dyslipidemia?",
        "claims": ["antibiotics", "statin", "interaction"],
        "evidence": ["antibiotic", "statin", "interaction", "piperacillin", "carbapenem"],
        "requiresBothDocs": True,
    },
    {
        "id": "cross-fluid-critical",
        "question": "What fluid resuscitation strategy is recommended for septic shock from intra-abdominal infection, and does dyslipidemia affect fluid management?",
        "claims": ["fluid resuscitation", "septic shock"],
        "evidence": ["fluid", "crystalloid", "shock", "resuscitation"],
        "requiresBothDocs": False,
    },
    {
        "id": "cross-source-control-cvr",
        "question": "After source control for intra-abdominal infection, what cardiovascular monitoring is needed in a patient with known dyslipidemia?",
        "claims": ["source control", "cardiovascular"],
        "evidence": ["source control", "cardiovascular", "monitoring", "lipid"],
        "requiresBothDocs": True,
    },
    {
        "id": "single-cid-empiric",
        "question": "What empiric antimicrobial therapy is recommended for health care-associated complicated intra-abdominal infection?",
        "claims": ["empiric", "piperacillin"],
        "evidence": ["piperacillin tazobactam", "cefepime", "carbapenem"],
        "requiresBothDocs": False,
    },
    {
        "id": "single-esc-ldl-target",
        "question": "What is the LDL cholesterol target for very high-risk patients according to ESC guidelines?",
        "claims": ["LDL", "target"],
        "evidence": ["LDL", "target", "very high-risk", "mmol"],
        "requiresBothDocs": False,
    },
]

# =============================================================================
# STEP 5: Load embedding model (PubMedBERT — same as our production pipeline)
# =============================================================================
from sentence_transformers import SentenceTransformer

print("Loading PubMedBERT embedding model...")
embedder = SentenceTransformer("pritamdeka/S-PubMedBert-MS-MARCO")
print(f"Model loaded, dim={embedder.get_sentence_embedding_dimension()}")

# =============================================================================
# STEP 6: Load chunks into Memless with neural embeddings
# =============================================================================
from memless import MemlessDB
from memless.providers import OpenAICompatEmbeddingProvider

class LocalEmbedder:
    """Wraps sentence-transformers as an OpenAI-compatible embedder for Memless."""
    def __init__(self, model):
        self.model = model
        self.dim = model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> list[list[float]]:
        embeddings = self.model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        return [e.tolist() for e in embeddings]

print("\nLoading chunks into Memless with PubMedBERT embeddings...")
wal_path = "/tmp/eval_pubmedbert.wal"
import os
if os.path.exists(wal_path):
    os.remove(wal_path)

memless_db = MemlessDB(wal_path, embedder=LocalEmbedder(embedder))

t0 = time.time()
loaded = 0
for chunk in chunks:
    text = chunk.get("text") or ""
    if not text.strip():
        continue
    doc_id = str(chunk["documentId"])
    doc_date = DOC_DATES.get(doc_id)
    doc_name = DOC_NAMES.get(doc_id, "unknown")
    memless_db.remember(f"[{doc_name}] {text[:2000]}", valid_from=doc_date)
    loaded += 1
    if loaded % 50 == 0:
        print(f"  {loaded}/{len(chunks)}...")

load_time = time.time() - t0
stats = memless_db.stats()
print(f"Loaded {loaded} chunks in {load_time:.1f}s")
print(f"DB stats: {stats}")

# =============================================================================
# STEP 7: Run evaluation
# =============================================================================
print(f"\nRunning {len(cases)} questions...")
results = []

for case in cases:
    question = case["question"]
    evidence = case.get("evidence") or []
    claims = case.get("claims") or []

    t0 = time.time()
    result = memless_db.ask(question)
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
    })

    def fmt(v):
        return "  -  " if v is None else f"{v:>5.2f}"
    docs_str = ",".join(docs_found) or "none"
    print(f"  [{case['id'][:24]:<24}] claim={fmt(claim_recall)} evid={fmt(evidence_coverage)} nodes={len(nodes):>3} lat={elapsed_ms:>6.1f}ms docs={docs_str}")

# =============================================================================
# STEP 8: Aggregate results
# =============================================================================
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

print(f"\n{'='*80}")
print("PHASE 0.5 RESULTS — Memless + PubMedBERT Neural Embeddings")
print(f"{'='*80}")
print(f"  Claim recall:        {avg_claim:.3f}")
print(f"  Evidence coverage:   {avg_evidence:.3f}")
print(f"  Avg latency:         {avg_latency:.1f} ms")
print(f"  Cross-guideline:     {cross_ev:.3f} ({cross_both}/{len(cross)} both docs)")
print(f"  Single-doc:          {single_ev:.3f}")
print()
print("Comparison:")
print(f"  {'System':<45} {'claim':>6} {'evid':>6} {'cross':>6}")
print(f"  {'-'*65}")
print(f"  {'Our PubMedBERT+Atlas (WS5 baseline)':<45} {'1.000':>6} {'0.917':>6} {'n/a':>6}")
print(f"  {'Memless hash embeddings (Phase 0)':<45} {'0.600':>6} {'0.668':>6} {'0.729':>6}")
print(f"  {'Memless + PubMedBERT (Phase 0.5)':<45} {avg_claim:>6.3f} {avg_evidence:>6.3f} {cross_ev:>6.3f}")

# Cleanup
if os.path.exists(wal_path):
    os.remove(wal_path)

print(f"\nPhase 0.5 complete.")
