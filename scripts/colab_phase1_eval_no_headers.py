"""
Phase 1 Evaluation - WITHOUT context headers (test if headers are the problem)

INSTRUCTIONS:
1. Upload chunks_export.json to Colab
2. Copy this script into a Colab cell
3. Run the cell
"""

!pip install -q sentence-transformers torch numpy

import json
import time
import numpy as np
from sentence_transformers import SentenceTransformer

print("="*60)
print("Phase 1 Evaluation - WITHOUT Context Headers")
print("="*60)

# Load chunks
print("\nLoading chunks...")
with open('chunks_export.json') as f:
    chunks = json.load(f)
print(f"Loaded {len(chunks)} chunks")

# Load model
print("\nLoading PubMedBERT model...")
model = SentenceTransformer('pritamdeka/S-PubMedBert-MS-MARCO')

# Embed chunks WITHOUT context headers (just the text)
print("\nEmbedding chunks (text only, no headers)...")
texts = [chunk.get('text', '') for chunk in chunks]

start = time.time()
embeddings = model.encode(texts, show_progress_bar=True, batch_size=32)
elapsed = time.time() - start
print(f"Embedded {len(texts)} chunks in {elapsed:.1f}s")

# Evaluation queries
EVAL_QUERIES = [
    {"query": "What is the recommended first-line vasopressor for septic shock?", "expected_keywords": ["norepinephrine", "first-line", "vasopressor"]},
    {"query": "What is the initial fluid resuscitation volume for sepsis?", "expected_keywords": ["30 mL/kg", "crystalloid", "fluid"]},
    {"query": "When should corticosteroids be used in septic shock?", "expected_keywords": ["hydrocortisone", "vasopressor", "refractory"]},
    {"query": "What is the target MAP for vasopressor therapy in sepsis?", "expected_keywords": ["65 mmHg", "MAP", "target"]},
    {"query": "What antibiotics are recommended for severe community-acquired pneumonia?", "expected_keywords": ["beta-lactam", "macrolide", "pneumonia"]},
    {"query": "What is the recommended tidal volume for ARDS?", "expected_keywords": ["6 mL/kg", "tidal volume", "ARDS"]},
    {"query": "When is prone positioning recommended for ARDS?", "expected_keywords": ["prone", "ARDS", "hypoxemia"]},
    {"query": "What is the platelet transfusion threshold for critically ill patients?", "expected_keywords": ["10,000", "platelet", "transfusion"]},
    {"query": "What is the recommended INR target for warfarin therapy?", "expected_keywords": ["2.0", "3.0", "INR"]},
    {"query": "What are the criteria for renal replacement therapy in AKI?", "expected_keywords": ["RRT", "AKI", "indication"]},
]

# Evaluate
print(f"\nEvaluating {len(EVAL_QUERIES)} queries...")
results = []
total_coverage = 0.0
total_claim_recall = 0.0

for i, query_data in enumerate(EVAL_QUERIES):
    query = query_data["query"]
    expected = query_data["expected_keywords"]
    
    query_emb = model.encode([query])[0]
    similarities = np.dot(embeddings, query_emb)
    
    top_indices = np.argsort(similarities)[::-1][:5]
    top_chunks = [chunks[idx] for idx in top_indices]
    
    retrieved_text = " ".join(c["text"].lower() for c in top_chunks)
    covered = sum(1 for kw in expected if kw.lower() in retrieved_text)
    coverage = covered / len(expected) if expected else 0.0
    
    top3_text = " ".join(c["text"].lower() for c in top_chunks[:3])
    claims_covered = sum(1 for kw in expected if kw.lower() in top3_text)
    claim_recall = claims_covered / len(expected) if expected else 0.0
    
    total_coverage += coverage
    total_claim_recall += claim_recall
    
    results.append({"query": query, "coverage": coverage, "claim_recall": claim_recall})
    print(f"  [{i+1}/{len(EVAL_QUERIES)}] Coverage: {coverage:.3f}, Claim recall: {claim_recall:.3f}")

avg_coverage = total_coverage / len(EVAL_QUERIES)
avg_claim_recall = total_claim_recall / len(EVAL_QUERIES)

print("\n" + "="*60)
print("RESULTS (WITHOUT context headers):")
print("="*60)
print(f"Average evidence coverage: {avg_coverage:.3f}")
print(f"Average claim recall: {avg_claim_recall:.3f}")

baseline_coverage = 0.917
baseline_claim_recall = 0.950
print(f"\nComparison with Phase 0.5 baseline:")
print(f"  Coverage: {baseline_coverage:.3f} → {avg_coverage:.3f} ({avg_coverage - baseline_coverage:+.3f})")
print(f"  Claim recall: {baseline_claim_recall:.3f} → {avg_claim_recall:.3f} ({avg_claim_recall - baseline_claim_recall:+.3f})")

with open('phase1_eval_no_headers.json', 'w') as f:
    json.dump({"avg_coverage": avg_coverage, "avg_claim_recall": avg_claim_recall, "results": results}, f, indent=2)

print("\nResults saved to phase1_eval_no_headers.json")
