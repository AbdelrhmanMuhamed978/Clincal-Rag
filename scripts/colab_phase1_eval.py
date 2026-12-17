"""
Phase 1 Evaluation - Self-contained Colab script

INSTRUCTIONS:
1. Upload chunks_export.json to Colab (drag and drop or use Files panel)
2. Copy this entire script into a Colab cell
3. Run the cell
4. Results will be printed and saved to phase1_eval_results.json
"""

# Install dependencies
!pip install -q sentence-transformers torch numpy

import json
import time
import numpy as np
from sentence_transformers import SentenceTransformer

print("="*60)
print("Phase 1 Evaluation: Pipeline Enhancements")
print("="*60)

# Load chunks
print("\nLoading chunks...")
with open('chunks_export.json') as f:
    chunks = json.load(f)
print(f"Loaded {len(chunks)} chunks")
with_header = sum(1 for c in chunks if c.get('context_header'))
print(f"  With context header: {with_header}/{len(chunks)}")

# Load model
print("\nLoading PubMedBERT model...")
model = SentenceTransformer('pritamdeka/S-PubMedBert-MS-MARCO')

# Embed chunks with context headers
print("\nEmbedding chunks...")
texts = []
for chunk in chunks:
    header = chunk.get('context_header', '')
    text = chunk.get('text', '')
    if header:
        embedding_text = f"{header}\n{text}"
    else:
        embedding_text = text
    texts.append(embedding_text)

start = time.time()
embeddings = model.encode(texts, show_progress_bar=True, batch_size=32)
elapsed = time.time() - start
print(f"Embedded {len(texts)} chunks in {elapsed:.1f}s ({len(texts)/elapsed:.0f} chunks/s)")

# Evaluation queries
EVAL_QUERIES = [
    {
        "query": "What is the recommended first-line vasopressor for septic shock?",
        "expected_keywords": ["norepinephrine", "first-line", "vasopressor"],
    },
    {
        "query": "What is the initial fluid resuscitation volume for sepsis?",
        "expected_keywords": ["30 mL/kg", "crystalloid", "fluid"],
    },
    {
        "query": "When should corticosteroids be used in septic shock?",
        "expected_keywords": ["hydrocortisone", "vasopressor", "refractory"],
    },
    {
        "query": "What is the target MAP for vasopressor therapy in sepsis?",
        "expected_keywords": ["65 mmHg", "MAP", "target"],
    },
    {
        "query": "What antibiotics are recommended for severe community-acquired pneumonia?",
        "expected_keywords": ["beta-lactam", "macrolide", "pneumonia"],
    },
    {
        "query": "What is the recommended tidal volume for ARDS?",
        "expected_keywords": ["6 mL/kg", "tidal volume", "ARDS"],
    },
    {
        "query": "When is prone positioning recommended for ARDS?",
        "expected_keywords": ["prone", "ARDS", "hypoxemia"],
    },
    {
        "query": "What is the platelet transfusion threshold for critically ill patients?",
        "expected_keywords": ["10,000", "platelet", "transfusion"],
    },
    {
        "query": "What is the recommended INR target for warfarin therapy?",
        "expected_keywords": ["2.0", "3.0", "INR"],
    },
    {
        "query": "What are the criteria for renal replacement therapy in AKI?",
        "expected_keywords": ["RRT", "AKI", "indication"],
    },
]

# Evaluate retrieval
print(f"\nEvaluating {len(EVAL_QUERIES)} queries...")
results = []
total_coverage = 0.0
total_claim_recall = 0.0

for i, query_data in enumerate(EVAL_QUERIES):
    query = query_data["query"]
    expected = query_data["expected_keywords"]
    
    # Embed query
    query_emb = model.encode([query])[0]
    
    # Compute similarities
    similarities = np.dot(embeddings, query_emb)
    
    # Get top-5 chunks
    top_indices = np.argsort(similarities)[::-1][:5]
    top_chunks = [chunks[idx] for idx in top_indices]
    top_scores = [similarities[idx] for idx in top_indices]
    
    # Check evidence coverage
    retrieved_text = " ".join(c["text"].lower() for c in top_chunks)
    covered = sum(1 for kw in expected if kw.lower() in retrieved_text)
    coverage = covered / len(expected) if expected else 0.0
    
    # Check claim recall (top-3)
    top3_text = " ".join(c["text"].lower() for c in top_chunks[:3])
    claims_covered = sum(1 for kw in expected if kw.lower() in top3_text)
    claim_recall = claims_covered / len(expected) if expected else 0.0
    
    total_coverage += coverage
    total_claim_recall += claim_recall
    
    results.append({
        "query": query,
        "coverage": coverage,
        "claim_recall": claim_recall,
        "top_score": float(top_scores[0]),
    })
    
    print(f"  [{i+1}/{len(EVAL_QUERIES)}] Coverage: {coverage:.3f}, Claim recall: {claim_recall:.3f}")

avg_coverage = total_coverage / len(EVAL_QUERIES)
avg_claim_recall = total_claim_recall / len(EVAL_QUERIES)

# Print summary
print("\n" + "="*60)
print("RESULTS:")
print("="*60)
print(f"Average evidence coverage: {avg_coverage:.3f}")
print(f"Average claim recall: {avg_claim_recall:.3f}")

# Compare with baseline
baseline_coverage = 0.917
baseline_claim_recall = 0.950

print("\nComparison with Phase 0.5 baseline:")
print(f"  Coverage: {baseline_coverage:.3f} → {avg_coverage:.3f} ({avg_coverage - baseline_coverage:+.3f})")
print(f"  Claim recall: {baseline_claim_recall:.3f} → {avg_claim_recall:.3f} ({avg_claim_recall - baseline_claim_recall:+.3f})")

# Save results
output = {
    "avg_coverage": avg_coverage,
    "avg_claim_recall": avg_claim_recall,
    "baseline_coverage": baseline_coverage,
    "baseline_claim_recall": baseline_claim_recall,
    "improvement_coverage": avg_coverage - baseline_coverage,
    "improvement_claim_recall": avg_claim_recall - baseline_claim_recall,
    "results": results,
}

with open('phase1_eval_results.json', 'w') as f:
    json.dump(output, f, indent=2)

print("\nResults saved to phase1_eval_results.json")
print("="*60)
