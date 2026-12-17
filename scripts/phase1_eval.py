"""Phase 1 Evaluation: Measure improvement after pipeline enhancements.

This script evaluates the new pipeline with:
- Context headers in embeddings
- Chunk overlap (50 tokens)
- Cross-page sentence merging
- Query expansion

Run this in Google Colab with GPU runtime.
"""
import json
import time
import numpy as np
from typing import List, Dict, Any
from pathlib import Path

# Install dependencies
!pip install -q sentence-transformers torch

from sentence_transformers import SentenceTransformer


def load_chunks(path: str) -> List[Dict[str, Any]]:
    """Load chunks from JSON export."""
    with open(path) as f:
        chunks = json.load(f)
    print(f"Loaded {len(chunks)} chunks")
    
    # Stats
    with_header = sum(1 for c in chunks if c.get('context_header'))
    print(f"  With context header: {with_header}")
    
    return chunks


def embed_chunks(chunks: List[Dict[str, Any]], model_name: str = "pritamdeka/S-PubMedBert-MS-MARCO") -> tuple:
    """Embed chunks with PubMedBERT, including context headers."""
    print(f"\nLoading model: {model_name}")
    model = SentenceTransformer(model_name)
    
    # Build embedding texts (context header + text)
    texts = []
    for chunk in chunks:
        header = chunk.get('context_header', '')
        text = chunk.get('text', '')
        if header:
            embedding_text = f"{header}\n{text}"
        else:
            embedding_text = text
        texts.append(embedding_text)
    
    print(f"Embedding {len(texts)} chunks...")
    start = time.time()
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=32)
    elapsed = time.time() - start
    print(f"  Embedded in {elapsed:.1f}s ({len(texts)/elapsed:.0f} chunks/s)")
    
    return model, embeddings


# Evaluation queries (clinical questions)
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


def evaluate_retrieval(
    model: SentenceTransformer,
    chunk_embeddings: np.ndarray,
    chunks: List[Dict[str, Any]],
    queries: List[Dict[str, Any]],
    top_k: int = 5,
) -> Dict[str, Any]:
    """Evaluate retrieval quality."""
    print(f"\nEvaluating {len(queries)} queries...")
    
    results = []
    total_coverage = 0.0
    total_claim_recall = 0.0
    
    for i, query_data in enumerate(queries):
        query = query_data["query"]
        expected = query_data["expected_keywords"]
        
        # Embed query
        query_emb = model.encode([query])[0]
        
        # Compute similarities
        similarities = np.dot(chunk_embeddings, query_emb)
        
        # Get top-k chunks
        top_indices = np.argsort(similarities)[::-1][:top_k]
        top_chunks = [chunks[idx] for idx in top_indices]
        top_scores = [similarities[idx] for idx in top_indices]
        
        # Check evidence coverage
        retrieved_text = " ".join(c["text"].lower() for c in top_chunks)
        covered = sum(1 for kw in expected if kw.lower() in retrieved_text)
        coverage = covered / len(expected) if expected else 0.0
        
        # Check claim recall (are expected keywords in top-3?)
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
            "top_chunk_preview": top_chunks[0]["text"][:100],
        })
        
        print(f"  [{i+1}/{len(queries)}] Coverage: {coverage:.3f}, Claim recall: {claim_recall:.3f}")
    
    avg_coverage = total_coverage / len(queries)
    avg_claim_recall = total_claim_recall / len(queries)
    
    return {
        "avg_coverage": avg_coverage,
        "avg_claim_recall": avg_claim_recall,
        "results": results,
    }


def main():
    """Run Phase 1 evaluation."""
    print("="*60)
    print("Phase 1 Evaluation: Pipeline Enhancements")
    print("="*60)
    
    # Load chunks
    chunks = load_chunks("/content/chunks_export.json")
    
    # Embed chunks
    model, embeddings = embed_chunks(chunks)
    
    # Evaluate
    eval_results = evaluate_retrieval(model, embeddings, chunks, EVAL_QUERIES)
    
    # Print summary
    print("\n" + "="*60)
    print("Results:")
    print("="*60)
    print(f"Average evidence coverage: {eval_results['avg_coverage']:.3f}")
    print(f"Average claim recall: {eval_results['avg_claim_recall']:.3f}")
    
    # Compare with baseline
    baseline_coverage = 0.917
    baseline_claim_recall = 0.950
    
    print("\nComparison with Phase 0.5 baseline:")
    print(f"  Coverage: {baseline_coverage:.3f} → {eval_results['avg_coverage']:.3f} ({eval_results['avg_coverage'] - baseline_coverage:+.3f})")
    print(f"  Claim recall: {baseline_claim_recall:.3f} → {eval_results['avg_claim_recall']:.3f} ({eval_results['avg_claim_recall'] - baseline_claim_recall:+.3f})")
    
    # Save results
    with open("/content/phase1_eval_results.json", "w") as f:
        json.dump({
            "avg_coverage": eval_results["avg_coverage"],
            "avg_claim_recall": eval_results["avg_claim_recall"],
            "baseline_coverage": baseline_coverage,
            "baseline_claim_recall": baseline_claim_recall,
            "results": eval_results["results"],
        }, f, indent=2)
    
    print("\nResults saved to /content/phase1_eval_results.json")


if __name__ == "__main__":
    main()
