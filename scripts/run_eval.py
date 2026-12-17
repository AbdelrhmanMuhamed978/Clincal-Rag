"""Run retrieval evaluation against the live API."""
import asyncio
import httpx

API_BASE = "http://localhost:8000/api/v1"
WORKSPACE_ID = "2233ebf77b2a4830bb89f09a3f85cb9e"
TOKEN = "test-token"

# Test cases with expected phrases that should appear in retrieved chunks
CASES = [
    {
        "id": "ldl-target",
        "query": "What LDL-C target should be achieved in very high risk patients?",
        "expectedPhrases": ["55 mg/dL", "1.4 mmol/L", "50% reduction", "very high risk"],
    },
    {
        "id": "statin-therapy",
        "query": "What is the recommended first-line lipid-lowering therapy?",
        "expectedPhrases": ["statin", "high-intensity", "LDL-C"],
    },
    {
        "id": "pcsK9-inhibitor",
        "query": "When should PCSK9 inhibitors be added to therapy?",
        "expectedPhrases": ["PCSK9", "ezetimibe", "maximally tolerated statin"],
    },
    {
        "id": "cv-risk",
        "query": "How is cardiovascular risk categorized?",
        "expectedPhrases": ["very high risk", "high risk", "moderate risk", "SCORE2"],
    },
    {
        "id": "bempedoic-acid",
        "query": "What is bempedoic acid and when is it used?",
        "expectedPhrases": ["bempedoic acid", "ATP citrate lyase", "statin-intolerant"],
    },
]

async def main():
    async with httpx.AsyncClient(timeout=60.0, verify=False) as client:
        response = await client.post(
            f"{API_BASE}/workspaces/{WORKSPACE_ID}/eval/retrieval",
            headers={"Authorization": f"Bearer {TOKEN}"},
            json={"cases": CASES, "k": 10},
        )
        
        if response.status_code != 200:
            print(f"Error: {response.status_code}")
            print(response.text)
            return
        
        result = response.json()
        
        print("\n" + "="*80)
        print("RETRIEVAL EVALUATION RESULTS")
        print("="*80)
        print(f"\nTotal cases: {result['cases']}")
        print(f"Scored cases: {result['scoredCases']}")
        print(f"Failed cases: {result['failedCases']}")
        print(f"Total latency: {result['latencyMs']}ms")
        
        print("\n" + "-"*80)
        print("AGGREGATE METRICS")
        print("-"*80)
        metrics = result['metrics']
        print(f"Recall@10:        {metrics['recall']:.4f}")
        print(f"Precision@10:     {metrics['precision']:.4f}")
        print(f"MRR:              {metrics['reciprocalRank']:.4f}")
        print(f"Hit Rate:         {metrics['hitRate']:.4f}")
        print(f"Micro Precision:  {metrics['microPrecision']:.4f}")
        
        print("\n" + "-"*80)
        print("PER-CASE RESULTS")
        print("-"*80)
        for case in result['results']:
            print(f"\nCase: {case['id']}")
            print(f"  Query: {case['query']}")
            print(f"  Retrieved: {case['retrieved']} chunks")
            print(f"  Relevant: {case['relevantRetrieved']}")
            print(f"  Recall: {case['recall']:.4f}")
            print(f"  Precision: {case['precision']:.4f}")
            print(f"  RR: {case['reciprocalRank']:.4f}")
            print(f"  Latency: {case['latencyMs']}ms")
            if case.get('matchedPhrases'):
                print(f"  Matched phrases: {', '.join(case['matchedPhrases'])}")
            if case.get('missingPhrases'):
                print(f"  Missing phrases: {', '.join(case['missingPhrases'])}")
            if case.get('error'):
                print(f"  ERROR: {case['error']}")

if __name__ == "__main__":
    asyncio.run(main())
