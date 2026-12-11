from __future__ import annotations

import asyncio

from app.rag import answer_evaluation

CASE = {
    "id": "empiric",
    "claims": ["empiric", "antibiotic"],
    "evidence": ["piperacillin", "tazobactam"],
}

ANSWER = {
    "bottomLine": "Empiric antibiotic therapy with piperacillin-tazobactam is preferred.",
    "rationale": [{"text": "Start antibiotics promptly."}],
}

CITATIONS = [
    {"id": "C1", "chunkId": "chunk-a"},
    {"id": "C2", "chunkId": "chunk-b"},
]

TEXTS = {
    "chunk-a": "Piperacillin-tazobactam 4.5 g IV every 6 hours is recommended.",
    "chunk-b": "Source control should be achieved promptly.",
}


def test_score_answer_counts_claims_and_supported_citations():
    result = answer_evaluation.score_answer(
        CASE, answer=ANSWER, citations=CITATIONS, chunk_texts=TEXTS
    )
    assert result["claimRecall"] == 1.0
    assert result["missingClaims"] == []
    assert result["evidenceCoverage"] == 1.0
    assert result["citationPrecision"] == 0.5
    assert result["citations"] == ["chunk-a", "chunk-b"]


def test_score_answer_reports_missing_claims_and_evidence():
    result = answer_evaluation.score_answer(
        CASE,
        answer={"bottomLine": "Use source control.", "rationale": []},
        citations=[CITATIONS[1]],
        chunk_texts=TEXTS,
    )
    assert result["claimRecall"] == 0.0
    assert result["missingClaims"] == ["empiric", "antibiotic"]
    assert result["evidenceCoverage"] == 0.0
    assert result["citationPrecision"] == 0.0


def test_score_answer_handles_no_evidence_definition():
    case = {"id": "x", "claims": ["source control"]}
    result = answer_evaluation.score_answer(
        case, answer={"bottomLine": "Source control."}, citations=[], chunk_texts={}
    )
    assert result["claimRecall"] == 1.0
    assert result["evidenceCoverage"] is None
    assert result["citationPrecision"] is None


def test_evaluate_answers_aggregates_and_records_errors():
    async def runner(case):
        if case["id"] == "broken":
            raise RuntimeError("provider down")
        return {"answer": ANSWER, "citations": CITATIONS, "chunkTexts": TEXTS}

    cases = [CASE, {**CASE, "id": "broken"}]
    report = asyncio.run(answer_evaluation.evaluate_answers(runner, cases))
    assert report["cases"] == 2
    assert report["scoredCases"] == 1
    assert report["failedCases"] == 1
    assert report["metrics"]["claimRecall"] == 1.0
    assert report["metrics"]["citationPrecision"] == 0.5
    assert report["results"][1]["error"] == "provider down"