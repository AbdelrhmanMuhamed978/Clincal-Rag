"""Answer-level evaluation: claims, citation precision and evidence coverage.

Retrieval metrics say whether the right chunk was retrieved. These metrics say
whether the answer used it: does the answer state the expected claims, do the
cited chunks actually contain the supporting evidence, and did the expected
chunks get cited at all.
"""
from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from typing import Any

Runner = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


def _normalize(text: Any) -> str:
    return re.sub(r"[\W_]+", " ", str(text or "").lower()).strip()


def _contains(haystack: str, needle: str) -> bool:
    value = _normalize(needle)
    return bool(value) and value in haystack


def answer_text(answer: dict[str, Any] | str | None) -> str:
    if isinstance(answer, str):
        return answer
    if not isinstance(answer, dict):
        return ""
    parts = [str(answer.get("bottomLine") or "")]
    parts.extend(
        str(item.get("text") or "")
        for item in answer.get("rationale") or []
        if isinstance(item, dict)
    )
    parts.append(str(answer.get("patientApplication") or ""))
    return "\n".join(part for part in parts if part)


def score_answer(
    case: dict[str, Any],
    *,
    answer: dict[str, Any] | str | None,
    citations: list[dict[str, Any]],
    chunk_texts: dict[str, str],
) -> dict[str, Any]:
    text = _normalize(answer_text(answer))
    claims = [str(value) for value in case.get("claims") or []]
    claim_hits = [claim for claim in claims if _contains(text, claim)]
    missing_claims = [claim for claim in claims if claim not in claim_hits]
    claim_recall = len(claim_hits) / len(claims) if claims else None

    evidence = [str(value) for value in case.get("evidence") or []]
    cited_ids = [
        str(citation.get("chunkId"))
        for citation in citations
        if citation.get("chunkId")
    ]
    cited_text = _normalize(
        " ".join(chunk_texts.get(chunk_id, "") for chunk_id in cited_ids)
    )
    evidence_hits = [phrase for phrase in evidence if _contains(cited_text, phrase)]
    evidence_coverage = len(evidence_hits) / len(evidence) if evidence else None

    supported = [
        chunk_id
        for chunk_id in cited_ids
        if evidence
        and any(_contains(_normalize(chunk_texts.get(chunk_id, "")), phrase) for phrase in evidence)
    ]
    citation_precision = len(supported) / len(cited_ids) if cited_ids and evidence else None

    expected_ids = {str(value) for value in case.get("chunkIds") or []}
    expected_citation_recall = (
        len(expected_ids & set(cited_ids)) / len(expected_ids)
        if expected_ids
        else None
    )

    return {
        "id": case.get("id"),
        "claims": claims,
        "claimHits": claim_hits,
        "missingClaims": missing_claims,
        "claimRecall": claim_recall,
        "evidenceCoverage": evidence_coverage,
        "missingEvidence": [phrase for phrase in evidence if phrase not in evidence_hits],
        "citationPrecision": citation_precision,
        "expectedCitationRecall": expected_citation_recall,
        "citations": cited_ids,
        "answerChars": len(answer_text(answer)),
    }


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


async def evaluate_answers(
    runner: Runner,
    cases: list[dict[str, Any]],
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for case in cases:
        try:
            output = await runner(case)
            results.append(
                score_answer(
                    case,
                    answer=output.get("answer"),
                    citations=output.get("citations") or [],
                    chunk_texts=output.get("chunkTexts") or {},
                )
            )
        except Exception as exc:
            results.append(
                {
                    "id": case.get("id"),
                    "error": str(exc),
                    "claimRecall": None,
                    "evidenceCoverage": None,
                    "citationPrecision": None,
                    "expectedCitationRecall": None,
                }
            )
    scored = [item for item in results if not item.get("error")]
    metrics = {
        "claimRecall": _mean(
            [item["claimRecall"] for item in scored if item.get("claimRecall") is not None]
        ),
        "evidenceCoverage": _mean(
            [
                item["evidenceCoverage"]
                for item in scored
                if item.get("evidenceCoverage") is not None
            ]
        ),
        "citationPrecision": _mean(
            [
                item["citationPrecision"]
                for item in scored
                if item.get("citationPrecision") is not None
            ]
        ),
        "expectedCitationRecall": _mean(
            [
                item["expectedCitationRecall"]
                for item in scored
                if item.get("expectedCitationRecall") is not None
            ]
        ),
    }
    return {
        "cases": len(cases),
        "scoredCases": len(scored),
        "failedCases": len(cases) - len(scored),
        "metrics": metrics,
        "results": results,
    }