"""Retrieval evaluation: recall, precision, MRR and nDCG for a gold set.

The gold set is a list of cases.  A case marks relevant evidence either by
chunk id (exact, best) or by required phrases ("meropenem", "CT scan").  Phrase
cases measure phrase recall: the fraction of required clinical concepts that
appear in at least one retrieved chunk.  Precision always measures the share
of retrieved chunks that carry any expected evidence.
"""
from __future__ import annotations

import math
import re
import time
from typing import Any, Protocol

TOKEN_RE = re.compile(r"[\W_]+")


def _normalize(text: Any) -> str:
    return TOKEN_RE.sub(" ", str(text or "").lower()).strip()


def _ids(case: dict[str, Any]) -> set[str]:
    return {str(value) for value in case.get("expectedChunkIds") or []}


def _phrases(case: dict[str, Any]) -> list[str]:
    return [
        phrase
        for phrase in (
            _normalize(value) for value in case.get("expectedPhrases") or []
        )
        if phrase
    ]


def _pages(case: dict[str, Any]) -> set[int]:
    out: set[int] = set()
    for value in case.get("expectedPages") or []:
        try:
            out.add(int(value))
        except (TypeError, ValueError):
            continue
    return out


def is_relevant(chunk: dict[str, Any], case: dict[str, Any]) -> bool:
    chunk_id = str(chunk.get("chunk_id") or chunk.get("chunkId") or "")
    if _ids(case) and chunk_id in _ids(case):
        return True
    text = _normalize(chunk.get("text"))
    if any(phrase in text for phrase in _phrases(case)):
        return True
    document_id = case.get("documentId")
    page_set = _pages(case)
    if page_set:
        page = str(chunk.get("page") or "")
        try:
            on_page = int(page) in page_set
        except ValueError:
            on_page = False
        if on_page and (not document_id or chunk.get("documentId") == document_id):
            return True
    return False


def precision_at_k(relevance: list[bool], k: int) -> float:
    top = relevance[:k]
    return sum(top) / len(top) if top else 0.0


def recall_at_k(relevance: list[bool], relevant_total: int, k: int) -> float:
    if relevant_total <= 0:
        return 0.0
    found = sum(1 for value in relevance[:k] if value)
    return min(1.0, found / relevant_total)


def reciprocal_rank(relevance: list[bool]) -> float:
    for index, value in enumerate(relevance, 1):
        if value:
            return 1.0 / index
    return 0.0


def ndcg_at_k(relevance: list[bool], ideal_total: int, k: int) -> float:
    dcg = sum(
        1.0 / math.log2(index + 1)
        for index, value in enumerate(relevance[:k], 1)
        if value
    )
    ideal = sum(
        1.0 / math.log2(index + 1)
        for index in range(1, min(ideal_total, k) + 1)
    )
    return dcg / ideal if ideal else 0.0


def score_case(
    case: dict[str, Any], chunks: list[dict[str, Any]], k: int
) -> dict[str, Any]:
    top = chunks[:k]
    relevance = [is_relevant(chunk, case) for chunk in top]
    phrase_list = _phrases(case)
    joined = " ".join(_normalize(chunk.get("text")) for chunk in top)
    matched_phrases = [phrase for phrase in phrase_list if phrase in joined]
    expected_ids = _ids(case)
    if phrase_list:
        recall = len(matched_phrases) / len(phrase_list)
    elif expected_ids:
        recall = recall_at_k(relevance, len(expected_ids), k)
    else:
        recall = 0.0
    metrics = {
        "id": case.get("id"),
        "query": case.get("query"),
        "retrieved": len(top),
        "relevantRetrieved": sum(relevance),
        "recall": round(recall, 4),
        "precision": round(precision_at_k(relevance, k), 4),
        "reciprocalRank": round(reciprocal_rank(relevance), 4),
        "matchedPhrases": matched_phrases,
        "missingPhrases": [p for p in phrase_list if p not in matched_phrases],
        "chunkIds": [
            str(chunk.get("chunk_id") or chunk.get("chunkId") or "") for chunk in top
        ],
    }
    if expected_ids:
        metrics["ndcg"] = round(ndcg_at_k(relevance, len(expected_ids), k), 4)
    return metrics


class Retriever(Protocol):
    async def retrieve(self, query: str) -> dict[str, Any]: ...


async def evaluate_retrieval(
    retriever: Retriever, cases: list[dict[str, Any]], *, k: int = 10
) -> dict[str, Any]:
    started = time.perf_counter()
    per_case: list[dict[str, Any]] = []
    for case in cases:
        query = str(case.get("query") or "").strip()
        if not query:
            continue
        case_started = time.perf_counter()
        try:
            result = await retriever.retrieve(query)
            chunks = result.get("chunks") or []
            scored = score_case(case, chunks, k)
            scored["error"] = None
        except Exception as exc:  # retrieval failures are data, not crashes
            scored = {
                "id": case.get("id"),
                "query": query,
                "retrieved": 0,
                "relevantRetrieved": 0,
                "recall": 0.0,
                "precision": 0.0,
                "reciprocalRank": 0.0,
                "error": str(exc)[:300],
            }
        scored["latencyMs"] = round((time.perf_counter() - case_started) * 1000)
        per_case.append(scored)

    scored_cases = [item for item in per_case if not item.get("error")]
    count = len(scored_cases) or 1
    metrics = {
        key: round(sum(float(item.get(key) or 0) for item in scored_cases) / count, 4)
        for key in ("recall", "precision", "reciprocalRank")
    }
    total_retrieved = sum(int(item.get("retrieved") or 0) for item in scored_cases)
    total_relevant = sum(
        int(item.get("relevantRetrieved") or 0) for item in scored_cases
    )
    return {
        "k": k,
        "cases": len(per_case),
        "scoredCases": len(scored_cases),
        "failedCases": len(per_case) - len(scored_cases),
        "metrics": {
            **metrics,
            "hitRate": round(
                sum(1 for item in scored_cases if item.get("relevantRetrieved"))
                / count,
                4,
            ),
            "microPrecision": round(
                total_relevant / total_retrieved if total_retrieved else 0.0, 4
            ),
        },
        "latencyMs": round((time.perf_counter() - started) * 1000),
        "results": per_case,
    }