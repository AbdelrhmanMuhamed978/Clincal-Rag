from __future__ import annotations

from app.services.analysis import _cosine, _mmr_select, _section_cap


def _result(chunk_id: str, score: float, section: str = "A", document: str = "d1"):
    return {
        "chunk_id": chunk_id,
        "document_id": document,
        "section": section,
        "rerank_score": score,
        "text": chunk_id,
    }


def test_section_cap_keeps_highest_scores():
    results = [
        _result("a1", 0.9, "A"),
        _result("a2", 0.8, "A"),
        _result("a3", 0.7, "A"),
        _result("a4", 0.6, "A"),
        _result("b1", 0.5, "B"),
    ]
    kept = _section_cap(results, 2)
    assert [item["chunk_id"] for item in kept] == ["a1", "a2", "b1"]


def test_section_cap_disabled_keeps_everything():
    results = [_result(f"a{index}", 1.0 - index / 10) for index in range(5)]
    assert _section_cap(results, 0) == results


def test_mmr_prefers_diverse_chunk_over_near_duplicate():
    results = [
        _result("a", 1.0),
        _result("b", 0.9),
        _result("c", 0.8),
    ]
    vectors = {
        "a": [1.0, 0.0],
        "b": [0.99, 0.01],
        "c": [0.0, 1.0],
    }
    selected = _mmr_select(results, vectors, 2, 0.5)
    assert [item["chunk_id"] for item in selected] == ["a", "c"]


def test_mmr_without_vectors_stays_relevance_ordered():
    results = [_result("a", 1.0), _result("b", 0.9)]
    selected = _mmr_select(results, {}, 2, 0.7)
    assert [item["chunk_id"] for item in selected] == ["a", "b"]


def test_cosine_handles_degenerate_vectors():
    assert _cosine([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert _cosine([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert _cosine([1.0], [1.0, 0.0]) == 0.0