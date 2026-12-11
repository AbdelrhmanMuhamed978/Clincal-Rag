import pytest

pytest.importorskip("structlog")
pytest.importorskip("pydantic_settings")

from app.services.chunking import _carry_fields, _carry_rank  # noqa: E402


def test_carry_rank_prefers_indexed_then_accepted():
    assert _carry_rank({"status": "rejected"}) == 1
    assert _carry_rank({"status": "accepted"}) == 2
    assert _carry_rank({"status": "accepted", "indexStatus": "indexed"}) == 3
    assert _carry_rank({"status": "pending"}) == 0


def test_carry_fields_preserves_review_and_matching_embedding():
    previous = {
        "status": "accepted",
        "strength": "strong",
        "population": "adults",
        "reviewedBy": "user-1",
        "reviewedAt": "2026-01-01T00:00:00Z",
        "indexStatus": "indexed",
        "embedding": [0.1, 0.2],
        "embeddingModel": "model-a",
        "embeddingDim": 2,
        "embeddingHash": "hash-a",
        "indexedAt": "2026-01-02T00:00:00Z",
    }
    fields = _carry_fields(previous, {}, "model-a", "hash-a")
    assert fields["status"] == "accepted"
    assert fields["reviewedBy"] == "user-1"
    assert fields["indexStatus"] == "indexed"
    assert fields["embedding"] == [0.1, 0.2]


def test_carry_fields_drops_embedding_from_a_different_model():
    previous = {
        "status": "accepted",
        "indexStatus": "indexed",
        "embedding": [0.1, 0.2],
        "embeddingModel": "old-model",
        "embeddingHash": "hash-a",
    }
    fields = _carry_fields(previous, {}, "new-model", "hash-a")
    assert fields["status"] == "accepted"
    assert "embedding" not in fields
    assert "indexStatus" not in fields


def test_carry_fields_drops_embedding_when_embedding_text_changed():
    previous = {
        "status": "accepted",
        "indexStatus": "indexed",
        "embedding": [0.1, 0.2],
        "embeddingModel": "model-a",
        "embeddingHash": "old-hash",
    }
    fields = _carry_fields(previous, {}, "model-a", "new-hash")
    assert fields["status"] == "accepted"
    assert "embedding" not in fields
    assert "indexStatus" not in fields
