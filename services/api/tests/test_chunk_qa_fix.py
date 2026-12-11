from __future__ import annotations

from app.models.schemas import ChunkQAIssue
from app.services.chunk_qa import _fixable, _split_parts


def test_split_parts_prefers_sentence_boundary():
    text = "First sentence. Second sentence. Third sentence. Fourth sentence."
    parts = _split_parts(text)
    assert len(parts) == 2
    assert parts[0] == "First sentence. Second sentence."
    assert parts[1] == "Third sentence. Fourth sentence."


def test_split_parts_falls_back_to_word_midpoint():
    parts = _split_parts("one two three four five six")
    assert parts == ["one two three", "four five six"]


def test_split_parts_refuses_tiny_text():
    assert _split_parts("too short") == []


def test_fixable_requires_chunks_and_actionable_suggestion():
    assert _fixable(ChunkQAIssue(type="tiny_chunk", chunkIds=["a"], suggestion="merge"))
    assert not _fixable(
        ChunkQAIssue(type="missing_page", chunkIds=[], suggestion="none")
    )
    assert not _fixable(
        ChunkQAIssue(type="tiny_chunk", chunkIds=[], suggestion="merge")
    )