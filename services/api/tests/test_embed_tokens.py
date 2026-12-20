"""Synthetic tests for the real embedder token counter (Phase C2)."""
from __future__ import annotations

import pytest

from app.rag import embed_tokens


class FakeTokenizer:
    def __init__(self, model_max_length: int = 512) -> None:
        self.model_max_length = model_max_length
        self.calls: list[tuple[str, bool, bool]] = []

    def encode(
        self, text: str, add_special_tokens: bool = True, truncation: bool = False
    ) -> list[int]:
        self.calls.append((text, add_special_tokens, truncation))
        return list(range(len(text.split()) + (2 if add_special_tokens else 0)))


def test_estimate_fallback_is_clearly_labelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(_name: str) -> None:
        raise OSError("offline")

    monkeypatch.setattr(embed_tokens, "_load_auto_tokenizer", boom)
    counter = embed_tokens.build_token_counter("fake/model")
    assert counter.estimated is True
    assert counter.max_seq_length == embed_tokens.DEFAULT_MAX_SEQ_LENGTH
    assert "estimate" in counter.source.lower()
    # Conservative estimate: 3 characters per token, rounded up.
    assert counter.count("abcdef") == 2
    assert counter.count("") == 0
    assert counter.info()["estimated"] is True


def test_real_tokenizer_counts_without_truncation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokenizer = FakeTokenizer()
    monkeypatch.setattr(
        embed_tokens, "_load_auto_tokenizer", lambda _name: tokenizer
    )
    monkeypatch.setattr(
        embed_tokens,
        "_read_max_seq_length",
        lambda _name, _tok: (350, "sentence_bert_config.json"),
    )
    counter = embed_tokens.build_token_counter("fake/model")
    assert counter.estimated is False
    assert counter.max_seq_length == 350
    assert counter.count("one two three") == 5  # 3 tokens + [CLS]/[SEP]
    assert tokenizer.calls == [("one two three", True, False)]


def test_model_max_length_used_only_when_config_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(_repo: str, filename: str) -> str:
        raise OSError(filename)

    monkeypatch.setattr(embed_tokens, "_hf_hub_download", missing)
    sane = FakeTokenizer(model_max_length=512)
    assert embed_tokens._read_max_seq_length("fake/model", sane) == (
        512,
        "tokenizer.model_max_length",
    )
    huge = FakeTokenizer(model_max_length=10**30)
    assert embed_tokens._read_max_seq_length("fake/model", huge) == (
        embed_tokens.DEFAULT_MAX_SEQ_LENGTH,
        "assumed fallback",
    )


def test_sentence_bert_config_wins_over_model_max_length(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    config = tmp_path / "sentence_bert_config.json"
    config.write_text('{"max_seq_length": 256}', encoding="utf-8")
    monkeypatch.setattr(
        embed_tokens, "_hf_hub_download", lambda _repo, _file: str(config)
    )
    assert embed_tokens._read_max_seq_length("fake/model", FakeTokenizer()) == (
        256,
        "sentence_bert_config.json",
    )


def test_get_token_counter_is_cached_and_resettable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def loader(name: str) -> FakeTokenizer:
        calls.append(name)
        return FakeTokenizer()

    monkeypatch.setattr(embed_tokens, "_load_auto_tokenizer", loader)
    monkeypatch.setattr(
        embed_tokens,
        "_read_max_seq_length",
        lambda _name, _tok: (350, "sentence_bert_config.json"),
    )
    embed_tokens.clear_cache()
    try:
        first = embed_tokens.get_token_counter("fake/model")
        second = embed_tokens.get_token_counter("fake/model")
        assert first is second
        assert calls == ["fake/model"]
        embed_tokens.clear_cache()
        embed_tokens.get_token_counter("fake/model")
        assert calls == ["fake/model", "fake/model"]
    finally:
        embed_tokens.clear_cache()
