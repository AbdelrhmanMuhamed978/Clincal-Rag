"""Real embedder token counting for chunk sizing (Phase C2).

Chunk sizes must come from the tokenizer of the configured embedding model,
not from a words/0.75 guess.  The counter reads the model's real
``max_seq_length`` from ``sentence_bert_config.json`` (the SentenceTransformer
setting that actually truncates at embed time); ``tokenizer.model_max_length``
is only a fallback because it is often a placeholder such as 1e30.

When the tokenizer cannot be loaded (offline host, missing package) the
counter falls back to a clearly labelled conservative estimate
(``ceil(chars / 3)``).  The estimate over-counts relative to BERT wordpieces,
so the hard embedder limit still holds; ``estimated`` exposes the fallback.
"""
from __future__ import annotations

import json
import math
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

DEFAULT_MAX_SEQ_LENGTH = 350
ESTIMATE_CHARS_PER_TOKEN = 3.0

_CACHE: dict[str, TokenCounter] = {}
_LOCK = threading.Lock()


def estimate_tokens(text: str) -> int:
    """Conservative fallback when the real tokenizer is unavailable."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / ESTIMATE_CHARS_PER_TOKEN))


@dataclass(frozen=True)
class TokenCounter:
    name: str
    max_seq_length: int
    source: str
    estimated: bool
    _count: Callable[[str], int] | None = None

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._count is None:
            return estimate_tokens(text)
        return int(self._count(text))

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source": self.source,
            "maxSeqLength": int(self.max_seq_length),
            "estimated": bool(self.estimated),
        }


def _load_auto_tokenizer(model_name: str) -> Any:
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from transformers import AutoTokenizer
    from transformers.utils import logging as transformers_logging

    transformers_logging.set_verbosity_error()
    return AutoTokenizer.from_pretrained(model_name)


def _hf_hub_download(repo_id: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download

    return str(hf_hub_download(repo_id=repo_id, filename=filename))


def _read_max_seq_length(
    model_name: str, tokenizer: Any
) -> tuple[int, str]:
    """Real SentenceTransformer limit, else a sane tokenizer limit, else 350."""
    try:
        path = _hf_hub_download(model_name, "sentence_bert_config.json")
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        value = data.get("max_seq_length")
        if isinstance(value, (int, float)) and value > 0:
            return int(value), "sentence_bert_config.json"
    except Exception:
        pass
    try:
        candidate = int(getattr(tokenizer, "model_max_length", 0) or 0)
    except (TypeError, ValueError):
        candidate = 0
    # Real long-context tokenizers report their context size here (Qwen3:
    # 131072). Values above 131072 are placeholders such as 1e30.
    if 8 <= candidate <= 131072:
        return candidate, "tokenizer.model_max_length"
    return DEFAULT_MAX_SEQ_LENGTH, "assumed fallback"


def build_token_counter(
    model_name: str,
    *,
    tokenizer: Any | None = None,
    max_seq_length: int | None = None,
    max_seq_source: str = "",
) -> TokenCounter:
    """Build a counter for ``model_name``; never raises on load failure."""
    if tokenizer is None:
        try:
            tokenizer = _load_auto_tokenizer(model_name)
        except Exception as exc:
            return TokenCounter(
                name=model_name,
                max_seq_length=int(max_seq_length or DEFAULT_MAX_SEQ_LENGTH),
                source=(
                    "estimate fallback: tokenizer unavailable "
                    f"({type(exc).__name__}); tokens=ceil(chars/3), "
                    f"max_seq_length={int(max_seq_length or DEFAULT_MAX_SEQ_LENGTH)} assumed"
                ),
                estimated=True,
                _count=estimate_tokens,
            )
    if max_seq_length is None:
        max_seq_length, max_seq_source = _read_max_seq_length(
            model_name, tokenizer
        )

    def _count(text: str) -> int:
        return int(
            len(
                tokenizer.encode(
                    text, add_special_tokens=True, truncation=False
                )
            )
        )

    return TokenCounter(
        name=model_name,
        max_seq_length=int(max_seq_length),
        source=(
            f"transformers.AutoTokenizer({model_name})"
            + (f" / {max_seq_source}" if max_seq_source else "")
        ),
        estimated=False,
        _count=_count,
    )


def get_token_counter(model_name: str) -> TokenCounter:
    """Cached :func:`build_token_counter` for a model name."""
    with _LOCK:
        cached = _CACHE.get(model_name)
        if cached is None:
            cached = build_token_counter(model_name)
            _CACHE[model_name] = cached
        return cached


def clear_cache() -> None:
    with _LOCK:
        _CACHE.clear()
