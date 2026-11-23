"""Deterministic, verbatim chunker for guideline pages.

The chunk text is never rewritten.  The chunker only chooses boundaries.  The
optional LLM enrichment from v1 is intentionally not used by default because it
is slow, expensive and must never be allowed to alter source text.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any

MAX_TOKENS_DEFAULT = 400
WORDS_PER_TOKEN = 0.75
def is_heading(line: str) -> bool:
    """Conservative heading detector.

    A long sentence-like line is not a heading even if it starts with a capital.
    This prevents heading-only chunks and stops section labels from becoming
    whole sentences.
    """
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.startswith("#"):
        return True
    if stripped.endswith((".", ";", ",")):
        return False
    if len(stripped) > 80:
        return False
    words = stripped.split()
    if len(words) > 8:
        return False
    if stripped.endswith(":"):
        return True
    if stripped.isupper():
        return True
    if len(words) == 1:
        return stripped[0].isupper()
    capitals = sum(1 for word in words if word[:1].isupper())
    # Title Case headings: almost every word capitalised.
    return capitals >= max(2, len(words) - 1)


def _tok(text: str) -> int:
    return int(len(text.split()) / WORDS_PER_TOKEN)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def is_verbatim(chunk_text: str, page_text: str) -> bool:
    chunk = normalize(chunk_text)
    page = normalize(page_text)
    return bool(chunk) and chunk in page


def _section_from_line(line: str) -> str:
    return line.strip().lstrip("#").strip().rstrip(":").strip()


def _merge_sections(block: str, previous: str | None) -> tuple[str, str | None]:
    first = block.splitlines()[0].strip() if block.splitlines() else ""
    if is_heading(first):
        section = _section_from_line(first) or previous
        return block, section
    return block, previous


def _word_windows(
    text: str, max_tokens: int, overlap_tokens: int = 0
) -> list[str]:
    words = text.split()
    per_window = max(1, int(max_tokens * WORDS_PER_TOKEN))
    overlap_words = max(
        0, min(int(overlap_tokens * WORDS_PER_TOKEN), per_window - 1)
    )
    step = max(1, per_window - overlap_words)
    windows: list[str] = []
    for start in range(0, len(words), step):
        part = words[start : start + per_window]
        if not part:
            break
        windows.append(" ".join(part))
        if start + per_window >= len(words):
            break
    return windows


def _merge_small_chunks(
    chunks: list[dict[str, Any]], min_tokens: int, max_tokens: int
) -> list[dict[str, Any]]:
    """Merge heading-only and tiny adjacent chunks before embedding."""
    if min_tokens <= 0:
        return [dict(chunk) for chunk in chunks]
    merged: list[dict[str, Any]] = []
    for chunk in chunks:
        if not merged:
            merged.append(dict(chunk))
            continue
        previous = merged[-1]
        previous_tokens = _tok(previous["text"])
        current_tokens = _tok(chunk["text"])
        heading_only = (
            len(previous["text"].strip()) < 80
            and is_heading(previous["text"])
        )
        if (
            previous_tokens < min_tokens
            or current_tokens < min_tokens
            or heading_only
        ) and (
            previous_tokens + current_tokens <= max_tokens or heading_only
        ):
            previous["text"] = (
                previous["text"].rstrip() + "\n" + chunk["text"].lstrip()
            )
            if not previous.get("section") and chunk.get("section"):
                previous["section"] = chunk["section"]
            continue
        merged.append(dict(chunk))
    return merged


def split_page(
    page_text: str,
    max_tokens: int = MAX_TOKENS_DEFAULT,
    *,
    min_tokens: int = 80,
    detect_headings: bool = True,
    overlap_tokens: int = 0,
) -> list[dict[str, Any]]:
    """Split one page into deterministic chunks with a section label."""
    lines = page_text.splitlines()
    if detect_headings:
        blocks: list[str] = []
        current: list[str] = []
        for line in lines:
            if is_heading(line) and current:
                blocks.append("\n".join(current).strip())
                current = [line]
            else:
                current.append(line)
        if current:
            blocks.append("\n".join(current).strip())
    else:
        blocks = [page_text.strip()] if page_text.strip() else []
    blocks = [b for b in blocks if b]

    out: list[dict[str, Any]] = []
    section: str | None = None
    for block in blocks:
        block, section = _merge_sections(block, section)
        if _tok(block) <= max_tokens:
            out.append({"text": block, "section": section})
            continue
        buffer: list[str] = []
        for sentence in _sentences(block):
            if buffer and _tok(" ".join(buffer + [sentence])) > max_tokens:
                out.append({"text": " ".join(buffer), "section": section})
                buffer = [sentence]
            else:
                buffer.append(sentence)
        if buffer:
            joined = " ".join(buffer)
            if _tok(joined) > max_tokens:
                for window in _word_windows(joined, max_tokens, overlap_tokens):
                    out.append({"text": window, "section": section})
            else:
                out.append({"text": joined, "section": section})
    return _merge_small_chunks(out, min_tokens, max_tokens)


def chunk_pages(
    pages: list[dict[str, Any]],
    max_tokens: int = MAX_TOKENS_DEFAULT,
    plan: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Create chunks from [{page, text}] and validate each against its page."""
    plan = plan or {}
    excluded = {
        int(value)
        for value in (plan.get("excludePages") or [])
        if int(value) > 0
    }
    detect_headings = bool(plan.get("detectHeadings", True))
    overlap_tokens = int(plan.get("overlapTokens") or 0)
    min_value = plan.get("minTokens", 80)
    min_tokens = int(min_value) if min_value is not None else 80
    strategy = str(plan.get("strategy") or "page_bounded")
    chunks: list[dict[str, Any]] = []
    index = 0
    for page in pages:
        page_number = int(page["page"])
        if page_number in excluded:
            continue
        page_text = page.get("text", "")
        for part in split_page(
            page_text,
            max_tokens=max_tokens,
            min_tokens=min_tokens,
            detect_headings=detect_headings,
            overlap_tokens=overlap_tokens,
        ):
            text = part["text"].strip()
            if not text:
                continue
            chunks.append(
                {
                    "page": page_number,
                    "section": part["section"],
                    "text": text,
                    "chunkIndex": index,
                    "verbatim": is_verbatim(text, page_text),
                    "contentHash": content_hash(text),
                    "planStrategy": strategy,
                }
            )
            index += 1
    return chunks
