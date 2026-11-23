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


def _inside_table(block_bbox: list[float], table_bboxes: list[list[float]]) -> bool:
    if len(block_bbox) < 4:
        return False
    center_x = (block_bbox[0] + block_bbox[2]) / 2
    center_y = (block_bbox[1] + block_bbox[3]) / 2
    return any(
        bbox[0] - 2 <= center_x <= bbox[2] + 2
        and bbox[1] - 2 <= center_y <= bbox[3] + 2
        for bbox in table_bboxes
        if len(bbox) >= 4
    )


def _table_section(
    blocks: list[dict[str, Any]], table_bbox: list[float]
) -> str:
    candidates: list[str] = []
    for block in blocks:
        bbox = block.get("bbox") or []
        text = str(block.get("text") or "").strip()
        if len(bbox) < 4 or not text:
            continue
        if bbox[3] <= table_bbox[1] + 5 and is_heading(text):
            candidates.append(text)
    return candidates[-1] if candidates else "Table"


def _table_text(page_number: int, header: list[str], rows: list[list[str]]) -> str:
    lines = [f"Table (page {page_number})"]
    if header:
        lines.append(" | ".join(header))
    lines.extend(" | ".join(row) for row in rows)
    return "\n".join(lines)


def _table_chunks(
    *,
    page_number: int,
    table: dict[str, Any],
    max_tokens: int,
    section: str,
    strategy: str,
) -> list[dict[str, Any]]:
    rows = [
        [str(cell or "").strip() for cell in row]
        for row in (table.get("rows") or [])
    ]
    if not rows:
        return []
    header = rows[0]
    body = rows[1:]
    table_bbox = table.get("bbox") or []
    out: list[dict[str, Any]] = []

    def emit(text: str) -> None:
        out.append(
            {
                "page": page_number,
                "section": section,
                "text": text,
                "verbatim": True,
                "table": True,
                "tableBBox": table_bbox,
                "tableRows": len(rows),
                "contentHash": content_hash(text),
                "planStrategy": strategy,
            }
        )

    def add(group: list[list[str]]) -> None:
        text = _table_text(page_number, header, group)
        if len(group) <= 1 and _tok(text) > max_tokens:
            # A single extracted row can exceed the embedding limit. Split its
            # text while repeating a compact table header for context.
            base = f"Table (page {page_number}) (continued)\n"
            header_line = " | ".join(header)
            prefix = base
            if header_line and _tok(base + header_line + "\n") <= max_tokens // 2:
                prefix = base + header_line + "\n"
            budget = max(40, max_tokens - _tok(prefix))
            row_text = " ".join(group[0]) if group else ""
            for window in _word_windows(row_text, budget):
                emit(prefix + window)
            if not group:
                emit(text)
            return
        emit(text)

    if not body:
        add([])
        return out

    group: list[list[str]] = []
    for row in body:
        candidate = group + [row]
        if group and _tok(_table_text(page_number, header, candidate)) > max_tokens:
            add(group)
            group = [row]
        else:
            group = candidate
    if group:
        add(group)
    return out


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
    max_tokens = max(100, min(int(plan.get("maxTokens") or max_tokens), 500))
    excluded = {
        int(value)
        for value in (plan.get("excludePages") or [])
        if int(value) > 0
    }
    detect_headings = bool(plan.get("detectHeadings", True))
    overlap_tokens = int(plan.get("overlapTokens") or 0)
    min_value = plan.get("minTokens", 80)
    min_tokens = int(min_value) if min_value is not None else 80
    preserve_tables = bool(plan.get("preserveTables", True))
    strategy = str(plan.get("strategy") or "page_bounded")
    chunks: list[dict[str, Any]] = []
    index = 0
    for page in pages:
        page_number = int(page["page"])
        if page_number in excluded:
            continue
        page_text = page.get("text", "")
        blocks = page.get("blocks") or []
        tables = page.get("tables") or []
        table_bboxes = [
            table.get("bbox") or []
            for table in tables
            if preserve_tables and len(table.get("bbox") or []) >= 4
        ]
        normal_text = page_text
        use_tables = bool(table_bboxes and blocks)
        if use_tables:
            normal_text = "\n".join(
                str(block.get("text") or "")
                for block in blocks
                if not _inside_table(block.get("bbox") or [], table_bboxes)
            ).strip()
            if not normal_text:
                # Table-only page: keep the table chunks and skip normal text.
                normal_text = ""
                use_tables = bool(table_bboxes)

        for part in split_page(
            normal_text,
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
                    "verbatim": is_verbatim(text, normal_text),
                    "contentHash": content_hash(text),
                    "planStrategy": strategy,
                }
            )
            index += 1

        if use_tables:
            for table in tables:
                bbox = table.get("bbox") or []
                if len(bbox) < 4:
                    continue
                section = _table_section(blocks, bbox)
                for table_chunk in _table_chunks(
                    page_number=page_number,
                    table=table,
                    max_tokens=max_tokens,
                    section=section,
                    strategy=strategy,
                ):
                    table_chunk["chunkIndex"] = index
                    chunks.append(table_chunk)
                    index += 1
    return chunks
