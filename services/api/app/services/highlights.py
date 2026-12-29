"""Locate a verbatim chunk on its PDF page and return PDF-space rectangles.

Coordinates are PDF user space (points, bottom-left origin, CropBox-relative),
so the viewer can convert them with PDF.js ``viewport.convertToViewportRectangle``
which handles CropBox offsets, page rotation, zoom and device pixel ratio.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

import pymupdf

from app.core.logging import get_logger

log = get_logger(__name__)

_SPLIT = re.compile(r"(?<=[.!?;:])\s+|\n+")
_LIGATURES = str.maketrans(
    {
        "ﬁ": "fi",
        "ﬂ": "fl",
        "ﬀ": "ff",
        "ﬃ": "ffi",
        "ﬄ": "ffl",
        "ﬅ": "st",
        "ﬆ": "st",
        "\u00ad": "",
    }
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _norm_text(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text or ""))
    value = value.translate(_LIGATURES)
    # Some PDF text layers emit a middle dot for a ligature (e.g. "ef·cacy").
    value = re.sub(r"(?<=[A-Za-z])·(?=[A-Za-z])", "", value)
    # Re-join words hyphenated across a line break; collapse whitespace.
    value = re.sub(r"-\s*\n\s*", "", value)
    return " ".join(value.split())


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(_norm_text(text).lower())


def _to_pdf_rect(rect: Any, page: pymupdf.Page) -> tuple[float, float, float, float]:
    """Convert a PyMuPDF rect (top-left, CropBox-relative) to PDF user space."""
    crop = page.cropbox
    x0 = crop.x0 + float(rect.x0)
    x1 = crop.x0 + float(rect.x1)
    y0 = crop.y1 - float(rect.y1)
    y1 = crop.y1 - float(rect.y0)
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def _page_word_tokens(page: pymupdf.Page) -> list[tuple[str, Any, tuple[int, int]]]:
    entries: list[tuple[str, Any, tuple[int, int]]] = []
    try:
        words = page.get_text("words") or []
    except Exception:
        words = []
    pending_text = ""
    pending_rect: Any = None
    pending_line: tuple[int, int] = (0, 0)
    for word in words:
        if len(word) < 8:
            continue
        x0, y0, x1, y1, text, block, line, _word_no = word[:8]
        rect = pymupdf.Rect(float(x0), float(y0), float(x1), float(y1))
        text = str(text)
        if pending_text:
            # Re-join a word hyphenated across a line break (e.g. "hy-" + "potension").
            merged = pending_text.rstrip("-\u00ad") + text
            rect = pending_rect | rect
            text = merged
            line_key = pending_line
            pending_text = ""
            pending_rect = None
        elif text.endswith(("-", "\u00ad")) and len(text) > 1:
            pending_text = text
            pending_rect = rect
            pending_line = (int(block), int(line))
            continue
        line_key = (int(block), int(line)) if not pending_text else line_key
        for token in _tokens(text):
            entries.append((token, rect, line_key))
    if pending_text and pending_rect is not None:
        for token in _tokens(pending_text):
            entries.append((token, pending_rect, pending_line))
    return entries


def _best_word_match(
    page_tokens: list[tuple[str, Any, tuple[int, int]]],
    query_tokens: list[str],
) -> list[tuple[Any, tuple[int, int]]]:
    if not page_tokens or not query_tokens:
        return []
    page_values = [entry[0] for entry in page_tokens]
    n = len(query_tokens)
    best_start = -1
    best_len = 0
    for start, token in enumerate(page_values):
        if token != query_tokens[0]:
            continue
        length = 0
        while (
            length < n
            and start + length < len(page_tokens)
            and page_values[start + length] == query_tokens[length]
        ):
            length += 1
        if length > best_len:
            best_len = length
            best_start = start
    if best_start < 0 or best_len < min(3, n):
        return []
    return [
        (page_tokens[index][1], page_tokens[index][2])
        for index in range(best_start, best_start + best_len)
    ]


def _merge_line_rects(items: list[tuple[Any, tuple[int, int]]]) -> list[Any]:
    merged: dict[tuple[int, int], Any] = {}
    order: list[tuple[int, int]] = []
    for rect, line_key in items:
        if line_key not in merged:
            merged[line_key] = pymupdf.Rect(rect)
            order.append(line_key)
        else:
            merged[line_key] = merged[line_key] | pymupdf.Rect(rect)
    return [merged[key] for key in order]


def _word_sequence_matches(page: pymupdf.Page, text: str) -> list[Any]:
    """Normalized word-sequence matching: robust to ligatures, hyphens, line breaks."""
    page_tokens = _page_word_tokens(page)
    if not page_tokens:
        return []
    query_tokens = _tokens(text)
    if not query_tokens:
        return []
    # Try the whole chunk first; then per sentence/line for multi-column or
    # segmented chunks where the whole sequence is not contiguous on the page.
    whole = _best_word_match(page_tokens, query_tokens)
    if whole and len(whole) >= max(3, int(len(query_tokens) * 0.6)):
        return _merge_line_rects(whole)
    collected: list[tuple[Any, tuple[int, int]]] = []
    matched_tokens = 0
    for segment in [part.strip() for part in _SPLIT.split(text) if part.strip()]:
        seg_tokens = _tokens(segment)
        if len(seg_tokens) < 3:
            continue
        match = _best_word_match(page_tokens, seg_tokens)
        if match and len(match) >= max(3, int(len(seg_tokens) * 0.5)):
            collected.extend(match)
            matched_tokens += len(match)
    if collected and matched_tokens >= max(3, int(len(query_tokens) * 0.4)):
        return _merge_line_rects(collected)
    if whole:
        return _merge_line_rects(whole)
    return []


def _matches_for(page: pymupdf.Page, text: str) -> list[Any]:
    # 1) Normalized word-sequence matching (handles repaired text, ligatures,
    #    hyphen joins, line breaks and multi-column chunks).
    word_matches = _word_sequence_matches(page, text)
    if word_matches:
        return word_matches

    # 2) Exact search fallback (whole text, then sentences, then prefixes).
    matches = list(page.search_for(text))
    if matches:
        return matches
    parts = [part.strip() for part in _SPLIT.split(text) if len(part.strip()) >= 20]
    for part in parts:
        matches.extend(page.search_for(part))
    if matches:
        return matches
    words = text.split()
    for count in (15, 8):
        if len(words) >= count:
            matches.extend(page.search_for(" ".join(words[:count])))
            if matches:
                return matches
    return matches


@lru_cache(maxsize=256)
def _highlight_cached(
    path: str, page_number: int, text: str
) -> tuple[int, float, float, tuple[tuple[float, float, float, float], ...]]:
    with pymupdf.open(path) as document:
        page = document.load_page(page_number - 1)
        crop = page.cropbox
        matches = _matches_for(page, text)
        unique: list[tuple[float, float, float, float]] = []
        seen: set[tuple[float, float, float, float]] = set()
        for rect in matches:
            pdf_rect = _to_pdf_rect(rect, page)
            key = (
                round(pdf_rect[0], 2),
                round(pdf_rect[1], 2),
                round(pdf_rect[2], 2),
                round(pdf_rect[3], 2),
            )
            if key in seen:
                continue
            seen.add(key)
            unique.append(key)
        return page_number, float(crop.width), float(crop.height), tuple(unique)


@lru_cache(maxsize=256)
def _table_cached(
    path: str, page_number: int, bbox: tuple[float, float, float, float]
) -> tuple[int, float, float, tuple[float, float, float, float] | None]:
    with pymupdf.open(path) as document:
        page = document.load_page(page_number - 1)
        crop = page.cropbox
        x0, y0, x1, y1 = bbox
        if x1 <= x0 or y1 <= y0:
            return page_number, float(crop.width), float(crop.height), None
        rect = pymupdf.Rect(x0, y0, x1, y1)
        return page_number, float(crop.width), float(crop.height), _to_pdf_rect(rect, page)


def highlight_table(
    path: str | Path, page_number: int, bbox: list[float] | tuple[float, ...]
) -> dict[str, Any]:
    if len(bbox) < 4:
        return {"page": page_number, "width": 0, "height": 0, "rects": []}
    page, width, height, rect = _table_cached(
        str(path),
        int(page_number),
        (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
    )
    if not rect or width <= 0 or height <= 0:
        return {"page": page, "width": width, "height": height, "rects": []}
    x0, y0, x1, y1 = rect
    return {
        "page": page,
        "width": width,
        "height": height,
        "rects": [{"x0": x0, "y0": y0, "x1": x1, "y1": y1}],
    }


def _bbox_rects(
    path: str, page_number: int, bboxes: list[list[float]]
) -> tuple[int, float, float, list[dict[str, float]]]:
    with pymupdf.open(path) as document:
        page = document.load_page(page_number - 1)
        crop = page.cropbox
        rects: list[dict[str, float]] = []
        for raw in bboxes or []:
            if len(raw) < 4:
                continue
            rect = pymupdf.Rect(raw[0], raw[1], raw[2], raw[3])
            if rect.width <= 0 or rect.height <= 0:
                continue
            x0, y0, x1, y1 = _to_pdf_rect(rect, page)
            rects.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1})
        return page_number, float(crop.width), float(crop.height), rects


def highlight_chunk(
    path: str | Path,
    page_number: int,
    text: str,
    bboxes: list[list[float]] | None = None,
) -> dict[str, Any]:
    page, width, height, rects = _highlight_cached(
        str(path), int(page_number), text
    )
    if not rects and bboxes:
        # Fallback to the deterministic chunker's stored line boxes when the
        # PDF text layer differs too much from the repaired chunk text.
        page, width, height, bbox_rects = _bbox_rects(
            str(path), int(page_number), bboxes
        )
        return {
            "page": page,
            "width": width,
            "height": height,
            "rects": bbox_rects,
        }
    if width <= 0 or height <= 0:
        return {"page": page, "width": width, "height": height, "rects": []}
    return {
        "page": page,
        "width": width,
        "height": height,
        "rects": [
            {"x0": x0, "y0": y0, "x1": x1, "y1": y1}
            for x0, y0, x1, y1 in rects
        ],
    }
