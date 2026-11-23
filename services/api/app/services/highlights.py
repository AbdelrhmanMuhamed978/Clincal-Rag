"""Locate a verbatim chunk on its PDF page and return normalized rectangles."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import pymupdf

from app.core.logging import get_logger

log = get_logger(__name__)

_SPLIT = re.compile(r"(?<=[.!?;:])\s+|\n+")


def _matches_for(page: pymupdf.Page, text: str) -> list[Any]:
    matches = list(page.search_for(text))
    if matches:
        return matches

    # Chunks often span line breaks. Search complete sentences first, then
    # progressively shorter prefixes so the viewer still has a useful anchor.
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
        page_rect = page.rect
        matches = _matches_for(page, text)
        unique: list[tuple[float, float, float, float]] = []
        seen: set[tuple[float, float, float, float]] = set()
        for rect in matches:
            key = (
                round(rect.x0, 1),
                round(rect.y0, 1),
                round(rect.x1, 1),
                round(rect.y1, 1),
            )
            if key in seen:
                continue
            seen.add(key)
            unique.append((rect.x0, rect.y0, rect.x1, rect.y1))
        return page_number, page_rect.width, page_rect.height, tuple(unique)


@lru_cache(maxsize=256)
def _table_cached(
    path: str, page_number: int, bbox: tuple[float, float, float, float]
) -> tuple[int, float, float, tuple[float, float, float, float] | None]:
    with pymupdf.open(path) as document:
        page = document.load_page(page_number - 1)
        rect = page.rect
        x0, y0, x1, y1 = bbox
        if x1 <= x0 or y1 <= y0:
            return page_number, rect.width, rect.height, None
        return page_number, rect.width, rect.height, (x0, y0, x1, y1)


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
        "rects": [
            {
                "x0": x0 / width,
                "y0": y0 / height,
                "x1": x1 / width,
                "y1": y1 / height,
            }
        ],
    }


def highlight_chunk(path: str | Path, page_number: int, text: str) -> dict[str, Any]:
    page, width, height, rects = _highlight_cached(
        str(path), int(page_number), text
    )
    if width <= 0 or height <= 0:
        return {"page": page, "width": width, "height": height, "rects": []}
    return {
        "page": page,
        "width": width,
        "height": height,
        "rects": [
            {
                "x0": x0 / width,
                "y0": y0 / height,
                "x1": x1 / width,
                "y1": y1 / height,
            }
            for x0, y0, x1, y1 in rects
        ],
    }
