"""Font-aware document structure helpers (Phase C1).

This module works on the additive per-line metadata attached to page blocks
by ``pdf_repair.page_content``::

    lines: [{text, bbox, size, bold, font}]

All decisions are deterministic and never modify source text.  When a page
has no font metadata the chunker keeps its old text-only heading heuristic;
when ``CHUNK_STRUCTURE_ENABLED`` is false none of this is called and chunk
output is unchanged.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

DEFAULT_BODY_SIZE = 12.0
MAX_HEADING_CHARS = 80
MAX_HEADING_WORDS = 8

# "1. Title" (level 1) and "2.1 Title" / "3.2.4 Title" (depth = dots + 1).
_LEVEL1_NUMBER_RE = re.compile(r"^\d{1,2}\.\s+\S")
_MULTI_NUMBER_RE = re.compile(
    r"^(\d{1,2}(?:\.\d{1,2}){1,2})\.?\s+(?=[A-Z])"
)
_LEADING_NUMBER_RE = re.compile(r"^\d{1,2}(?:\.\d{1,2}){0,2}\.?\s*")
_RECOMMENDATION_RE = re.compile(
    r"^recommendation\s+\d+[A-Za-z]?\b", re.IGNORECASE
)
_CHAPTER_RE = re.compile(r"^chapter\s+(?:\d+|[IVXLC]+)\b", re.IGNORECASE)
_CAPTION_RE = re.compile(
    r"^(?:supplementary\s+)?(?:table|figure|fig\.?|box|plate)\s+\d+[A-Za-z]?\b",
    re.IGNORECASE,
)
_DOT_LEADER_RE = re.compile(r"(?:\.\s*){3,}")
_BULLET_RE = re.compile(r"^[\u2022\u00b7\u25aa\u25e6\u2023\u2013\u2014*\-]\s*")
_SENTENCE_START_RE = re.compile(
    r"^(?:we|the|in|for|if|when|this|these|those|patients|adults|children|"
    r"all|any|it|there|among|after|before|during|while|although|because|"
    r"however|therefore|such|most|many|some|no|not|additional|further|"
    r"other|several|evidence)\b",
    re.IGNORECASE,
)
_FOOTER_RE = re.compile(
    r"(?:[©℗]|https?://|^\s*downloaded\s+from\b|^\s*published\s+by\b|"
    r"^\s*\d{1,4}\s*$)",
    re.IGNORECASE,
)


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if number == number else default


def _normalize_ws(text: str) -> str:
    return " ".join(str(text or "").split())


def normalize_section_text(text: str) -> str:
    """Normalize a heading label for ``section`` / ``sectionPath``."""
    cleaned = _normalize_ws(text)
    if cleaned.startswith("#"):
        cleaned = cleaned.lstrip("#").strip()
    if cleaned.endswith(":"):
        cleaned = cleaned[:-1].strip()
    return cleaned


def _iter_document_pages(document: Any) -> list[Mapping[str, Any]]:
    if isinstance(document, Mapping):
        pages = document.get("pages")
        if isinstance(pages, (list, tuple)):
            return [page for page in pages if isinstance(page, Mapping)]
        return [document]
    if isinstance(document, (str, bytes)):
        return []
    if isinstance(document, Iterable):
        return [page for page in document if isinstance(page, Mapping)]
    return []


def _same_row(first: Sequence[float], second: Sequence[float]) -> bool:
    """Side-by-side cells/labels share a visual row inside one block."""
    if len(first) < 4 or len(second) < 4:
        return False
    first_height = float(first[3]) - float(first[1])
    second_height = float(second[3]) - float(second[1])
    if first_height <= 0 or second_height <= 0:
        return False
    overlap = min(float(first[3]), float(second[3])) - max(
        float(first[1]), float(second[1])
    )
    if overlap <= 0.5 * min(first_height, second_height):
        return False
    return (
        float(first[2]) <= float(second[0]) + 2
        or float(second[2]) <= float(first[0]) + 2
    )


def line_records_from_blocks(
    blocks: Any, *, include_context: bool = False
) -> list[dict[str, Any]]:
    """Flatten block ``lines`` metadata in document order.

    Missing style fields get neutral defaults so synthetic fixtures only need
    to supply what they test.  With ``include_context`` each record also
    carries its block/line position and ``sameRow`` for side-by-side cells.
    """
    records: list[dict[str, Any]] = []
    if not isinstance(blocks, (list, tuple)):
        return records
    block_index = 0
    for block in blocks:
        if not isinstance(block, Mapping):
            continue
        raw_lines = block.get("lines")
        if not isinstance(raw_lines, (list, tuple)):
            continue
        block_records: list[dict[str, Any]] = []
        for raw in raw_lines:
            if not isinstance(raw, Mapping):
                continue
            text = str(raw.get("text") or "")
            if not text.strip():
                continue
            raw_bbox = raw.get("bbox") or []
            bbox: list[float] = []
            if isinstance(raw_bbox, (list, tuple)):
                bbox = [_as_float(value) for value in raw_bbox]
            block_records.append(
                {
                    "text": text,
                    "bbox": bbox,
                    "size": _as_float(raw.get("size")),
                    "bold": bool(raw.get("bold")),
                    "font": str(raw.get("font") or ""),
                }
            )
        if include_context:
            for index, record in enumerate(block_records):
                record["blockIndex"] = block_index
                record["blockLineIndex"] = index
                record["sameRow"] = any(
                    _same_row(record["bbox"], other["bbox"])
                    for other_index, other in enumerate(block_records)
                    if other_index != index
                )
        records.extend(block_records)
        block_index += 1
    return records


def page_has_font_data(blocks: Any) -> bool:
    """True when blocks carry usable per-line font metadata."""
    for record in line_records_from_blocks(blocks):
        if record["size"] > 0 or record["bold"] or record["font"]:
            return True
    return False


def body_font_size(document: Any) -> float:
    """Character-count weighted mode of line font sizes.

    ``document`` may be a parsed document mapping with a ``pages`` list, a
    single page mapping, or a sequence of pages.  Returns ``DEFAULT_BODY_SIZE``
    when no sized line metadata exists.
    """
    weights: dict[float, int] = {}
    for page in _iter_document_pages(document):
        for record in line_records_from_blocks(page.get("blocks")):
            size = float(record["size"])
            if size <= 0:
                continue
            chars = len(str(record["text"]).strip())
            if chars <= 0:
                continue
            key = float(round(size, 1))
            weights[key] = weights.get(key, 0) + chars
    if not weights:
        return DEFAULT_BODY_SIZE
    return float(max(weights.items(), key=lambda item: (item[1], item[0]))[0])


def _numbering_heading_level(text: str) -> int | None:
    if _LEVEL1_NUMBER_RE.match(text):
        return 1
    multi = _MULTI_NUMBER_RE.match(text)
    if multi:
        return min(3, multi.group(1).count(".") + 1)
    if _RECOMMENDATION_RE.match(text):
        return 3
    if _CHAPTER_RE.match(text):
        return 1
    return None


def _style_heading_level(
    text: str, *, size: float, bold: bool, body_size: float
) -> int | None:
    if body_size <= 0 or size <= 0:
        return None
    ratio = size / body_size
    if ratio >= 1.5:
        return 1
    if ratio >= 1.3:
        return 2
    if ratio >= 1.15:
        return 3
    if (
        bold
        and len(text.split()) <= MAX_HEADING_WORDS
        and len(text) <= MAX_HEADING_CHARS
    ):
        return 3
    return None


def _all_caps_heading_level(
    text: str, *, size: float, bold: bool, body_size: float
) -> int | None:
    letters = [char for char in text if char.isalpha()]
    if len(letters) < 3 or not text.isupper():
        return None
    # Initials/degrees ("J.D.3", "M.D.") and year stamps are not headings.
    if "." in text or any(char.isdigit() for char in text):
        return None
    words = text.split()
    if len(words) > 10:
        return None
    if (
        len(words) == 1
        and not bold
        and (size <= 0 or body_size <= 0 or size <= body_size * 1.1)
    ):
        # Single all-caps tokens at body size are labels/abbreviations.
        return None
    return 2


def heading_level(
    line: Mapping[str, Any] | str,
    body_size: float = DEFAULT_BODY_SIZE,
    *,
    boilerplate: bool = False,
) -> int | None:
    """Return 1, 2 or 3 for a heading-like line, else ``None``.

    ``line`` is a line-metadata mapping (``text``, ``size``, ``bold``, ...) or
    a plain string, in which case only numbering and all-caps patterns apply.
    Boilerplate lines are never headings.
    """
    if boilerplate:
        return None
    if isinstance(line, Mapping):
        raw_text = str(line.get("text") or "")
        size = _as_float(line.get("size"))
        bold = bool(line.get("bold"))
        same_row = bool(line.get("sameRow"))
    else:
        raw_text = str(line or "")
        size = 0.0
        bold = False
        same_row = False
    text = _normalize_ws(raw_text)
    if not text or same_row:
        return None
    # Small print (references, footnotes, table cells) is never a heading.
    # Bold near-body headings (journal two-column layouts) stay eligible.
    if size > 0 and body_size > 0:
        if size < body_size * 0.85:
            return None
        if size < body_size * 0.95 and not bold:
            return None
    if _CAPTION_RE.match(text):
        return None
    if len(text) > MAX_HEADING_CHARS or len(text.split()) > MAX_HEADING_WORDS:
        return None
    if _FOOTER_RE.search(text):
        return None
    if text.startswith("#"):
        text = text.lstrip("#").strip()
    if not text or not text[0].isalnum():
        return None
    if len(re.findall(r"[A-Za-z]", text)) < 2:
        return None
    if text.endswith((".", "!", "?", ";", ",")):
        return None
    if _DOT_LEADER_RE.search(text) or _BULLET_RE.match(text):
        return None
    if text[:1].islower():
        return None
    if not text.isupper() and _SENTENCE_START_RE.match(text):
        return None
    tail = _LEADING_NUMBER_RE.sub("", text, count=1).strip() or text
    if re.search(r"[.!?;]\s+\S", tail):
        return None
    numbered = _numbering_heading_level(text)
    if (
        numbered is not None
        and not bold
        and (size <= 0 or body_size <= 0 or size < float(body_size) * 1.15)
        and _SENTENCE_START_RE.match(tail)
    ):
        # "1. The recommendations for the following ..." is a body list item.
        return None

    candidates: list[int] = []
    if numbered is not None:
        candidates.append(numbered)
    styled = _style_heading_level(
        text, size=size, bold=bold, body_size=float(body_size)
    )
    if styled is not None:
        candidates.append(styled)
    caps = _all_caps_heading_level(
        text, size=size, bold=bold, body_size=float(body_size)
    )
    if caps is not None:
        candidates.append(caps)
    if not candidates:
        return None
    return max(1, min(3, min(candidates)))



def numbering_font_disagreement(
    line: Mapping[str, Any] | str,
    body_size: float = DEFAULT_BODY_SIZE,
) -> bool:
    """True when a heading's numbering level conflicts with its font style.

    Only meaningful on pages with font metadata.  A numbered heading whose
    font style yields no heading level (body-size, not bold) also counts as a
    disagreement: numbering is the only signal calling it a heading.
    """
    if isinstance(line, Mapping):
        raw_text = str(line.get("text") or "")
        size = _as_float(line.get("size"))
        bold = bool(line.get("bold"))
    else:
        raw_text = str(line or "")
        size = 0.0
        bold = False
    if size <= 0 or body_size <= 0:
        return False
    text = _normalize_ws(raw_text)
    if text.startswith("#"):
        text = text.lstrip("#").strip()
    numbered = _numbering_heading_level(text)
    if numbered is None:
        return False
    styled = _style_heading_level(
        text, size=size, bold=bold, body_size=float(body_size)
    )
    return styled != numbered

@dataclass
class SectionStack:
    """Current heading path as ordered ``(level, text)`` entries.

    A new heading at level ``k`` drops every entry at level ``>= k`` before
    appending itself, so deeper levels pop when a shallower heading arrives.
    """

    entries: list[tuple[int, str]] = field(default_factory=list)

    @classmethod
    def coerce(cls, value: Any) -> SectionStack:
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value.copy()
        if isinstance(value, Mapping):
            raw = value.get("entries") or []
        else:
            raw = value
        result = cls()
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            for index, item in enumerate(raw):
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    level = max(1, min(3, int(item[0])))
                    text = normalize_section_text(str(item[1]))
                else:
                    level = min(3, index + 1)
                    text = normalize_section_text(str(item))
                if text:
                    result.push(level, text)
        return result

    def copy(self) -> SectionStack:
        return SectionStack(list(self.entries))

    def push(self, level: int, text: str) -> None:
        label = normalize_section_text(text)
        if not label:
            return
        heading = max(1, min(3, int(level)))
        self.entries = [
            (existing_level, existing_text)
            for existing_level, existing_text in self.entries
            if existing_level < heading
        ]
        self.entries.append((heading, label))

    @property
    def path(self) -> list[str]:
        return [text for _, text in self.entries]

    @property
    def leaf(self) -> str | None:
        return self.entries[-1][1] if self.entries else None


def _combined_line_candidates(texts: Sequence[str]) -> set[str]:
    joined = " ".join(texts)
    return {
        _normalize_ws(joined),
        _normalize_ws(re.sub(r"-\s+", "", joined)),
        _normalize_ws(re.sub(r"-\s+", "-", joined)),
    }


def align_page_styles(
    blocks: Any, page_text: str
) -> tuple[list[dict[str, Any] | None], bool]:
    """Align block line metadata to ``page_text.splitlines()``.

    ``page_content`` repairs hyphenated line breaks at block level, so one
    page-text line can be the join of several styled source lines.  The
    aligner matches exact lines and common hyphen-join variants; unalignable
    lines get ``None`` (body text).  The boolean says whether the page had
    font metadata at all; only ``False`` falls back to the text heuristic.
    """
    text_lines = page_text.splitlines()
    records = line_records_from_blocks(blocks, include_context=True)
    if not page_has_font_data(blocks):
        return [None] * len(text_lines), False

    styles: list[dict[str, Any] | None] = [None] * len(text_lines)
    record_index = 0
    total = len(records)
    for line_index, line in enumerate(text_lines):
        target = _normalize_ws(line)
        if not target or record_index >= total:
            continue
        if _normalize_ws(records[record_index]["text"]) == target:
            styles[line_index] = dict(records[record_index])
            record_index += 1
            continue

        matched = False
        for end in range(record_index + 1, min(total, record_index + 4)):
            group = records[record_index : end + 1]
            if target in _combined_line_candidates(
                [str(record["text"]) for record in group]
            ):
                merged = dict(group[0])
                merged["text"] = line
                merged["size"] = max(
                    (float(record.get("size") or 0) for record in group),
                    default=0.0,
                )
                merged["bold"] = any(bool(record.get("bold")) for record in group)
                merged["sameRow"] = False
                styles[line_index] = merged
                record_index = end + 1
                matched = True
                break
        if matched:
            continue

        # Resynchronise after an unalignable line.
        for ahead in range(record_index + 1, min(total, record_index + 5)):
            if _normalize_ws(records[ahead]["text"]) == target:
                styles[line_index] = dict(records[ahead])
                record_index = ahead + 1
                break
    return styles, True
