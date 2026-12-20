"""Deterministic repair of PDF text-extraction artefacts.

Three defects are corrected here, all verified against rendered glyphs:

* custom symbol fonts whose character codes do not match Unicode
  (``MathTechnicalP01`` extracts ``!`` for ``<``, ``MathTechnicalP12``
  extracts ``b`` for ``β``, ``Universal-GreekwithMathPi`` extracts control
  bytes for ``≥``/``≤``);
* typographic ligatures (``ﬁ`` -> ``fi``);
* words hyphenated across a line break (``infec-\\ntion`` -> ``infection``).

The repair only rewrites extraction noise.  It never paraphrases: the same
characters are already what the page renders.
"""
from __future__ import annotations

import re
from typing import Any

import pymupdf

# Verified span text -> rendered glyph (rendered clip read at 8-16x zoom).
SYMBOL_GLYPHS: dict[tuple[str, str], str] = {
    ("MathTechnicalP01", "!"): "<",
    ("MathTechnicalP01", "1"): ">",
    ("MathTechnicalP03", "p"): "(",
    ("MathTechnicalP12", "b"): "β",
    ("Universal-GreekwithMathPi", "\x01"): "≥",
    ("Universal-GreekwithMathPi", "\x02"): "≤",
    ("Universal-GreekwithMathPi", "\x03"): "–",
    ("MathematicalPi-One", "\x01"): "≥",
    ("LucidaMath-Symbol", "∼"): "~",
}

LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "ft",
    "\ufb06": "st",
}
_SPACES = {"\u00a0": " ", "\u2009": " ", "\u202f": " ", "\u00ad": ""}
_CHAR_FIXES = {**LIGATURES, **_SPACES}

_COMPOUND_PREFIXES = frozenset(
    {
        "anti", "cross", "counter", "extra", "hyper", "hypo", "immuno",
        "inter", "intra", "macro", "micro", "multi", "non", "over", "peri",
        "post", "pre", "semi", "sub", "supra", "trans", "ultra", "under",
        "well", "self", "high", "low", "long", "short",
    }
)
_WORD_SUFFIXES = (
    "able", "ance", "ence", "ical", "sion", "tion", "ment", "ness", "ular",
    "ally", "ing", "ity", "ive", "ous", "ial", "ure", "ful", "less", "ed",
    "ly", "al",
)

_BREAK_HYPHEN = re.compile(r"([A-Za-z]+)-\n([a-z][A-Za-z,]*)")
_ANY_BREAK_HYPHEN = re.compile(r"-\n(?=[A-Za-z0-9(])")


def font_family(name: str) -> str:
    """Font names are often prefixed with a subset tag (``ABCDEF+Minion``)."""
    return (name or "").split("+")[-1].strip()


def fix_span(font: str, text: str) -> str:
    family = font_family(font)
    if not text:
        return ""
    return "".join(
        SYMBOL_GLYPHS.get((family, char), char) for char in text
    )


def _join_break(match: re.Match[str], vocab: set[str] | None) -> str:
    """Decide whether the hyphen at a line break belongs to the word."""
    left = match.group(1)
    right = match.group(2)
    if left.isupper() and len(left) >= 2:
        return f"{left}-{right}"
    if left.lower() in _COMPOUND_PREFIXES:
        return f"{left}-{right}"
    if right.endswith(_WORD_SUFFIXES):
        return left + right
    if len(left) >= 4 and vocab and left.lower() in vocab:
        return f"{left}-{right}"
    return left + right


def repair_text(text: str, vocab: set[str] | None = None) -> str:
    """Normalise ligatures/spaces and join words broken across lines."""
    if not text:
        return ""
    char_fixes: dict[str, str | int | None] = dict(_CHAR_FIXES)
    text = text.translate(str.maketrans(char_fixes))
    text = _BREAK_HYPHEN.sub(
        lambda match: _join_break(match, vocab), text
    )
    return _ANY_BREAK_HYPHEN.sub("-", text)


def document_vocabulary(pdf: pymupdf.Document) -> set[str]:
    """Standalone words used to tell compounds (``extended-spectrum``) from
    words broken across a line (``infec-\\ntion``)."""
    words: set[str] = set()
    for page_number in range(pdf.page_count):
        page = pdf.load_page(page_number)
        raw = page.get_text("text") or ""
        for word in re.findall(r"[A-Za-z]{2,}", raw):
            words.add(word.lower())
    return words


def _detect_column_layout(blocks: list[dict[str, Any]], page_width: float) -> str:
    """Detect if page uses single-column, two-column, or mixed layout.

    Returns 'single-column', 'two-column', or 'mixed'.
    """
    if not blocks:
        return "single-column"
    
    # Get horizontal positions of blocks
    x_positions = []
    for block in blocks:
        bbox = block.get("bbox") or []
        if len(bbox) >= 4:
            center_x = (bbox[0] + bbox[2]) / 2
            x_positions.append(center_x)
    
    if not x_positions:
        return "single-column"
    
    # Check if blocks cluster around two x-positions (two columns)
    midpoint = page_width / 2
    left_blocks = sum(1 for x in x_positions if x < midpoint - 20)
    right_blocks = sum(1 for x in x_positions if x > midpoint + 20)
    
    # If we have significant blocks on both sides, it's two-column
    if left_blocks >= 2 and right_blocks >= 2:
        return "two-column"
    if left_blocks > 0 and right_blocks > 0:
        return "mixed"
    return "single-column"


def _sort_blocks_by_columns(
    blocks: list[dict[str, Any]], page_width: float
) -> list[dict[str, Any]]:
    """Sort blocks for two-column layout: left column top-to-bottom, then right column.

    For single-column pages, returns blocks in original order.
    """
    if not blocks:
        return blocks
    
    midpoint = page_width / 2
    left_blocks = []
    right_blocks = []
    
    for block in blocks:
        bbox = block.get("bbox") or []
        if len(bbox) >= 4:
            center_x = (bbox[0] + bbox[2]) / 2
            if center_x < midpoint:
                left_blocks.append(block)
            else:
                right_blocks.append(block)
        else:
            left_blocks.append(block)
    
    # Sort each column by y-position (top to bottom)
    def sort_key(block):
        bbox = block.get("bbox") or []
        return bbox[1] if len(bbox) >= 4 else 0
    
    left_blocks.sort(key=sort_key)
    right_blocks.sort(key=sort_key)
    
    return left_blocks + right_blocks


def page_content(
    page: pymupdf.Page, vocab: set[str] | None = None
) -> tuple[str, list[dict[str, Any]]]:
    """Repaired page text plus text blocks, both built from one span pass.

    Rebuilding from the span tree is what makes font-aware repair possible:
    ``get_text("text")`` merges spans and loses the font name.
    """
    lines: list[str] = []
    blocks: list[dict[str, Any]] = []
    for block in page.get_text("dict").get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        block_lines: list[str] = []
        block_line_meta: list[dict[str, Any]] = []
        for line in block.get("lines", []):
            parts: list[str] = []
            max_size = 0.0
            line_bold = False
            line_font = ""
            for span in line.get("spans", []):
                font = str(span.get("font") or "")
                raw = str(span.get("text") or "")
                parts.append(fix_span(font, raw))
                try:
                    span_size = float(span.get("size") or 0.0)
                except (TypeError, ValueError):
                    span_size = 0.0
                if span_size > max_size:
                    max_size = span_size
                if not line_font and raw.strip():
                    line_font = font
                try:
                    flags = int(span.get("flags") or 0)
                except (TypeError, ValueError):
                    flags = 0
                if (flags & 16) or "bold" in font.lower():
                    line_bold = True
            fixed_line = "".join(parts)
            block_lines.append(fixed_line)
            block_line_meta.append(
                {
                    "text": repair_text(fixed_line, vocab),
                    "bbox": [float(value) for value in line.get("bbox") or []],
                    "size": max_size,
                    "bold": line_bold,
                    "font": line_font,
                }
            )
        block_text = repair_text("\n".join(block_lines), vocab)
        if block_text.strip():
            blocks.append(
                {
                    "bbox": [float(value) for value in block.get("bbox") or []],
                    "text": block_text,
                    "lines": block_line_meta,
                }
            )
        lines.extend(block_lines)
    
    # Handle two-column layout: sort blocks by column position
    rect = getattr(page, "rect", None)
    page_width = float(getattr(rect, "width", 612) or 612)  # default letter width
    layout = _detect_column_layout(blocks, page_width)
    if layout == "two-column":
        blocks = _sort_blocks_by_columns(blocks, page_width)
        # Rebuild page text in column order
        lines = []
        for block in blocks:
            lines.extend(block["text"].split("\n"))
    
    return repair_text("\n".join(lines), vocab).strip(), blocks


# Table extraction loses the font name, so the symbol-font mapping cannot be
# applied.  A bare "!" directly before a number never occurs in prose but is
# what MathTechnicalP01 extracts for "<" ("!20%" on page 4 of 50-2-133).
_TABLE_GLYPH_FIX = re.compile(r"!(?=\d)")


def repair_rows(
    rows: list[list[str]], vocab: set[str] | None = None
) -> list[list[str]]:
    return [
        [
            _TABLE_GLYPH_FIX.sub("<", repair_text(str(cell or "").strip(), vocab))
            for cell in row
        ]
        for row in rows
    ]

FIGURE_LARGE_AREA_RATIO = 0.08


def figure_info(
    image_bboxes: list[list[float]], page_width: float, page_height: float
) -> dict[str, Any]:
    """Summarise image coverage of a page for the ``figureAdjacent`` flag.

    ``largeImage`` is true when one image covers at least 8% of the page area
    (a figure or algorithm box) or the images together cover that much.
    """
    width = max(1.0, float(page_width))
    height = max(1.0, float(page_height))
    area = width * height
    total = 0.0
    count = 0
    large = False
    for bbox in image_bboxes:
        if len(bbox) < 4:
            continue
        try:
            x0, y0, x1, y1 = (float(value) for value in bbox[:4])
        except (TypeError, ValueError):
            continue
        covered = max(0.0, min(x1, width) - max(x0, 0.0)) * max(
            0.0, min(y1, height) - max(y0, 0.0)
        )
        if covered <= 0:
            continue
        count += 1
        total += covered
        if covered / area >= FIGURE_LARGE_AREA_RATIO:
            large = True
    ratio = min(1.0, total / area)
    return {
        "imageCount": count,
        "imageAreaRatio": round(ratio, 4),
        "largeImage": bool(large or ratio >= FIGURE_LARGE_AREA_RATIO),
    }


def page_figures(page: pymupdf.Page) -> dict[str, Any]:
    """Image coverage for one parsed page; never raises."""
    try:
        infos = page.get_image_info() or []
        bboxes = [list(info.get("bbox") or []) for info in infos]
        return figure_info(bboxes, float(page.rect.width), float(page.rect.height))
    except Exception:
        return {"imageCount": 0, "imageAreaRatio": 0.0, "largeImage": False}
