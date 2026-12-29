"""Deterministic, verbatim chunker for guideline pages.

The chunk text is never rewritten.  The chunker only chooses boundaries.  The
optional LLM enrichment from v1 is intentionally not used by default because it
is slow, expensive and must never be allowed to alter source text.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable
from typing import Any, Literal, overload

from app.rag import structure

MAX_TOKENS_DEFAULT = 400
WORDS_PER_TOKEN = 0.75
# Bump whenever chunk boundaries or chunk metadata semantics change. The value
# is stored on every chunk so a re-index can compare generations.
CHUNKER_VERSION = "2"
# Structure-first units (Phase C2) are a separate generation produced only
# when plan["chunkerStrategy"] == "structure_v3".
CHUNKER_VERSION_V3 = "3"
STRUCTURE_V3_STRATEGIES = frozenset({"structure_v3", "structure", "v3"})
# Alternative tokenizer-sized page chunkers (page_chunkers.py).
PAGE_CHUNKER_METHODS = frozenset({"whole_page", "related_pages", "tokenizer"})
PAGE_BOUNDED_V2_STRATEGY = "page_bounded_v2"
BOILERPLATE_BAND_RATIO = 0.12
BOILERPLATE_MIN_PAGES = 3
BOILERPLATE_PAGE_RATIO = 0.30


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
    # Reject footer/metadata patterns: copyright, URLs, download notices, page numbers
    if re.search(r"[©℗]", stripped):
        return False
    if re.search(r"https?://", stripped):
        return False
    if stripped.lower().startswith(("downloaded from", "©", "published by")):
        return False
    if stripped.lower() in {"title", "contents", "table of contents"}:
        return False
    if re.match(r"^\d{1,4}$", stripped):  # lone page number
        return False
    if stripped.endswith(":"):
        return True
    if stripped.isupper():
        # ALL CAPS but reject if it's just a short acronym or metadata
        if len(words) <= 2 and re.search(r"\d", stripped):  # "ESC 2023"
            return False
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


def _boilerplate_key(text: str) -> str:
    """Normalize a line for cross-page comparison (digits collapse)."""
    return re.sub(r"\d+", "#", normalize(text).lower())


def _page_height(page: dict[str, Any]) -> float:
    """Page height from extraction; infer from blocks or fall back to letter."""
    try:
        height = float(page.get("height") or 0)
    except (TypeError, ValueError):
        height = 0.0
    if height > 0:
        return height
    bottoms: list[float] = []
    for block in page.get("blocks") or []:
        bbox = block.get("bbox") or []
        if len(bbox) >= 4:
            try:
                bottoms.append(float(bbox[3]))
            except (TypeError, ValueError):
                continue
    if bottoms and max(bottoms) >= 200:
        return max(bottoms)
    return 792.0


def _is_boilerplate(line: str, keys: set[str]) -> bool:
    return bool(keys) and _boilerplate_key(line) in keys


def _detect_boilerplate(
    pages: list[dict[str, Any]],
    *,
    band_ratio: float,
    min_pages: int,
    page_ratio: float,
) -> set[str]:
    """Find repeated lines that sit mostly in a page's top or bottom band.

    A line qualifies when it occurs on at least
    ``max(min_pages, page_ratio * page_count)`` pages and a majority of those
    occurrences are in the top/bottom band. Digits are collapsed, so
    ``Page 1``/``Page 2`` share one key.
    """
    if not pages:
        return set()
    threshold = max(min_pages, math.ceil(page_ratio * len(pages)))
    occurrences: dict[str, set[int]] = {}
    band_occurrences: dict[str, set[int]] = {}
    for page in pages:
        page_number = int(page.get("page") or 0)
        height = _page_height(page)
        band = max(1.0, height * band_ratio)
        for block in page.get("blocks") or []:
            bbox = block.get("bbox") or []
            if len(bbox) < 4:
                continue
            try:
                center_y = (float(bbox[1]) + float(bbox[3])) / 2
            except (TypeError, ValueError):
                continue
            in_band = center_y <= band or center_y >= height - band
            for line in str(block.get("text") or "").splitlines():
                if not line.strip():
                    continue
                key = _boilerplate_key(line)
                if not key:
                    continue
                occurrences.setdefault(key, set()).add(page_number)
                if in_band:
                    band_occurrences.setdefault(key, set()).add(page_number)
    return {
        key
        for key, page_numbers in occurrences.items()
        if len(page_numbers) >= threshold
        and len(band_occurrences.get(key, set())) * 2 > len(page_numbers)
    }


def _without_boilerplate(text: str, keys: set[str]) -> str:
    """Drop boilerplate lines from a derived embedding input, never from text."""
    if not keys:
        return text
    lines = [line for line in text.splitlines() if not _is_boilerplate(line, keys)]
    return "\n".join(lines).strip()


def _only_boilerplate(lines: list[str], keys: set[str]) -> bool:
    meaningful = [line for line in lines if line.strip()]
    return bool(meaningful) and all(_is_boilerplate(line, keys) for line in meaningful)


def _merge_boilerplate_blocks(blocks: list[str], keys: set[str]) -> list[str]:
    """Keep boilerplate in the page's content chunk instead of a lone chunk.

    A header/footer-only block is joined to the next block (or the previous one
    when it is last). The lines and their order are preserved, so chunk text
    stays verbatim; only the boundary moves.
    """
    if not keys:
        return blocks
    merged: list[str] = []
    pending: list[str] = []
    for block in blocks:
        if _only_boilerplate(block.splitlines(), keys):
            pending.append(block)
            continue
        if pending:
            block = "\n".join([*pending, block])
            pending = []
        merged.append(block)
    if pending:
        if merged:
            merged[-1] = "\n".join([merged[-1], *pending])
        else:
            merged = pending
    return merged


HEADER_CONTENT_BASIC = "basic"
HEADER_CONTENT_STRUCTURED = "structured"


def normalize_header_content(value: Any) -> str:
    """Map the header-content setting to "basic" or "structured"."""
    text = str(value or "").strip().lower()
    if text in {"structured", "structure", "full"}:
        return HEADER_CONTENT_STRUCTURED
    return HEADER_CONTENT_BASIC


def context_header(
    document: dict[str, Any],
    chunk: dict[str, Any],
    *,
    content: str = HEADER_CONTENT_BASIC,
) -> str:
    """Short, deterministic context prepended to the embedded text.

    The stored chunk text stays verbatim; this header only exists so a row such
    as "Ceftriaxone 2 g IV q24h" is embedded with its guideline, section and
    page instead of alone. ``content="structured"`` additionally carries the
    sectionPath, recommendation number and strength for the C4 bake-off.
    """
    structured = normalize_header_content(content) == HEADER_CONTENT_STRUCTURED
    parts = [str(document.get("title") or document.get("fileName") or "Guideline")]
    society = str(document.get("society") or "").strip()
    if society:
        parts.append(society)
    year = document.get("year")
    if year:
        parts.append(str(year))
    version = str(document.get("version") or "").strip()
    if version:
        parts.append(f"v{version}")
    section_path = [
        str(part).strip()
        for part in (chunk.get("sectionPath") or [])
        if str(part).strip()
    ]
    if structured and section_path:
        parts.append(" > ".join(section_path))
    else:
        section = str(chunk.get("section") or "").strip()
        if section:
            parts.append(section)
    if structured:
        recommendation = chunk.get("recommendation")
        if recommendation is not None and str(recommendation).strip():
            parts.append(f"Rec {str(recommendation).strip()}")
        strength = chunk.get("grade") or chunk.get("strength")
        if strength is not None and str(strength).strip():
            parts.append(str(strength).strip())
    parts.append(f"p.{chunk.get('page')}")
    if chunk.get("table"):
        parts.append("table")
    return " · ".join(parts)


def embedding_text(chunk: dict[str, Any]) -> str:
    """Reranker input: header + optional semantics + verbatim text.

    Only the last segment is the source text; the first two are index-time
    annotations and are never shown as guideline evidence. Running headers and
    footers are omitted from this derived input; ``chunk["text"]`` is unchanged.
    """
    keys = set(chunk.get("boilerplateKeys") or [])
    text = _without_boilerplate(str(chunk.get("text") or "").strip(), keys)
    parts = [
        str(chunk.get("contextHeader") or "").strip(),
        str(chunk.get("semantic") or "").strip(),
        str(chunk.get("tableContext") or "").strip(),
        text,
    ]
    return "\n".join(part for part in parts if part)


def embedding_input(
    chunk: dict[str, Any],
    *,
    include_header: bool = True,
    include_semantic: bool = False,
) -> str:
    """Vector-search input: verbatim text, optionally header and semantics.

    The LLM summary stays out of the vector by default so generic clinical
    wording does not pull loosely related passages ahead of the verbatim match;
    ``include_semantic=True`` opts in for the Phase C3 bake-off. Running
    headers and footers are omitted from this derived input; stored text is
    unchanged.
    """
    keys = set(chunk.get("boilerplateKeys") or [])
    text = _without_boilerplate(str(chunk.get("text") or "").strip(), keys)
    header = str(chunk.get("contextHeader") or "").strip() if include_header else ""
    semantic = (
        str(chunk.get("semantic") or "").strip() if include_semantic else ""
    )
    table_context = str(chunk.get("tableContext") or "").strip()
    return "\n".join(part for part in (header, semantic, table_context, text) if part)


def is_verbatim(chunk_text: str, page_text: str) -> bool:
    chunk = normalize(chunk_text)
    page = normalize(page_text)
    return bool(chunk) and chunk in page


def _section_from_line(line: str) -> str:
    return line.strip().lstrip("#").strip().rstrip(":").strip()


def _merge_sections(
    block: str,
    previous: str | None,
    boilerplate_keys: set[str] | None = None,
) -> tuple[str, str | None]:
    keys = boilerplate_keys or set()
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    candidate = next((line for line in lines if not _is_boilerplate(line, keys)), "")
    if candidate and is_heading(candidate):
        section = _section_from_line(candidate) or previous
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


_REC_START = re.compile(r"(?m)^[ \t]*(\d{1,2})\.[ \t]*(?=\n|$|[A-Z])")
_GRADE = re.compile(r"\(([ABC])-(I{1,3}|IV|V)\)")


def _recommendation_segments(
    text: str,
) -> list[tuple[str, dict[str, Any] | None]]:
    """Split text at numbered recommendations that carry a grade.

    Guideline recommendations are written as ``N. <prose> (A-II).``.  Numbered
    lists without a grade (references, bullet alternatives) are left alone, so
    the split never guesses.  Every returned segment is a slice of the input,
    in order, so no text is dropped.
    """
    starts = list(_REC_START.finditer(text))
    if not starts:
        return [(text, None)]
    boundaries: list[tuple[int, dict[str, Any]]] = []
    for index, match in enumerate(starts):
        end = starts[index + 1].start() if index + 1 < len(starts) else len(text)
        grades = _GRADE.findall(text[match.start() : end])
        if grades:
            boundaries.append(
                (
                    match.start(),
                    {
                        "recommendation": int(match.group(1)),
                        "grade": f"{grades[-1][0]}-{grades[-1][1]}",
                    },
                )
            )
    if not boundaries:
        return [(text, None)]
    segments: list[tuple[str, dict[str, Any] | None]] = []
    preamble = text[: boundaries[0][0]].strip()
    if preamble:
        segments.append((preamble, None))
    for index, (start, meta) in enumerate(boundaries):
        end = (
            boundaries[index + 1][0] if index + 1 < len(boundaries) else len(text)
        )
        body = text[start:end].strip()
        if body:
            segments.append((body, meta))
    return segments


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
        different_recommendation = (
            chunk.get("recommendation") is not None
            and previous.get("recommendation") is not None
            and chunk["recommendation"] != previous["recommendation"]
        )
        if (
            not different_recommendation
            and (
                previous_tokens < min_tokens
                or current_tokens < min_tokens
                or heading_only
            )
            and (
                previous_tokens + current_tokens <= max_tokens or heading_only
            )
        ):
            previous["text"] = (
                previous["text"].rstrip() + "\n" + chunk["text"].lstrip()
            )
            keys = set(previous.get("boilerplateKeys") or []) | set(
                chunk.get("boilerplateKeys") or []
            )
            if keys:
                previous["boilerplateKeys"] = sorted(keys)
            if not previous.get("section") and chunk.get("section"):
                previous["section"] = chunk["section"]
            if not previous.get("sectionPath") and chunk.get("sectionPath"):
                previous["sectionPath"] = list(chunk["sectionPath"])
            if not previous.get("recommendation") and chunk.get("recommendation"):
                for key in ("recommendation", "grade", "recommendationPart"):
                    if chunk.get(key) is not None:
                        previous[key] = chunk[key]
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
    blocks: list[dict[str, Any]],
    table_bbox: list[float],
    boilerplate_keys: set[str] | None = None,
) -> str:
    keys = boilerplate_keys or set()
    candidates: list[str] = []
    for block in blocks:
        bbox = block.get("bbox") or []
        text = str(block.get("text") or "").strip()
        if len(bbox) < 4 or not text or _is_boilerplate(text, keys):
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


_TABLE_PAGE_MARKER = re.compile(
    r"^table\s*\(page\s*\d+\)(\s*\(continued\))?\s*$", re.IGNORECASE
)


def _content_key(text: str) -> str:
    """Case/punctuation-insensitive signature used for dedupe comparisons."""
    lowered = re.sub(r"[\W_]+", " ", str(text or "").lower())
    return normalize(lowered)


def _informative_cells(rows: list[list[str]]) -> int:
    """Cells that carry at least one letter or digit (dashes/blanks don't)."""
    return sum(
        1
        for row in rows
        for cell in row
        if re.search(r"\w", str(cell or ""))
    )


def _table_has_content(table: dict[str, Any]) -> bool:
    """True when extraction produced real cells, not a caption plus dashes.

    PyMuPDF splits large clinical tables into fragments and sometimes reports
    only the caption and an empty/dash cell. Those fragments carry no evidence
    and must not become table chunks (their blocks fall back to normal text).
    """
    rows = [
        [str(cell or "") for cell in row] for row in (table.get("rows") or [])
    ]
    if len(rows) < 2:
        return False
    return _informative_cells(rows[1:]) >= 2


def _prose_row(row: list[str]) -> bool:
    """A table "row" that is really a paragraph of recommendation prose."""
    text = " ".join(str(cell or "") for cell in row if cell)
    if len(text) < 400:
        return False
    return len(re.findall(r"[.!?]\s", text)) >= 3


def _prose_table(body: list[list[str]]) -> bool:
    """True when every populated row is prose, i.e. not a real table."""
    populated = [row for row in body if any(str(cell or "").strip() for cell in row)]
    return bool(populated) and all(_prose_row(row) for row in populated)


def _table_fingerprint(text: str) -> str:
    """Row content of a table chunk without page numbering or column separators.

    Used to drop a table chunk whose rows were already captured as normal text
    (PyMuPDF sometimes reports a block just outside the detected table bbox) and
    to collapse identical continuations repeated across pages.  When the body
    has no usable cells the caption itself is the fingerprint, so repeated
    "Table N ..." fragments are still collapsed.
    """
    lines = [line for line in str(text or "").splitlines() if line.strip()]
    lines = [line for line in lines if not _TABLE_PAGE_MARKER.match(line.strip())]
    caption = ""
    if lines and "|" in lines[0]:
        caption = lines[0]
        lines = lines[1:]
    cells = [cell for line in lines for cell in line.split("|")]
    key = _content_key(" ".join(cells))
    return key or _content_key(caption)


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

    def emit(text: str, *, table: bool = True) -> None:
        chunk: dict[str, Any] = {
            "page": page_number,
            "section": section if table else None,
            "text": text,
            "verbatim": True,
            "contentHash": content_hash(text),
            "planStrategy": strategy,
        }
        if table:
            chunk.update(
                {
                    "table": True,
                    "tableBBox": table_bbox,
                    "tableRows": len(rows),
                }
            )
        out.append(chunk)

    def add(group: list[list[str]]) -> None:
        if group and _informative_cells(group) == 0:
            # Continuation/fragment rows that only contain blanks and dashes.
            return
        text = _table_text(page_number, header, group)
        if len(group) <= 1 and _tok(text) > max_tokens:
            row_text = " ".join(cell for cell in group[0] if cell) if group else ""
            if group and _prose_row(group[0]):
                # PyMuPDF sometimes folds the footnote/recommendation prose at
                # the bottom of a page into the table. Emit it as body text so
                # the table caption is not repeated for each prose fragment.
                for window in _word_windows(row_text, max_tokens):
                    emit(window, table=False)
                return
            # A single extracted row can exceed the embedding limit. Split its
            # text while repeating a compact table header for context.
            base = f"Table (page {page_number}) (continued)\n"
            header_line = " | ".join(header)
            prefix = base
            if header_line and _tok(base + header_line + "\n") <= max_tokens // 2:
                prefix = base + header_line + "\n"
            budget = max(40, max_tokens - _tok(prefix))
            for window in _word_windows(row_text, budget):
                emit(prefix + window)
            if not group:
                emit(text)
            return
        emit(text)

    if not body:
        add([])
        return out

    if _prose_table(body):
        # PyMuPDF reported a text column/page as a table. Emit its rows as
        # ordinary body text so no "Table (page N)" caption is invented.
        text = "\n".join(
            " ".join(cell for cell in row if cell) for row in body
        )
        for window in _word_windows(text, max_tokens):
            emit(window, table=False)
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


def _merge_boilerplate_blocks_with_stacks(
    blocks: list[tuple[str, structure.SectionStack]],
    keys: set[str],
) -> list[tuple[str, structure.SectionStack]]:
    """Join boilerplate-only blocks to adjacent content, keeping its stack."""
    if not keys:
        return blocks
    merged: list[tuple[str, structure.SectionStack]] = []
    pending: list[str] = []
    for block, stack in blocks:
        if _only_boilerplate(block.splitlines(), keys):
            pending.append(block)
            continue
        if pending:
            block = "\n".join([*pending, block])
            pending = []
        merged.append((block, stack))
    if pending:
        if merged:
            last_block, last_stack = merged[-1]
            merged[-1] = ("\n".join([last_block, *pending]), last_stack)
        else:
            merged = [(block, structure.SectionStack()) for block in pending]
    return merged


def _split_page_structured(
    page_text: str,
    max_tokens: int,
    *,
    min_tokens: int,
    detect_headings: bool,
    overlap_tokens: int,
    boilerplate_keys: set[str],
    line_styles: list[dict[str, Any] | None] | None,
    has_font_data: bool | None,
    body_size: float | None,
    initial_stack: structure.SectionStack,
) -> tuple[list[dict[str, Any]], structure.SectionStack]:
    """Structure-enabled split path (Phase C1).

    Font-size/numbering headings update a persistent section stack.  Pages
    without font metadata use the old text heading heuristic but still emit
    ``sectionPath`` and carry the stack across pages.
    """
    keys = boilerplate_keys
    if has_font_data is None:
        has_font_data = bool(line_styles) and any(
            style is not None for style in (line_styles or [])
        )
    use_font = bool(has_font_data and line_styles is not None)
    body = (
        float(body_size) if body_size is not None else structure.DEFAULT_BODY_SIZE
    )
    lines = page_text.splitlines()

    heading_by_line: dict[int, tuple[int, str]] = {}
    if detect_headings:
        for index, line in enumerate(lines):
            if not line.strip() or _is_boilerplate(line, keys):
                continue
            if use_font:
                styles = line_styles or []
                style = styles[index] if index < len(styles) else None
                if style is None:
                    continue
                level = structure.heading_level(style, body)
            else:
                if not is_heading(line):
                    continue
                level = structure.heading_level(line, 0.0) or 1
            if level is None:
                continue
            heading_by_line[index] = (level, line)

    current_stack = initial_stack.copy()
    blocks: list[tuple[str, structure.SectionStack]] = []
    current_lines: list[str] = []
    for index, line in enumerate(lines):
        heading = heading_by_line.get(index)
        if heading is not None:
            if current_lines:
                text = "\n".join(current_lines).strip()
                if text:
                    blocks.append((text, current_stack.copy()))
                current_lines = []
            level, heading_line = heading
            current_stack = current_stack.copy()
            current_stack.push(
                level, _section_from_line(heading_line) or heading_line.strip()
            )
            current_lines = [line]
        else:
            current_lines.append(line)
    if current_lines:
        text = "\n".join(current_lines).strip()
        if text:
            blocks.append((text, current_stack.copy()))
    blocks = _merge_boilerplate_blocks_with_stacks(blocks, keys)

    out: list[dict[str, Any]] = []
    for block, block_stack in blocks:
        path = block_stack.path
        leaf = block_stack.leaf
        for segment, rec in _recommendation_segments(block):
            pieces: list[dict[str, Any]] = []
            if _tok(segment) <= max_tokens:
                pieces.append({"text": segment})
            else:
                buffer: list[str] = []
                for sentence in _sentences(segment):
                    if buffer and _tok(" ".join(buffer + [sentence])) > max_tokens:
                        pieces.append({"text": " ".join(buffer)})
                        buffer = [sentence]
                    else:
                        buffer.append(sentence)
                if buffer:
                    joined = " ".join(buffer)
                    if _tok(joined) > max_tokens:
                        for window in _word_windows(
                            joined, max_tokens, overlap_tokens
                        ):
                            pieces.append({"text": window})
                    else:
                        pieces.append({"text": joined})
            for position, piece in enumerate(pieces):
                piece["section"] = leaf
                piece["sectionPath"] = list(path)
                if rec:
                    piece["recommendation"] = rec["recommendation"]
                    piece["grade"] = rec["grade"]
                    if len(pieces) > 1:
                        piece["recommendationPart"] = position + 1
                out.append(piece)
    return _merge_small_chunks(out, min_tokens, max_tokens), current_stack


def _table_section_path(
    blocks: list[dict[str, Any]],
    table_bbox: list[float],
    boilerplate_keys: set[str],
    body_size: float,
    page_start_stack: structure.SectionStack,
) -> tuple[str, list[str]] | None:
    """Section leaf/path for a table from headings above it on the page."""
    stack = page_start_stack.copy()
    for block in blocks:
        block_bbox = block.get("bbox") or []
        if len(block_bbox) < 4:
            continue
        if float(block_bbox[3]) > float(table_bbox[1]) + 5:
            continue
        for record in structure.line_records_from_blocks([block]):
            text = str(record.get("text") or "")
            if not text.strip() or _is_boilerplate(text, boilerplate_keys):
                continue
            level = structure.heading_level(record, body_size)
            if level is not None:
                stack.push(level, _section_from_line(text) or text.strip())
    if stack.leaf:
        return stack.leaf, stack.path
    return None


@overload
def split_page(
    page_text: str,
    max_tokens: int = MAX_TOKENS_DEFAULT,
    *,
    min_tokens: int = 80,
    detect_headings: bool = True,
    overlap_tokens: int = 0,
    boilerplate_keys: set[str] | None = None,
    structure_enabled: bool = False,
    line_styles: list[dict[str, Any] | None] | None = None,
    has_font_data: bool | None = None,
    body_size: float | None = None,
    section_stack: Any = None,
    return_stack: Literal[False] = False,
) -> list[dict[str, Any]]: ...


@overload
def split_page(
    page_text: str,
    max_tokens: int = MAX_TOKENS_DEFAULT,
    *,
    min_tokens: int = 80,
    detect_headings: bool = True,
    overlap_tokens: int = 0,
    boilerplate_keys: set[str] | None = None,
    structure_enabled: bool = False,
    line_styles: list[dict[str, Any] | None] | None = None,
    has_font_data: bool | None = None,
    body_size: float | None = None,
    section_stack: Any = None,
    return_stack: Literal[True],
) -> tuple[list[dict[str, Any]], structure.SectionStack]: ...


def split_page(
    page_text: str,
    max_tokens: int = MAX_TOKENS_DEFAULT,
    *,
    min_tokens: int = 80,
    detect_headings: bool = True,
    overlap_tokens: int = 0,
    boilerplate_keys: set[str] | None = None,
    structure_enabled: bool = False,
    line_styles: list[dict[str, Any] | None] | None = None,
    has_font_data: bool | None = None,
    body_size: float | None = None,
    section_stack: Any = None,
    return_stack: bool = False,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], structure.SectionStack]:
    """Split one page into deterministic chunks with a section label.

    With ``structure_enabled`` font/numbering headings update a section stack
    and chunks also carry ``sectionPath``.  An optional initial
    ``section_stack`` carries across pages and ``return_stack=True`` returns
    ``(chunks, final_stack)``.  With the flag off the legacy path is unchanged.
    """
    keys = boilerplate_keys or set()
    initial_stack = structure.SectionStack.coerce(section_stack)
    if structure_enabled:
        chunks, final_stack = _split_page_structured(
            page_text,
            max_tokens,
            min_tokens=min_tokens,
            detect_headings=detect_headings,
            overlap_tokens=overlap_tokens,
            boilerplate_keys=keys,
            line_styles=line_styles,
            has_font_data=has_font_data,
            body_size=body_size,
            initial_stack=initial_stack,
        )
        if return_stack:
            return chunks, final_stack
        return chunks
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
    blocks = _merge_boilerplate_blocks(blocks, keys)

    out: list[dict[str, Any]] = []
    section: str | None = None
    for block in blocks:
        block, section = _merge_sections(block, section, keys)
        for segment, rec in _recommendation_segments(block):
            pieces: list[dict[str, Any]] = []
            if _tok(segment) <= max_tokens:
                pieces.append({"text": segment, "section": section})
            else:
                buffer: list[str] = []
                for sentence in _sentences(segment):
                    if buffer and _tok(" ".join(buffer + [sentence])) > max_tokens:
                        pieces.append({"text": " ".join(buffer), "section": section})
                        buffer = [sentence]
                    else:
                        buffer.append(sentence)
                if buffer:
                    joined = " ".join(buffer)
                    if _tok(joined) > max_tokens:
                        for window in _word_windows(
                            joined, max_tokens, overlap_tokens
                        ):
                            pieces.append({"text": window, "section": section})
                    else:
                        pieces.append({"text": joined, "section": section})
            for position, piece in enumerate(pieces):
                if rec:
                    piece["recommendation"] = rec["recommendation"]
                    piece["grade"] = rec["grade"]
                    if len(pieces) > 1:
                        piece["recommendationPart"] = position + 1
                out.append(piece)
    legacy_chunks = _merge_small_chunks(out, min_tokens, max_tokens)
    if return_stack:
        return legacy_chunks, initial_stack
    return legacy_chunks


@overload
def chunk_pages(
    pages: list[dict[str, Any]],
    max_tokens: int = MAX_TOKENS_DEFAULT,
    plan: dict[str, Any] | None = None,
    *,
    section_stack: Any = None,
    return_stack: Literal[False] = False,
    document: dict[str, Any] | None = None,
    count_tokens: Callable[[str], int] | None = None,
    embedder_limit: int | None = None,
) -> list[dict[str, Any]]: ...


@overload
def chunk_pages(
    pages: list[dict[str, Any]],
    max_tokens: int = MAX_TOKENS_DEFAULT,
    plan: dict[str, Any] | None = None,
    *,
    section_stack: Any = None,
    return_stack: Literal[True],
    document: dict[str, Any] | None = None,
    count_tokens: Callable[[str], int] | None = None,
    embedder_limit: int | None = None,
) -> tuple[list[dict[str, Any]], structure.SectionStack]: ...


def chunk_pages(
    pages: list[dict[str, Any]],
    max_tokens: int = MAX_TOKENS_DEFAULT,
    plan: dict[str, Any] | None = None,
    *,
    section_stack: Any = None,
    return_stack: bool = False,
    document: dict[str, Any] | None = None,
    count_tokens: Callable[[str], int] | None = None,
    embedder_limit: int | None = None,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], structure.SectionStack]:
    """Create chunks from [{page, text}] and validate each against its page.

    With ``plan["structureEnabled"]`` font/numbering headings update a
    persistent section stack and every chunk carries ``sectionPath``; an
    optional initial ``section_stack`` may be passed and ``return_stack=True``
    returns ``(chunks, final_stack)``.  The default (flag off) output is
    byte-identical to the pre-C1 chunker.

    With ``plan["chunkerStrategy"]`` set to a structure-v3 value the call is
    delegated to :func:`app.rag.chunk_units.build_units`, which returns
    rec/child/table/parent units sized with ``count_tokens`` against
    ``embedder_limit``.
    """
    plan = plan or {}
    chunker_strategy = (
        str(plan.get("chunkerStrategy") or PAGE_BOUNDED_V2_STRATEGY).strip().lower()
    )
    if chunker_strategy in PAGE_CHUNKER_METHODS:
        from app.rag import evidence_eligibility, page_chunkers

        units = page_chunkers.build_units(
            pages,
            method=chunker_strategy,
            plan=plan,
            document=document,
            count_tokens=count_tokens,
            embedder_limit=embedder_limit,
        )
        evidence_eligibility.annotate_units(units, pages)
        if return_stack:
            return units, structure.SectionStack.coerce(section_stack)
        return units
    if chunker_strategy in STRUCTURE_V3_STRATEGIES:
        from app.rag import chunk_units

        units = chunk_units.build_units(
            pages,
            plan=plan,
            max_tokens=max_tokens,
            document=document,
            count_tokens=count_tokens,
            embedder_limit=embedder_limit,
            page_by_page=bool(plan.get("pageByPage")),
        )
        from app.rag import evidence_eligibility

        evidence_eligibility.annotate_units(units, pages)
        if return_stack:
            return units, chunk_units.final_section_stack(units, section_stack)
        return units
    structure_enabled = bool(plan.get("structureEnabled", False))
    stack = structure.SectionStack.coerce(section_stack)
    body_size = structure.body_font_size(pages) if structure_enabled else None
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
    band_ratio = float(
        plan.get("boilerplateBandRatio") or BOILERPLATE_BAND_RATIO
    )
    min_boilerplate_pages = max(
        1, int(plan.get("boilerplateMinPages") or BOILERPLATE_MIN_PAGES)
    )
    boilerplate_page_ratio = float(
        plan.get("boilerplatePageRatio") or BOILERPLATE_PAGE_RATIO
    )
    boilerplate_keys = _detect_boilerplate(
        pages,
        band_ratio=band_ratio,
        min_pages=min_boilerplate_pages,
        page_ratio=boilerplate_page_ratio,
    )
    chunks: list[dict[str, Any]] = []
    seen_text: set[str] = set()
    seen_tables: set[str] = set()
    for page in pages:
        page_number = int(page["page"])
        if page_number in excluded:
            continue
        page_text = page.get("text", "")
        blocks = page.get("blocks") or []
        tables = page.get("tables") or []
        preserved_tables = [
            table for table in tables if preserve_tables and _table_has_content(table)
        ]
        table_bboxes = [
            table.get("bbox") or []
            for table in preserved_tables
            if len(table.get("bbox") or []) >= 4
        ]
        normal_text = page_text
        style_blocks = blocks
        use_tables = bool(table_bboxes and blocks)
        if use_tables:
            non_table_blocks = [
                block
                for block in blocks
                if not _inside_table(block.get("bbox") or [], table_bboxes)
            ]
            block_text = "\n".join(
                str(block.get("text") or "") for block in non_table_blocks
            ).strip()
            if block_text:
                normal_text = block_text
                style_blocks = non_table_blocks
            elif page_text.strip():
                normal_text = page_text
                style_blocks = blocks
                use_tables = bool(table_bboxes)
            else:
                normal_text = ""
                style_blocks = blocks
                use_tables = bool(table_bboxes)
        elif not normal_text.strip() and page_text.strip():
            normal_text = page_text

        page_start_stack = stack.copy()
        page_normals: list[dict[str, Any]] = []
        if structure_enabled:
            if normal_text.strip():
                line_styles, has_font_data = structure.align_page_styles(
                    style_blocks, normal_text
                )
            else:
                line_styles, has_font_data = [], False
            page_parts, stack = split_page(
                normal_text,
                max_tokens=max_tokens,
                min_tokens=min_tokens,
                detect_headings=detect_headings,
                overlap_tokens=overlap_tokens,
                boilerplate_keys=boilerplate_keys,
                structure_enabled=True,
                line_styles=line_styles,
                has_font_data=has_font_data,
                body_size=body_size,
                section_stack=page_start_stack,
                return_stack=True,
            )
        else:
            page_parts = split_page(
                normal_text,
                max_tokens=max_tokens,
                min_tokens=min_tokens,
                detect_headings=detect_headings,
                overlap_tokens=overlap_tokens,
                boilerplate_keys=boilerplate_keys,
            )
        for part in page_parts:
            text = part["text"].strip()
            if not text or _only_boilerplate(text.splitlines(), boilerplate_keys):
                # A chunk made only of running headers/footers carries no
                # evidence; skip it rather than emit an empty embedding input.
                continue
            dedupe_key = normalize(text)
            if dedupe_key in seen_text:
                continue
            seen_text.add(dedupe_key)
            chunk = {
                "page": page_number,
                "section": part["section"],
                "text": text,
                "verbatim": is_verbatim(text, normal_text),
                "contentHash": content_hash(text),
                "chunkerVersion": CHUNKER_VERSION,
                "planStrategy": strategy,
            }
            if "sectionPath" in part:
                chunk["sectionPath"] = list(part["sectionPath"] or [])
            boilerplate_lines = sorted(
                {
                    _boilerplate_key(line)
                    for line in text.splitlines()
                    if _is_boilerplate(line, boilerplate_keys)
                }
            )
            if boilerplate_lines:
                chunk["boilerplateKeys"] = boilerplate_lines
            for key in ("recommendation", "grade", "recommendationPart"):
                if part.get(key) is not None:
                    chunk[key] = part[key]
            chunks.append(chunk)
            page_normals.append(chunk)

        if use_tables:
            for table in preserved_tables:
                bbox = table.get("bbox") or []
                if len(bbox) < 4:
                    continue
                section = _table_section(blocks, bbox, boilerplate_keys)
                table_path: list[str] | None = None
                if structure_enabled:
                    resolved = _table_section_path(
                        blocks,
                        bbox,
                        boilerplate_keys,
                        body_size
                        if body_size is not None
                        else structure.DEFAULT_BODY_SIZE,
                        page_start_stack,
                    )
                    if resolved is not None:
                        section, table_path = resolved
                    else:
                        table_path = [section] if section else []
                for table_chunk in _table_chunks(
                    page_number=page_number,
                    table=table,
                    max_tokens=max_tokens,
                    section=section,
                    strategy=strategy,
                ):
                    fingerprint = _table_fingerprint(table_chunk["text"])
                    if fingerprint and (
                        fingerprint in seen_tables
                        or any(
                            fingerprint in _content_key(chunk["text"])
                            for chunk in page_normals
                        )
                    ):
                        continue
                    dedupe_key = _content_key(table_chunk["text"]) or normalize(
                        table_chunk["text"]
                    )
                    if dedupe_key in seen_text:
                        continue
                    seen_text.add(dedupe_key)
                    if fingerprint:
                        seen_tables.add(fingerprint)
                    if structure_enabled:
                        table_chunk["section"] = section
                        table_chunk["sectionPath"] = list(table_path or [])
                    chunks.append(table_chunk)

    for position, chunk in enumerate(chunks):
        chunk["chunkIndex"] = position
        chunk["chunkerVersion"] = CHUNKER_VERSION
    if not bool(plan.get("pageByPage")):
        chunks = _merge_cross_page_continuation(chunks, max_tokens)
    for position, chunk in enumerate(chunks):
        chunk["chunkIndex"] = position
        chunk["chunkerVersion"] = CHUNKER_VERSION
    if return_stack:
        return chunks, stack
    return chunks


def _merge_cross_page_continuation(
    chunks: list[dict[str, Any]], max_tokens: int
) -> list[dict[str, Any]]:
    """Merge chunks that end mid-sentence with the start of the next chunk.

    PDF paragraphs often continue across page boundaries. When a chunk ends
    without terminal punctuation and the next chunk starts with lowercase text
    from the same section, merge them to preserve sentence integrity.
    """
    if len(chunks) < 2:
        return chunks
    merged: list[dict[str, Any]] = []
    skip_next = False
    for i, chunk in enumerate(chunks):
        if skip_next:
            skip_next = False
            continue
        text = chunk["text"]
        if i + 1 >= len(chunks):
            merged.append(chunk)
            break
        next_chunk = chunks[i + 1]
        next_text = next_chunk["text"]
        ends_mid_sentence = not text.rstrip().endswith((".", "!", "?", ":", ";"))
        starts_lowercase = next_text and next_text[0].islower()
        same_section = (
            chunk.get("section") == next_chunk.get("section")
            and chunk.get("sectionPath") == next_chunk.get("sectionPath")
        )
        different_page = chunk.get("page") != next_chunk.get("page")
        combined_tokens = _tok(text + " " + next_text)
        if (
            ends_mid_sentence
            and starts_lowercase
            and same_section
            and different_page
            and combined_tokens <= max_tokens
        ):
            merged_chunk = dict(chunk)
            merged_chunk["text"] = text.rstrip() + " " + next_text.lstrip()
            merged_chunk["contentHash"] = content_hash(merged_chunk["text"])
            merged_chunk["verbatim"] = True
            keys = set(chunk.get("boilerplateKeys") or []) | set(
                next_chunk.get("boilerplateKeys") or []
            )
            if keys:
                merged_chunk["boilerplateKeys"] = sorted(keys)
            merged.append(merged_chunk)
            skip_next = True
        else:
            merged.append(chunk)
    for position, chunk in enumerate(merged):
        chunk["chunkIndex"] = position
    return merged
