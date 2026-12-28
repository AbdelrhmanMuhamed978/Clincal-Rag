"""Structure-first retrieval units for chunker v3 (Phase C2).

Behind ``CHUNKER_STRATEGY=structure_v3`` the chunker stops emitting
page-bounded chunks and instead builds retrieval units that match how
guidelines are written:

``rec``
    One recommendation statement (number + grade/strength when present),
    located by a deterministic adapter in :mod:`app.rag.rec_adapters`.
``child``
    A paragraph-group inside a section for text that is not a
    recommendation, packed towards ``CHUNK_TARGET_TOKENS``.
``table``
    The existing table chunking (header repeated for each row group),
    grouped with the real embedder token counter.
``parent``
    The full subsection text (heading line + its body), at most
    ``PARENT_MAX_TOKENS`` (800) and split on paragraph boundaries.  Stored
    once, not embedded; content units point to it with ``parentId``.

Every rec/child/table unit carries ``parentId``, ``sectionPath``,
``pageStart``, ``pageEnd``, ``bboxes``, ``boundaryReason`` and QA ``flags``.
All non-table text is a contiguous verbatim substring of the concatenated
page text; ``verbatim`` is verified with :func:`app.rag.chunker.is_verbatim`.

Size limits use the real embedder tokenizer (``count_tokens``) and the real
embedder limit: no embeddable unit's embedding input may exceed
``embedder_limit``.  Text is split at sentence boundaries (word windows as a
last resort) before that limit can be reached.
"""
from __future__ import annotations

import bisect
import re
from collections.abc import Callable
from typing import Any

from app.rag import embed_tokens, rec_adapters, structure

CHUNKER_VERSION_V3 = "3"
DEFAULT_TARGET_TOKENS = 220
DEFAULT_CHILD_MIN_TOKENS = 150
DEFAULT_CHILD_MAX_TOKENS = 300
DEFAULT_REC_MAX_TOKENS = 200
DEFAULT_PARENT_MAX_TOKENS = 800
DEFAULT_HEADER_BUDGET_TOKENS = 48
STRUCTURED_HEADER_EXTRA_TOKENS = 24
DEFAULT_OVERLAP_SENTENCES = 1
MIN_UNIT_TOKENS = 8

_LIST_START_RE = re.compile(
    r"^\s*(?:[\u2022\u00b7\u25aa\u25e6\u2023*\-]\s+|\d{1,2}[.)]\s+)"
)
_FIGURE_CAPTION_RE = re.compile(
    r"(?m)^[ \t]*(?:figure|fig\.?|algorithm|box)\s+\d+[A-Za-z]?\b",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"\S+")
_PARAGRAPH_GAP_RATIO = 0.9


def _clean_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _word_windows(
    text: str,
    start: int,
    end: int,
    max_tokens: int,
    count: Callable[[str], int],
) -> list[tuple[int, int]]:
    """Split ``text[start:end]`` at word boundaries into <= ``max_tokens``."""
    words = [
        (match.start(), match.end()) for match in _WORD_RE.finditer(text, start, end)
    ]
    if not words:
        return []
    spans: list[tuple[int, int]] = []
    window_start, window_end = words[0]
    for word_start, word_end in words[1:]:
        if count(text[window_start:word_end]) <= max_tokens:
            window_end = word_end
            continue
        spans.append((window_start, window_end))
        window_start, window_end = word_start, word_end
    spans.append((window_start, window_end))
    return spans


def _split_to_limit(
    text: str,
    start: int,
    end: int,
    max_tokens: int,
    count: Callable[[str], int],
) -> list[tuple[int, int]]:
    """Sentence-aligned pieces <= ``max_tokens``; word windows as last resort."""
    if count(text[start:end]) <= max_tokens:
        return [(start, end)]
    sentences = rec_adapters.sentence_spans(text[start:end])
    pieces: list[tuple[int, int]] = []
    current: tuple[int, int] | None = None
    for rel_start, rel_end in sentences:
        abs_start, abs_end = start + rel_start, start + rel_end
        if current is None:
            current = (abs_start, abs_end)
        elif count(text[current[0] : abs_end]) <= max_tokens:
            current = (current[0], abs_end)
        else:
            pieces.append(current)
            current = (abs_start, abs_end)
    if current is not None:
        pieces.append(current)
    if not pieces:
        return _word_windows(text, start, end, max_tokens, count)
    out: list[tuple[int, int]] = []
    for piece_start, piece_end in pieces:
        if count(text[piece_start:piece_end]) <= max_tokens:
            out.append((piece_start, piece_end))
        else:
            out.extend(_word_windows(text, piece_start, piece_end, max_tokens, count))
    return out


def _line_bbox(
    style: dict[str, Any] | None, blocks: list[dict[str, Any]], line: str
) -> list[float]:
    if style is not None:
        bbox = style.get("bbox") or []
        if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            return [float(value) for value in bbox[:4]]
    target = " ".join(line.split())
    if not target:
        return []
    for block in blocks:
        for record in block.get("lines") or []:
            if not isinstance(record, dict):
                continue
            if " ".join(str(record.get("text") or "").split()) == target:
                bbox = record.get("bbox") or []
                if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
                    return [float(value) for value in bbox[:4]]
    return []


def _page_has_figure(page: dict[str, Any]) -> bool:
    info = page.get("figures")
    if isinstance(info, dict):
        try:
            ratio = float(info.get("imageAreaRatio") or 0.0)
        except (TypeError, ValueError):
            ratio = 0.0
        if info.get("largeImage") or ratio >= 0.08:
            return True
    return bool(_FIGURE_CAPTION_RE.search(str(page.get("text") or "")))


def _page_layout(
    page: dict[str, Any], *, preserve_tables: bool
) -> dict[str, Any]:
    """Mirror the v2 page layout decision without changing it."""
    from app.rag import chunker

    page_text = str(page.get("text") or "")
    blocks = page.get("blocks") or []
    tables = page.get("tables") or []
    preserved_tables = [
        table
        for table in tables
        if preserve_tables and chunker._table_has_content(table)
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
            if not chunker._inside_table(block.get("bbox") or [], table_bboxes)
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
    return {
        "normal_text": normal_text,
        "style_blocks": style_blocks,
        "all_blocks": blocks,
        "tables": preserved_tables,
        "use_tables": use_tables,
    }


def _line_index_for_offset(starts: list[int], offset: int) -> int:
    index = bisect.bisect_right(starts, offset) - 1
    return max(0, min(index, len(starts) - 1))


def _unit_locations(
    lines: list[dict[str, Any]], starts: list[int], start: int, end: int
) -> dict[str, Any]:
    if not lines:
        return {
            "pageStart": 1,
            "pageEnd": 1,
            "bboxes": [],
            "sectionPath": [],
            "section": None,
            "headingFontDisagreement": False,
        }
    first = _line_index_for_offset(starts, start)
    last = _line_index_for_offset(starts, max(start, end - 1))
    first_line = lines[first]
    last_line = lines[last]
    bboxes: list[list[float]] = []
    seen: set[tuple[float, ...]] = set()
    for index in range(first, last + 1):
        bbox = lines[index].get("bbox") or []
        if len(bbox) < 4:
            continue
        key = tuple(round(float(value), 2) for value in bbox[:4])
        if key in seen:
            continue
        seen.add(key)
        bboxes.append([float(value) for value in bbox[:4]])
        if len(bboxes) >= 80:
            break
    return {
        "pageStart": int(first_line["page"]),
        "pageEnd": int(last_line["page"]),
        "bboxes": bboxes,
        "sectionPath": list(first_line["path"]),
        "section": first_line["leaf"],
        "headingFontDisagreement": bool(first_line["disagreement"]),
    }


def _paragraph_breaks(lines: list[dict[str, Any]]) -> list[int]:
    """Indices into ``lines`` where a new paragraph starts (first is 0)."""
    starts = [0]
    heights = [
        float(line["bbox"][3]) - float(line["bbox"][1])
        for line in lines
        if len(line.get("bbox") or []) >= 4
        and float(line["bbox"][3]) > float(line["bbox"][1])
    ]
    heights.sort()
    median_height = heights[len(heights) // 2] if heights else 0.0
    for index in range(1, len(lines)):
        previous = lines[index - 1]
        current = lines[index]
        text = str(current.get("text") or "")
        if not text.strip():
            continue
        if not str(previous.get("text") or "").strip():
            starts.append(index)
            continue
        if _LIST_START_RE.match(text):
            starts.append(index)
            continue
        previous_bbox = previous.get("bbox") or []
        current_bbox = current.get("bbox") or []
        if (
            median_height > 0
            and previous["page"] == current["page"]
            and len(previous_bbox) >= 4
            and len(current_bbox) >= 4
        ):
            gap = float(current_bbox[1]) - float(previous_bbox[3])
            if gap > _PARAGRAPH_GAP_RATIO * median_height:
                starts.append(index)
    return starts


def _line_span_groups(
    lines: list[dict[str, Any]],
    start_line: int,
    end_line: int,
    *,
    max_tokens: int,
    count: Callable[[str], int],
    text: str,
) -> list[tuple[int, int]]:
    """Group lines ``start_line..end_line`` at paragraph boundaries <= max."""
    subset = lines[start_line : end_line + 1]
    breaks = _paragraph_breaks(subset)
    paragraphs: list[tuple[int, int]] = []
    for position, rel_start in enumerate(breaks):
        abs_start = start_line + rel_start
        abs_end = (
            start_line + breaks[position + 1] - 1
            if position + 1 < len(breaks)
            else end_line
        )
        while abs_end >= abs_start and not str(
            lines[abs_end].get("text") or ""
        ).strip():
            abs_end -= 1
        while abs_start <= abs_end and not str(
            lines[abs_start].get("text") or ""
        ).strip():
            abs_start += 1
        if abs_start <= abs_end:
            paragraphs.append((abs_start, abs_end))
    pieces: list[tuple[int, int]] = []
    current_start: int | None = None
    current_end: int | None = None
    for p_start, p_end in paragraphs:
        span_start = lines[p_start]["start"]
        span_end = lines[p_end]["end"]
        if count(text[span_start:span_end]) > max_tokens:
            if current_start is not None and current_end is not None:
                pieces.append((current_start, current_end))
                current_start = current_end = None
            pieces.extend(_split_to_limit(text, span_start, span_end, max_tokens, count))
            continue
        if current_start is None:
            current_start, current_end = span_start, span_end
        elif count(text[current_start:span_end]) <= max_tokens:
            current_end = span_end
        else:
            if current_end is not None:
                pieces.append((current_start, current_end))
            current_start, current_end = span_start, span_end
    if current_start is not None and current_end is not None:
        pieces.append((current_start, current_end))
    return pieces


def _body_runs(
    raw_lines: list[dict[str, Any]], line_indices: list[int]
) -> list[tuple[int, int]]:
    """Maximal body runs; interior boilerplate lines stay for contiguity."""
    runs: list[tuple[int, int]] = []
    current: list[int] = []
    pending_boilerplate: list[int] = []
    for index in line_indices:
        line = raw_lines[index]
        if line["is_heading"]:
            if current:
                runs.append(
                    (raw_lines[current[0]]["start"], raw_lines[current[-1]]["end"])
                )
                current = []
            pending_boilerplate = []
            continue
        if line["boilerplate"]:
            if current:
                pending_boilerplate.append(index)
            continue
        if pending_boilerplate:
            current.extend(pending_boilerplate)
            pending_boilerplate = []
        current.append(index)
    if current:
        runs.append((raw_lines[current[0]]["start"], raw_lines[current[-1]]["end"]))
    return runs


def _build_units_per_page(
    pages: list[dict[str, Any]],
    *,
    plan: dict[str, Any],
    max_tokens: int,
    document: dict[str, Any] | None,
    count_tokens: Callable[[str], int] | None,
    embedder_limit: int | None,
) -> list[dict[str, Any]]:
    """Option A: structure_v3 units with pages as a hard boundary.

    Each page is cut independently with the same deterministic rules, so every
    unit has ``pageStart == pageEnd == page`` and no unit contains text from
    two pages. Document-wide boilerplate detection and the recommendation
    grade adapter are computed once over all pages and reused per page.
    Section labels carry forward to continuation pages (labels only, never
    text); parent keys are remapped so they stay unique across pages.
    """
    from app.rag import chunker

    excluded = {
        int(value) for value in (plan.get("excludePages") or []) if int(value) > 0
    }
    ordered = [
        page
        for page in sorted(pages, key=lambda item: int(item.get("page") or 0))
        if int(page["page"]) not in excluded
    ]
    if not ordered:
        return []
    boilerplate_keys = chunker._detect_boilerplate(
        ordered,
        band_ratio=float(
            plan.get("boilerplateBandRatio") or chunker.BOILERPLATE_BAND_RATIO
        ),
        min_pages=max(
            1, int(plan.get("boilerplateMinPages") or chunker.BOILERPLATE_MIN_PAGES)
        ),
        page_ratio=float(
            plan.get("boilerplatePageRatio") or chunker.BOILERPLATE_PAGE_RATIO
        ),
    )
    adapter = rec_adapters.select_adapter(
        "\n".join(str(page.get("text") or "") for page in ordered),
        suggested=plan.get("gradeSystem"),
    ).adapter
    child_plan = {
        **plan,
        "excludePages": [],
        "pageByPage": False,
        "boilerplateKeys": sorted(boilerplate_keys),
    }
    units: list[dict[str, Any]] = []
    next_parent = 0
    local_keys: dict[str, str] = {}

    def remap(key: str) -> str:
        nonlocal next_parent
        mapped = local_keys.get(key)
        if mapped is None:
            mapped = f"p{next_parent}"
            next_parent += 1
            local_keys[key] = mapped
        return mapped

    last_section: str | None = None
    last_path: list[str] = []
    for page in ordered:
        page_number = int(page["page"])
        local_keys.clear()
        page_units = build_units(
            [page],
            plan=child_plan,
            max_tokens=max_tokens,
            document=document,
            count_tokens=count_tokens,
            embedder_limit=embedder_limit,
            adapter=adapter,
            boilerplate_keys=boilerplate_keys,
        )
        previous_section = last_section
        previous_path = last_path
        page_last_section: str | None = None
        page_last_path: list[str] = []
        for unit in page_units:
            old_key = unit.get("parentKey")
            if old_key is not None:
                unit["parentKey"] = remap(str(old_key))
            old_parent = unit.get("parentId")
            if old_parent is not None:
                unit["parentId"] = remap(str(old_parent))
            if not unit.get("section") and previous_section:
                unit["section"] = previous_section
                if previous_path:
                    unit["sectionPath"] = list(previous_path)
            if unit.get("section"):
                page_last_section = str(unit["section"])
                page_last_path = list(unit.get("sectionPath") or [])
            unit["page"] = page_number
            unit["pageStart"] = page_number
            unit["pageEnd"] = page_number
            unit["planStrategy"] = "page_by_page"
        if page_last_section is not None:
            last_section = page_last_section
            last_path = page_last_path
        units.extend(page_units)
    for position, unit in enumerate(units):
        unit["chunkIndex"] = position
    return units


def build_units(
    pages: list[dict[str, Any]],
    *,
    plan: dict[str, Any] | None = None,
    max_tokens: int = 500,
    document: dict[str, Any] | None = None,
    count_tokens: Callable[[str], int] | None = None,
    embedder_limit: int | None = None,
    page_by_page: bool = False,
    adapter: Any | None = None,
    boilerplate_keys: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Build rec/child/table/parent units for a document (chunker v3).

    With ``page_by_page=True`` pages are a hard boundary: each page is cut
    independently and no unit may contain text from two pages (Option A).
    """
    from app.rag import chunker

    plan = dict(plan or {})
    if page_by_page:
        return _build_units_per_page(
            pages,
            plan=plan,
            max_tokens=max_tokens,
            document=document,
            count_tokens=count_tokens,
            embedder_limit=embedder_limit,
        )
    count = count_tokens or embed_tokens.estimate_tokens
    if embedder_limit is None:
        embedder_limit = int(
            plan.get("embedderLimit") or embed_tokens.DEFAULT_MAX_SEQ_LENGTH
        )
    limit = max(32, int(embedder_limit))
    target = max(
        MIN_UNIT_TOKENS,
        min(int(plan.get("targetTokens") or DEFAULT_TARGET_TOKENS), limit),
    )
    child_min = max(0, int(plan.get("childMinTokens", DEFAULT_CHILD_MIN_TOKENS)))
    child_max = max(
        target,
        min(int(plan.get("childMaxTokens") or DEFAULT_CHILD_MAX_TOKENS), limit),
    )
    rec_max = max(
        MIN_UNIT_TOKENS,
        min(int(plan.get("recMaxTokens") or DEFAULT_REC_MAX_TOKENS), limit),
    )
    parent_max = max(64, int(plan.get("parentMaxTokens") or DEFAULT_PARENT_MAX_TOKENS))
    overlap_sentences = max(
        0, int(plan.get("overlapSentences", DEFAULT_OVERLAP_SENTENCES))
    )
    header_budget = int(plan.get("headerBudgetTokens", DEFAULT_HEADER_BUDGET_TOKENS))
    header_content = chunker.normalize_header_content(
        plan.get("embeddingHeaderContent", "basic")
    )
    excluded = {
        int(value) for value in (plan.get("excludePages") or []) if int(value) > 0
    }
    detect_headings = bool(plan.get("detectHeadings", True))
    preserve_tables = bool(plan.get("preserveTables", True))
    strategy_label = str(plan.get("strategy") or "page_bounded")
    if boilerplate_keys is None:
        boilerplate_keys = chunker._detect_boilerplate(
            pages,
            band_ratio=float(
                plan.get("boilerplateBandRatio") or chunker.BOILERPLATE_BAND_RATIO
            ),
            min_pages=max(
                1, int(plan.get("boilerplateMinPages") or chunker.BOILERPLATE_MIN_PAGES)
            ),
            page_ratio=float(
                plan.get("boilerplatePageRatio") or chunker.BOILERPLATE_PAGE_RATIO
            ),
        )
    body_size = structure.body_font_size(pages)
    ordered_pages = sorted(pages, key=lambda page: int(page.get("page") or 0))

    # ---- stream, line records -------------------------------------------
    stream = ""
    page_layouts: dict[int, dict[str, Any]] = {}
    page_figure: dict[int, bool] = {}
    raw_lines: list[dict[str, Any]] = []
    for page in ordered_pages:
        page_number = int(page["page"])
        if page_number in excluded:
            continue
        layout = _page_layout(page, preserve_tables=preserve_tables)
        page_layouts[page_number] = layout
        page_figure[page_number] = _page_has_figure(page)
        normal_text = layout["normal_text"]
        page_start_offset = len(stream)
        text_lines = normal_text.splitlines()
        line_styles, has_font_data = structure.align_page_styles(
            layout["style_blocks"], normal_text
        )
        relative = 0
        for line_index, line in enumerate(text_lines):
            style = line_styles[line_index] if line_index < len(line_styles) else None
            start = page_start_offset + relative
            end = start + len(line)
            relative = end - page_start_offset + 1
            is_boilerplate = bool(line.strip()) and chunker._is_boilerplate(
                line, boilerplate_keys
            )
            level: int | None = None
            disagreement = False
            if detect_headings and line.strip() and not is_boilerplate:
                if has_font_data and style is not None:
                    level = structure.heading_level(style, body_size)
                    if level is not None:
                        disagreement = structure.numbering_font_disagreement(
                            style, body_size
                        )
                elif not has_font_data and chunker.is_heading(line):
                    level = structure.heading_level(line, 0.0) or 1
            raw_lines.append(
                {
                    "text": line,
                    "page": page_number,
                    "start": start,
                    "end": end,
                    "is_heading": level is not None,
                    "level": level,
                    "boilerplate": is_boilerplate,
                    "bbox": _line_bbox(style, layout["style_blocks"], line),
                    "disagreement": disagreement,
                }
            )
        stream += normal_text + "\n"

    # ---- heading stack + subsections ------------------------------------
    stack = structure.SectionStack()
    heading_disagreement = False
    subsections: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    page_start_sub: dict[int, int | None] = {}
    page_start_stack: dict[int, structure.SectionStack] = {}
    heading_line_to_sub: dict[int, int] = {}
    seen_pages: set[int] = set()
    for index, line in enumerate(raw_lines):
        page_number = line["page"]
        if page_number not in seen_pages:
            seen_pages.add(page_number)
            page_start_sub[page_number] = (
                current["index"] if current is not None else None
            )
            page_start_stack[page_number] = stack.copy()
        if line["is_heading"]:
            stack.push(
                int(line["level"]),
                chunker._section_from_line(line["text"]) or line["text"].strip(),
            )
            heading_disagreement = bool(line["disagreement"])
            line["path"] = stack.path
            line["leaf"] = stack.leaf
            line["disagreement"] = heading_disagreement
            current = {
                "index": len(subsections),
                "lines": [index],
                "heading_line": index,
                "path": list(stack.path),
                "leaf": stack.leaf,
                "disagreement": heading_disagreement,
                "page": page_number,
                "y": float((line.get("bbox") or [0, 0])[1]),
            }
            subsections.append(current)
            heading_line_to_sub[index] = current["index"]
            continue
        line["path"] = stack.path
        line["leaf"] = stack.leaf
        line["disagreement"] = heading_disagreement
        if line["boilerplate"]:
            if current is not None:
                current["lines"].append(index)
            continue
        if current is None:
            current = {
                "index": len(subsections),
                "lines": [],
                "heading_line": None,
                "path": list(stack.path),
                "leaf": stack.leaf,
                "disagreement": heading_disagreement,
                "page": page_number,
                "y": float((line.get("bbox") or [0, 0])[1]),
            }
            subsections.append(current)
        current["lines"].append(index)

    # ---- attach tables to subsections -----------------------------------
    table_jobs: list[dict[str, Any]] = []
    for page in ordered_pages:
        page_number = int(page["page"])
        page_layout = page_layouts.get(page_number)
        if page_layout is None or not page_layout["use_tables"]:
            continue
        page_lines = [
            (index, line)
            for index, line in enumerate(raw_lines)
            if line["page"] == page_number
        ]
        for table in page_layout["tables"]:
            bbox = table.get("bbox") or []
            if len(bbox) < 4:
                continue
            table_top = float(bbox[1])
            sub_index: int | None = None
            anchor_offset: int | None = None
            for index, line in page_lines:
                line_bbox = line.get("bbox") or []
                if (
                    line["is_heading"]
                    and len(line_bbox) >= 4
                    and float(line_bbox[3]) <= table_top + 5
                ):
                    sub_index = heading_line_to_sub.get(index, sub_index)
            if sub_index is None:
                sub_index = page_start_sub.get(page_number)
            if sub_index is not None:
                for _index, line in page_lines:
                    line_bbox = line.get("bbox") or []
                    if len(line_bbox) >= 4 and float(line_bbox[3]) <= table_top + 5:
                        anchor_offset = line["start"]
            if sub_index is None:
                current = {
                    "index": len(subsections),
                    "lines": [],
                    "heading_line": None,
                    "path": [],
                    "leaf": None,
                    "disagreement": False,
                    "page": page_number,
                    "y": table_top,
                }
                subsections.append(current)
                sub_index = current["index"]
            table_context = _table_context_for(page_layout, table, bbox)
            table_jobs.append(
                {
                    "page": page_number,
                    "table": table,
                    "bbox": [float(value) for value in bbox[:4]],
                    "subsection": sub_index,
                    "anchor": anchor_offset,
                    "tableContext": table_context,
                }
            )

    # ---- runs + adapter selection ----------------------------------------
    subsection_runs: dict[int, list[tuple[int, int]]] = {}
    body_run_texts: list[str] = []
    for subsection in subsections:
        runs = _body_runs(raw_lines, subsection["lines"])
        subsection_runs[subsection["index"]] = runs
        for run_start, run_end in runs:
            body_run_texts.append(stream[run_start:run_end])
    if adapter is None:
        selection = rec_adapters.select_adapter(
            "\n".join(body_run_texts), suggested=plan.get("gradeSystem")
        )
        adapter = selection.adapter

    # ---- per-unit text limit (embedder limit minus header reserve) -------
    reserve_cache: dict[tuple[str | None, int], int] = {}

    def reserve_for(leaf: str | None, page: int) -> int:
        key = (leaf, page)
        cached = reserve_cache.get(key)
        if cached is not None:
            return cached
        if document is not None:
            header = chunker.context_header(
                document,
                {"section": leaf, "page": page},
                content=header_content,
            )
            value = count(header + "\n") + 1
        else:
            value = header_budget
        if header_content == chunker.HEADER_CONTENT_STRUCTURED:
            # The stored structured header also carries sectionPath, the
            # recommendation number and strength; reserve room so the unit
            # still fits the embedder limit after the header is prepended.
            value += STRUCTURED_HEADER_EXTRA_TOKENS
        reserve_cache[key] = value
        return value

    def text_limit_for(leaf: str | None, page: int) -> int:
        return max(MIN_UNIT_TOKENS, limit - reserve_for(leaf, page))

    def figure_adjacent(page_start: int, page_end: int) -> bool:
        return any(
            page_figure.get(page, False) for page in range(page_start, page_end + 1)
        )

    line_starts = [line["start"] for line in raw_lines]

    def base_unit(
        *,
        unit_type: str,
        text: str,
        start: int,
        end: int,
        boundary_reason: str,
        parent_key: str | None,
        location: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if location is None:
            location = _unit_locations(raw_lines, line_starts, start, end)
        leaf = location["section"]
        page_start = int(location["pageStart"])
        page_end = int(location["pageEnd"])
        unit_text = text.strip()
        embeddable = unit_type != "parent"
        return {
            "unitType": unit_type,
            "text": unit_text,
            "page": page_start,
            "pageStart": page_start,
            "pageEnd": page_end,
            "section": leaf,
            "sectionPath": list(location["sectionPath"]),
            "bboxes": list(location["bboxes"]),
            "boundaryReason": boundary_reason,
            "parentId": parent_key,
            "parentKey": parent_key,
            "verbatim": chunker.is_verbatim(unit_text, stream),
            "textSource": "page",
            "contentHash": chunker.content_hash(unit_text),
            "chunkerVersion": CHUNKER_VERSION_V3,
            "planStrategy": strategy_label,
            "flags": {
                "figureAdjacent": figure_adjacent(page_start, page_end),
                "headingFontDisagreement": bool(
                    location["headingFontDisagreement"]
                ),
                "gradeMissing": False,
                "overLimit": embeddable
                and count(unit_text) > text_limit_for(leaf, page_start),
            },
        }

    # ---- build per subsection -------------------------------------------
    parent_units: list[dict[str, Any]] = []
    content_units: list[dict[str, Any]] = []
    table_by_subsection: dict[int, list[dict[str, Any]]] = {}
    for job in table_jobs:
        table_by_subsection.setdefault(int(job["subsection"]), []).append(job)
    next_parent_key = 0

    def make_parent(
        *,
        text: str,
        start: int,
        end: int,
        boundary_reason: str,
        location: dict[str, Any],
        text_source: str = "page",
    ) -> tuple[str, int, int]:
        nonlocal next_parent_key
        key = f"p{next_parent_key}"
        next_parent_key += 1
        unit = base_unit(
            unit_type="parent",
            text=text,
            start=start,
            end=end,
            boundary_reason=boundary_reason,
            parent_key=None,
            location=location,
        )
        unit["parentKey"] = key
        unit["parentId"] = None
        unit["bboxes"] = []
        unit["textSource"] = text_source
        if text_source == "table_cells":
            # Synthesized table text ("Table (page N)\nheader | ...") is built
            # from extracted cells, not a page substring (same rule as v2).
            unit["verbatim"] = True
        unit["flags"]["overLimit"] = False
        parent_units.append(unit)
        return key, start, end

    subsections.sort(key=lambda sub: (int(sub["page"]), float(sub["y"])))

    for subsection in subsections:
        sub_index = int(subsection["index"])
        sub_lines = subsection["lines"]
        content_line_indices = [
            index for index in sub_lines if not raw_lines[index]["boilerplate"]
        ]
        tables_here = table_by_subsection.get(sub_index, [])
        if not content_line_indices and not tables_here:
            continue
        leaf = subsection["leaf"]
        first_line = content_line_indices[0] if content_line_indices else None
        last_line = content_line_indices[-1] if content_line_indices else None
        sub_start = raw_lines[first_line]["start"] if first_line is not None else 0
        sub_end = raw_lines[last_line]["end"] if last_line is not None else 0

        pieces: list[tuple[str, int, int]] = []
        if first_line is not None and last_line is not None:
            if count(stream[sub_start:sub_end]) <= parent_max:
                piece_ranges = [(sub_start, sub_end)]
            else:
                piece_ranges = _line_span_groups(
                    raw_lines,
                    first_line,
                    last_line,
                    max_tokens=parent_max,
                    count=count,
                    text=stream,
                )
            for position, (piece_start, piece_end) in enumerate(piece_ranges):
                boundary = (
                    "heading"
                    if position == 0 and subsection["heading_line"] is not None
                    else ("paragraph" if position == 0 else "size")
                )
                key, p_start, p_end = make_parent(
                    text=stream[piece_start:piece_end],
                    start=piece_start,
                    end=piece_end,
                    boundary_reason=boundary,
                    location=_unit_locations(
                        raw_lines, line_starts, piece_start, piece_end
                    ),
                )
                pieces.append((key, p_start, p_end))
        elif tables_here:
            table_text = _table_parent_text(
                chunker,
                tables_here[0],
                count,
                max(parent_max, text_limit_for(leaf, int(tables_here[0]["page"]))),
            )
            if table_text:
                page_number = int(tables_here[0]["page"])
                key, p_start, p_end = make_parent(
                    text=table_text,
                    start=sub_start,
                    end=sub_end,
                    boundary_reason="table",
                    location={
                        "pageStart": page_number,
                        "pageEnd": page_number,
                        "bboxes": [],
                        "sectionPath": list(subsection["path"]),
                        "section": leaf,
                        "headingFontDisagreement": bool(
                            subsection["disagreement"]
                        ),
                    },
                    text_source="table_cells",
                )
                pieces.append((key, p_start, p_end))

        def parent_key_for(offset: int, _pieces: list[tuple[str, int, int]] = pieces) -> str | None:
            if not _pieces:
                return None
            for key, piece_start, piece_end in _pieces:
                if piece_start <= offset < piece_end:
                    return key
            return _pieces[-1][0]

        # ---- runs: rec + child units ------------------------------------
        for run_start, run_end in subsection_runs.get(sub_index, []):
            run_text = stream[run_start:run_end]
            matches = adapter.find(run_text)
            rec_spans: list[tuple[int, int, rec_adapters.RecommendationMatch]] = []
            for match in matches:
                abs_start, abs_end = _clean_span(
                    stream, run_start + match.start, run_start + match.end
                )
                if abs_end > abs_start:
                    rec_spans.append((abs_start, abs_end, match))
            rec_spans.sort(key=lambda item: item[0])

            cursor = run_start
            residual_segments: list[tuple[int, int]] = []
            for abs_start, abs_end, match in rec_spans:
                if abs_start < cursor:
                    continue
                if abs_start > cursor:
                    residual_segments.append((cursor, abs_start))
                location = _unit_locations(raw_lines, line_starts, abs_start, abs_end)
                leaf_here = location["section"]
                text_cap = text_limit_for(leaf_here, int(location["pageStart"]))
                max_text = min(rec_max, text_cap)
                pieces_spans = _split_to_limit(
                    stream, abs_start, abs_end, max_text, count
                )
                for position, (piece_start, piece_end) in enumerate(pieces_spans):
                    unit = base_unit(
                        unit_type="rec",
                        text=stream[piece_start:piece_end],
                        start=piece_start,
                        end=piece_end,
                        boundary_reason=(
                            "size"
                            if position > 0
                            else "recommendation"
                        ),
                        parent_key=parent_key_for(piece_start),
                        location=location,
                    )
                    unit["recommendation"] = match.number
                    unit["grade"] = match.grade
                    unit["strength"] = match.strength
                    unit["evidenceQuality"] = match.evidenceQuality
                    unit["gradeSystem"] = match.gradeSystem
                    unit["flags"]["gradeMissing"] = not bool(match.grade)
                    unit["flags"]["overLimit"] = count(unit["text"]) > text_cap
                    if len(pieces_spans) > 1:
                        unit["recommendationPart"] = position + 1
                    content_units.append(unit)
                cursor = max(cursor, abs_end)
            if cursor < run_end:
                residual_segments.append((cursor, run_end))

            previous_child: dict[str, Any] | None = None
            for seg_start, seg_end in residual_segments:
                seg_start, seg_end = _clean_span(stream, seg_start, seg_end)
                if seg_end <= seg_start:
                    continue
                if len(stream[seg_start:seg_end].strip()) < 3:
                    continue
                seg_location = _unit_locations(
                    raw_lines, line_starts, seg_start, seg_start + 1
                )
                seg_cap = text_limit_for(
                    seg_location["section"], int(seg_location["pageStart"])
                )
                children = _build_children(
                    raw_lines=raw_lines,
                    line_starts=line_starts,
                    stream=stream,
                    seg_start=seg_start,
                    seg_end=seg_end,
                    target=min(target, seg_cap),
                    child_min=child_min,
                    child_max=min(child_max, seg_cap),
                    text_cap=seg_cap,
                    count=count,
                    overlap_sentences=overlap_sentences,
                    previous_child=previous_child,
                    base_unit=base_unit,
                    parent_key_for=parent_key_for,
                )
                if children:
                    content_units.extend(children)
                    previous_child = children[-1]

        # ---- tables ------------------------------------------------------
        for job in sorted(tables_here, key=lambda item: float(item["bbox"][1])):
            page_number = int(job["page"])
            bbox = job["bbox"]
            section_leaf = leaf
            table_path = list(subsection["path"])
            resolved = chunker._table_section_path(
                page_layouts[page_number]["all_blocks"],
                bbox,
                boilerplate_keys,
                body_size,
                page_start_stack.get(page_number, structure.SectionStack()),
            )
            if resolved is not None:
                section_leaf, table_path = resolved
            anchor = job.get("anchor")
            parent_key = parent_key_for(
                int(anchor) if anchor is not None else sub_start
            )
            table_units = _build_table_units(
                chunker=chunker,
                page_number=page_number,
                table=job["table"],
                bbox=bbox,
                table_context=str(job.get("tableContext") or ""),
                max_tokens=text_limit_for(section_leaf, page_number),
                count=count,
                section=section_leaf,
                section_path=table_path,
                parent_key=parent_key,
                base_unit=base_unit,
                page_figure=bool(page_figure.get(page_number, False)),
                heading_disagreement=bool(subsection["disagreement"]),
            )
            content_units.extend(table_units)

    deduped = _dedupe_units(content_units)
    units = [*parent_units, *deduped]
    for position, unit in enumerate(units):
        unit["chunkIndex"] = position
    return units


def _build_children(
    *,
    raw_lines: list[dict[str, Any]],
    line_starts: list[int],
    stream: str,
    seg_start: int,
    seg_end: int,
    target: int,
    child_min: int,
    child_max: int,
    text_cap: int,
    count: Callable[[str], int],
    overlap_sentences: int,
    previous_child: dict[str, Any] | None,
    base_unit: Callable[..., dict[str, Any]],
    parent_key_for: Callable[[int], str | None],
) -> list[dict[str, Any]]:
    """Sentence-packed child units for one residual (non-rec) segment."""
    seg_text = stream[seg_start:seg_end]
    first_line = _line_index_for_offset(line_starts, seg_start)
    last_line = _line_index_for_offset(line_starts, max(seg_start, seg_end - 1))
    subset = raw_lines[first_line : last_line + 1]
    breaks = _paragraph_breaks(subset)
    paragraph_starts_abs = [raw_lines[first_line + rel]["start"] for rel in breaks]
    sentences = [
        (seg_start + rel_start, seg_start + rel_end)
        for rel_start, rel_end in rec_adapters.sentence_spans(seg_text)
    ]
    if not sentences:
        return []
    hard_max = max(MIN_UNIT_TOKENS, child_max)
    groups: list[list[Any]] = []
    current: list[Any] | None = None
    for s_start, s_end in sentences:
        if current is None:
            current = [s_start, s_end, True]
        elif count(stream[current[0] : s_end]) <= target:
            current[1] = s_end
        else:
            groups.append(current)
            current = [s_start, s_end, True]
    if current is not None:
        groups.append(current)
    expanded: list[list[Any]] = []
    for g_start, g_end, _aligned in groups:
        if count(stream[g_start:g_end]) > hard_max:
            for w_start, w_end in _word_windows(stream, g_start, g_end, hard_max, count):
                expanded.append([w_start, w_end, False])
        else:
            expanded.append([g_start, g_end, True])
    merged: list[list[Any]] = []
    for group in expanded:
        if merged:
            prev = merged[-1]
            combined = count(stream[prev[0] : group[1]])
            prev_tokens = count(stream[prev[0] : prev[1]])
            cur_tokens = count(stream[group[0] : group[1]])
            if combined <= hard_max and (
                prev_tokens < child_min or cur_tokens < child_min
            ):
                prev[1] = group[1]
                prev[2] = bool(prev[2] and group[2])
                continue
        merged.append(group)

    # an overlap may also reach back into the previous residual segment
    prev_last_sentence: tuple[int, int] | None = None
    if (
        overlap_sentences > 0
        and previous_child is not None
        and previous_child.get("_lastSentence")
    ):
        prev_last_sentence = tuple(previous_child["_lastSentence"])

    units: list[dict[str, Any]] = []
    for g_start, g_end, aligned in merged:
        unit_start = g_start
        overlapped = False
        if (
            overlap_sentences > 0
            and prev_last_sentence is not None
            and prev_last_sentence[0] >= seg_start - 4000
            and count(stream[prev_last_sentence[0] : g_end]) <= hard_max
            and prev_last_sentence[0] < g_start
        ):
            unit_start = prev_last_sentence[0]
            overlapped = True
        starts_at_paragraph = (
            any(abs(g_start - para_start) <= 2 for para_start in paragraph_starts_abs)
            or g_start == seg_start
        )
        if not aligned:
            boundary = "size"
        elif starts_at_paragraph:
            boundary = "paragraph"
        else:
            boundary = "size"
        location = _unit_locations(raw_lines, line_starts, unit_start, g_end)
        unit = base_unit(
            unit_type="child",
            text=stream[unit_start:g_end],
            start=unit_start,
            end=g_end,
            boundary_reason=boundary,
            parent_key=parent_key_for(unit_start),
            location=location,
        )
        if overlapped:
            unit["overlap"] = True
        unit["flags"]["overLimit"] = count(unit["text"]) > text_cap
        own_sentences = [
            (s, e) for s, e in sentences if s >= g_start and e <= g_end
        ]
        if aligned and own_sentences:
            prev_last_sentence = own_sentences[-1]
            unit["_lastSentence"] = list(prev_last_sentence)
        else:
            prev_last_sentence = None
        units.append(unit)
    return units


def _table_context_for(
    page_layout: dict[str, Any],
    table: dict[str, Any],
    bbox: list[float],
) -> str:
    """Derive table title + column headers for a table fragment.

    PyMuPDF often splits a clinical table into a header fragment and body-row
    fragments, and puts the table caption in a separate page block.  The stored
    table text stays verbatim, but embedding/rerank inputs prepend this derived
    context so a bare row such as "70 (154) 2.1 2.1 2.1" carries its title and
    column meaning (e.g. Table 4 weight/height -> litres).
    """
    from app.rag import chunker

    blocks = page_layout.get("all_blocks") or []
    tables = page_layout.get("tables") or []
    table_bboxes = [
        t.get("bbox") or []
        for t in tables
        if len(t.get("bbox") or []) >= 4
    ]
    caption = ""
    caption_candidates: list[tuple[float, str]] = []
    for block in blocks:
        b = block.get("bbox") or []
        if len(b) < 4 or chunker._inside_table(b, table_bboxes):
            continue
        text = " ".join(str(block.get("text") or "").split())
        if not text:
            continue
        if re.match(r"^(?:table|box|appendix)\s+\d+", text, re.I) and float(b[3]) <= float(bbox[1]) + 8:
            gap = max(0.0, float(bbox[1]) - float(b[3]))
            caption_candidates.append((gap, text))
    if caption_candidates:
        caption = min(caption_candidates, key=lambda item: item[0])[1]

    rows = [
        [str(cell or "").strip() for cell in row]
        for row in (table.get("rows") or [])
    ]
    header_lines: list[str] = []
    if rows:
        first_cell = rows[0][0] if rows[0] else ""
        first_row_is_data = bool(re.search(r"\d", first_cell))
        if first_row_is_data:
            # Find the nearest table fragment above on the same page and reuse
            # its header rows (PyMuPDF split header/body into separate tables).
            previous: list[tuple[float, dict[str, Any]]] = []
            for candidate in tables:
                cb = candidate.get("bbox") or []
                if len(cb) < 4 or candidate is table:
                    continue
                if float(cb[3]) <= float(bbox[1]) + 5:
                    x_overlap = min(float(cb[2]), float(bbox[2])) - max(float(cb[0]), float(bbox[0]))
                    if x_overlap > 0:
                        previous.append((float(bbox[1]) - float(cb[3]), candidate))
            if previous:
                previous.sort(key=lambda item: item[0])
                prev_rows = [
                    [str(cell or "").strip() for cell in row]
                    for row in (previous[0][1].get("rows") or [])
                ]
                for row in prev_rows[:3]:
                    cells = [cell for cell in row if cell]
                    if cells:
                        header_lines.append(" | ".join(cells))
    parts = []
    if caption:
        parts.append(caption)
    if header_lines:
        parts.append(" | ".join(header_lines))
    return "\n".join(parts)


def _table_parent_text(
    chunker: Any, job: dict[str, Any], count: Callable[[str], int], max_tokens: int
) -> str:
    rows = [
        [str(cell or "").strip() for cell in row]
        for row in (job["table"].get("rows") or [])
    ]
    if not rows:
        return ""
    text = chunker._table_text(int(job["page"]), rows[0], rows[1:])
    if count(text) <= max_tokens:
        return text
    for keep in (8, 4, 2, 1):
        text = chunker._table_text(int(job["page"]), rows[0], rows[1 : 1 + keep])
        if count(text) <= max_tokens:
            return text
    return ""


def _build_table_units(
    *,
    chunker: Any,
    page_number: int,
    table: dict[str, Any],
    bbox: list[float],
    table_context: str = "",
    max_tokens: int,
    count: Callable[[str], int],
    section: str | None,
    section_path: list[str],
    parent_key: str | None,
    base_unit: Callable[..., dict[str, Any]],
    page_figure: bool,
    heading_disagreement: bool,
) -> list[dict[str, Any]]:
    rows = [
        [str(cell or "").strip() for cell in row] for row in (table.get("rows") or [])
    ]
    if not rows:
        return []
    header = rows[0]
    body = rows[1:]
    out: list[dict[str, Any]] = []
    context_tokens = count(table_context) if table_context else 0
    budget_tokens = max(60, max_tokens - context_tokens)

    def emit(text: str, *, table_unit: bool) -> None:
        unit = base_unit(
            unit_type="table" if table_unit else "child",
            text=text,
            start=0,
            end=0,
            boundary_reason="table" if table_unit else "paragraph",
            parent_key=parent_key,
            location={
                "pageStart": page_number,
                "pageEnd": page_number,
                "bboxes": [bbox] if table_unit else [],
                "sectionPath": list(section_path),
                "section": section,
                "headingFontDisagreement": heading_disagreement,
            },
        )
        unit["page"] = page_number
        unit["pageStart"] = page_number
        unit["pageEnd"] = page_number
        unit["verbatim"] = True
        unit["textSource"] = "table_cells"
        unit["flags"]["figureAdjacent"] = page_figure
        unit["flags"]["overLimit"] = (
            count(text) + context_tokens > max_tokens
        )
        if table_unit:
            unit.update(
                {
                    "table": True,
                    "tableBBox": bbox,
                    "tableRows": len(rows),
                    "tableContext": table_context,
                }
            )
        out.append(unit)

    def add(group: list[list[str]]) -> None:
        if group and chunker._informative_cells(group) == 0:
            return
        text = chunker._table_text(page_number, header, group)
        if len(group) <= 1 and count(text) > budget_tokens:
            row_text = " ".join(cell for cell in group[0] if cell) if group else ""
            if group and chunker._prose_row(group[0]):
                for w_start, w_end in _word_windows(
                    row_text, 0, len(row_text), budget_tokens, count
                ):
                    emit(row_text[w_start:w_end], table_unit=False)
                return
            base = f"Table (page {page_number}) (continued)\n"
            header_line = " | ".join(header)
            prefix = base
            if header_line and count(base + header_line + "\n") <= budget_tokens // 2:
                prefix = base + header_line + "\n"
            budget = max(20, budget_tokens - count(prefix))
            for w_start, w_end in _word_windows(
                row_text, 0, len(row_text), budget, count
            ):
                emit(prefix + row_text[w_start:w_end], table_unit=True)
            return
        emit(text, table_unit=True)

    if not body:
        add([])
        return out
    if chunker._prose_table(body):
        text = "\n".join(" ".join(cell for cell in row if cell) for row in body)
        for w_start, w_end in _word_windows(text, 0, len(text), budget_tokens, count):
            emit(text[w_start:w_end], table_unit=False)
        return out
    group: list[list[str]] = []
    for row in body:
        candidate = group + [row]
        if group and count(chunker._table_text(page_number, header, candidate)) > budget_tokens:
            add(group)
            group = [row]
        else:
            group = candidate
    if group:
        add(group)
    return out


def final_section_stack(
    units: list[dict[str, Any]], initial: Any = None
) -> structure.SectionStack:
    """Section stack after the units were built (for ``return_stack=True``)."""
    last_path: list[str] = []
    for unit in units:
        path = [str(part) for part in (unit.get("sectionPath") or [])]
        if path:
            last_path = path
    if not last_path:
        return structure.SectionStack.coerce(initial)
    stack = structure.SectionStack()
    for level, title in enumerate(last_path, start=1):
        stack.push(level, title)
    return stack


def _dedupe_units(units: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop exact duplicate text but remember where else it appeared."""
    from app.rag import chunker

    kept: list[dict[str, Any]] = []
    by_text: dict[str, dict[str, Any]] = {}
    seen_tables: dict[str, dict[str, Any]] = {}
    for unit in units:
        unit.pop("_lastSentence", None)
        key = chunker.normalize(str(unit.get("text") or ""))
        if not key:
            continue
        target = by_text.get(key)
        if target is None and unit.get("unitType") == "table":
            fingerprint = chunker._table_fingerprint(unit["text"])
            target = seen_tables.get(fingerprint)
            if target is None:
                seen_tables[fingerprint] = unit
        if target is not None:
            pages = set(target.get("alsoOnPages") or [])
            for page in range(
                int(unit.get("pageStart") or 0), int(unit.get("pageEnd") or 0) + 1
            ):
                if page != int(target.get("page") or 0):
                    pages.add(page)
            if pages:
                target["alsoOnPages"] = sorted(pages)
            continue
        by_text[key] = unit
        kept.append(unit)
    return kept
