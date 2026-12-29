"""Alternative deterministic chunkers: whole_page, related_pages, tokenizer.

Selected per document via ``plan["chunkerStrategy"]``. They keep table and
figure awareness:

- tables are removed from the page text (when ``preserveTables``) and emitted
  as their own ``table`` units with ``tableBBox``/``tableRows``/``tableContext``;
- figure captions are never split across chunks (splitting is at sentence or
  paragraph boundaries) and figure pages are flagged ``figureAdjacent``.

All units use ``unitType`` ``child`` (text) or ``table`` (tables) and
``chunkerVersion`` ``3`` so retrieval, evidence eligibility and the review UI
work unchanged. Units are verbatim slices of the source page text (or the
synthesized table text, which is marked ``textSource="table_cells"``).
"""
from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from app.rag import chunk_units, chunker, embed_tokens, rec_adapters

PAGE_CHUNKER_METHODS = frozenset({"whole_page", "related_pages", "tokenizer"})
DEFAULT_HEADER_RESERVE_TOKENS = 48


def _text_limits(plan: dict[str, Any], embedder_limit: int | None) -> tuple[int, int]:
    limit = max(32, int(embedder_limit or embed_tokens.DEFAULT_MAX_SEQ_LENGTH))
    reserve = int(plan.get("headerBudgetTokens", DEFAULT_HEADER_RESERVE_TOKENS))
    cap = max(32, limit - max(0, reserve))
    target = max(32, min(int(plan.get("targetTokens") or 220), cap))
    return cap, target


_FLOW_LABEL_RE = re.compile(r"^(?:yes|no|true|false)$", re.IGNORECASE)
_FIGURE_CAPTION_LINE_RE = re.compile(
    r"^(?:figure|fig\.?|algorithm|box)\s+\d+[A-Za-z]?\b", re.IGNORECASE
)


def _page_section(page: dict[str, Any]) -> str | None:
    """First real heading on the page; flowchart YES/NO labels are ignored.

    When a page has no heading (e.g. a full-page figure/algorithm), fall back
    to its figure caption instead of a branch label such as "YES".
    """
    caption: str | None = None
    for raw in str(page.get("text") or "").splitlines():
        line = raw.strip()
        if not line or len(line) < 4 or _FLOW_LABEL_RE.match(line):
            continue
        if chunker.is_heading(line):
            return line[:200]
        if caption is None and _FIGURE_CAPTION_LINE_RE.match(line):
            caption = line[:120]
    return caption


def _page_has_figure(page: dict[str, Any]) -> bool:
    return chunk_units._page_has_figure(page)


def _is_verbatim_text(text: str, source: str) -> bool:
    """True when the chunk text is copied from the source page text.

    Page text with table regions removed is not a contiguous substring of the
    raw page text (the table sits in the middle), so fall back to checking that
    every non-empty line appears in the source in the same order.
    """
    if chunker.is_verbatim(text, source):
        return True
    haystack = chunker.normalize(source)
    pos = 0
    for raw in text.splitlines():
        line = chunker.normalize(raw)
        if not line:
            continue
        found = haystack.find(line, pos)
        if found < 0:
            return False
        pos = found + len(line)
    return True


def _base_unit(
    *,
    method: str,
    text: str,
    page_start: int,
    page_end: int,
    section: str | None,
    boundary_reason: str,
    verbatim_source: str,
    page_obj: dict[str, Any] | None = None,
    figure: bool = False,
    table: bool = False,
) -> dict[str, Any]:
    unit_text = text.strip()
    unit: dict[str, Any] = {
        "unitType": "table" if table else "child",
        "text": unit_text,
        "page": page_start,
        "pageStart": page_start,
        "pageEnd": page_end,
        "section": section,
        "sectionPath": [section] if section else [],
        "bboxes": [],
        "boundaryReason": boundary_reason,
        "parentId": None,
        "parentKey": None,
        "verbatim": (
            True if table else _is_verbatim_text(unit_text, verbatim_source)
        ),
        "textSource": "table_cells" if table else "page",
        "contentHash": chunker.content_hash(unit_text),
        "chunkerVersion": chunk_units.CHUNKER_VERSION_V3,
        "planStrategy": method,
        "flags": {
            "figureAdjacent": bool(
                figure or (page_obj is not None and _page_has_figure(page_obj))
            ),
            "headingFontDisagreement": False,
            "gradeMissing": False,
            "overLimit": False,
        },
    }
    return unit


def _split_text(text: str, cap: int, count: Callable[[str], int]) -> list[str]:
    value = str(text or "").strip()
    if not value:
        return []
    if count(value) <= cap:
        return [value]
    pieces: list[str] = []
    for start, end in chunk_units._split_to_limit(value, 0, len(value), cap, count):
        clean_start, clean_end = chunk_units._clean_span(value, start, end)
        if clean_end > clean_start:
            pieces.append(value[clean_start:clean_end])
    return pieces


def _table_units(
    page: dict[str, Any],
    layout: dict[str, Any],
    *,
    method: str,
    page_number: int,
    section: str | None,
    cap: int,
    count: Callable[[str], int],
) -> list[dict[str, Any]]:
    """Emit page-local table units (tables stay whole per chunk, never split)."""
    units: list[dict[str, Any]] = []
    if not layout.get("use_tables"):
        return units
    page_text = str(page.get("text") or "")

    def emit_table(text: str, bbox: list[float], row_count: int, context: str) -> None:
        unit = _base_unit(
            method=method,
            text=text,
            page_start=page_number,
            page_end=page_number,
            section=section,
            boundary_reason="table",
            verbatim_source=page_text,
            page_obj=page,
            table=True,
        )
        unit["table"] = True
        unit["tableBBox"] = bbox
        unit["tableRows"] = row_count
        unit["tableContext"] = context
        units.append(unit)

    for table in layout.get("tables") or []:
        rows = [
            [str(cell or "").strip() for cell in row]
            for row in (table.get("rows") or [])
        ]
        if not rows:
            continue
        header, body = rows[0], rows[1:]
        bbox = [float(v) for v in (table.get("bbox") or [])[:4]]
        try:
            context = chunk_units._table_context_for(layout, table, bbox)
        except Exception:
            context = ""

        if not body:
            emit_table(chunker._table_text(page_number, header, []), bbox, len(rows), context)
            continue

        if chunker._prose_table(body):
            # PyMuPDF reported prose as a table: keep it as ordinary text.
            prose = "\n".join(" ".join(cell for cell in row if cell) for row in body)
            for piece in _split_text(prose, cap, count):
                units.append(
                    _base_unit(
                        method=method,
                        text=piece,
                        page_start=page_number,
                        page_end=page_number,
                        section=section,
                        boundary_reason="size",
                        verbatim_source=prose,
                        page_obj=page,
                    )
                )
            continue

        group: list[list[str]] = []
        for row in body:
            candidate = group + [row]
            if group and count(chunker._table_text(page_number, header, candidate)) > cap:
                if chunker._informative_cells(group) > 0:
                    emit_table(
                        chunker._table_text(page_number, header, group),
                        bbox,
                        len(rows),
                        context,
                    )
                group = [row]
            else:
                group = candidate
        if group and chunker._informative_cells(group) > 0:
            table_text = chunker._table_text(page_number, header, group)
            if count(table_text) <= cap:
                emit_table(table_text, bbox, len(rows), context)
            else:
                # A single oversized row: repeat the header for context.
                row_text = " ".join(cell for cell in group[0] if cell)
                prefix = f"Table (page {page_number}) (continued)\n"
                header_line = " | ".join(header)
                if header_line and count(prefix + header_line + "\n") <= cap // 2:
                    prefix = prefix + header_line + "\n"
                budget = max(32, cap - count(prefix))
                for piece in _split_text(row_text, budget, count):
                    emit_table(prefix + piece, bbox, len(rows), context)
    return units


def _ordered_pages(
    pages: list[dict[str, Any]], plan: dict[str, Any]
) -> list[dict[str, Any]]:
    excluded = {
        int(value) for value in (plan.get("excludePages") or []) if int(value) > 0
    }
    return [
        page
        for page in sorted(pages, key=lambda item: int(item.get("page") or 0))
        if int(page["page"]) not in excluded
    ]


def _whole_page(
    ordered: list[dict[str, Any]],
    *,
    plan: dict[str, Any],
    method: str,
    count: Callable[[str], int],
    cap: int,
    preserve_tables: bool,
) -> list[dict[str, Any]]:
    units: list[dict[str, Any]] = []
    last_section: str | None = None
    for page in ordered:
        page_number = int(page["page"])
        layout = chunk_units._page_layout(page, preserve_tables=preserve_tables)
        heading = _page_section(page)
        section = heading or last_section
        if heading:
            last_section = heading
        page_text = str(page.get("text") or "")
        text = str(layout.get("normal_text") or "").strip()
        for piece in _split_text(text, cap, count):
            units.append(
                _base_unit(
                    method=method,
                    text=piece,
                    page_start=page_number,
                    page_end=page_number,
                    section=section,
                    boundary_reason="page",
                    verbatim_source=page_text,
                    page_obj=page,
                )
            )
        units.extend(
            _table_units(
                page,
                layout,
                method=method,
                page_number=page_number,
                section=section,
                cap=cap,
                count=count,
            )
        )
    return units


def _related_pages(
    ordered: list[dict[str, Any]],
    *,
    plan: dict[str, Any],
    method: str,
    count: Callable[[str], int],
    cap: int,
    preserve_tables: bool,
) -> list[dict[str, Any]]:
    units: list[dict[str, Any]] = []
    last_section: str | None = None
    current: dict[str, Any] | None = None

    def flush() -> None:
        nonlocal current
        if current is None:
            return
        text = str(current["text"]).strip()
        if text:
            first_page = current["pages"][0][0]
            last_page = current["pages"][-1][0]
            source = "\n".join(
                str(item.get("text") or "") for item in current["objs"]
            )
            units.append(
                _base_unit(
                    method=method,
                    text=text,
                    page_start=first_page,
                    page_end=last_page,
                    section=current["heading"],
                    boundary_reason=(
                        "section_group" if last_page > first_page else "page"
                    ),
                    verbatim_source=source,
                    page_obj=current["objs"][0],
                    figure=any(_page_has_figure(item) for item in current["objs"]),
                )
            )
        current = None

    for page in ordered:
        page_number = int(page["page"])
        layout = chunk_units._page_layout(page, preserve_tables=preserve_tables)
        heading = _page_section(page)
        section = heading or last_section
        if heading:
            last_section = heading
        page_text = str(page.get("text") or "")
        normal = str(layout.get("normal_text") or "").strip()
        table_units = _table_units(
            page,
            layout,
            method=method,
            page_number=page_number,
            section=section,
            cap=cap,
            count=count,
        )
        if not normal:
            flush()
            units.extend(table_units)
            continue
        if count(normal) > cap:
            flush()
            for piece in _split_text(normal, cap, count):
                units.append(
                    _base_unit(
                        method=method,
                        text=piece,
                        page_start=page_number,
                        page_end=page_number,
                        section=section,
                        boundary_reason="size",
                        verbatim_source=page_text,
                        page_obj=page,
                    )
                )
            units.extend(table_units)
            continue
        if current is not None and (
            (heading and current["heading"] and heading != current["heading"])
            or count(str(current["text"]) + "\n" + normal) > cap
        ):
            flush()
        if current is None:
            current = {
                "heading": heading or last_section,
                "pages": [(page_number, normal)],
                "objs": [page],
                "text": normal,
            }
        else:
            current["pages"].append((page_number, normal))
            current["objs"].append(page)
            current["text"] = str(current["text"]) + "\n" + normal
        units.extend(table_units)
    flush()
    return units


def _tokenizer(
    ordered: list[dict[str, Any]],
    *,
    plan: dict[str, Any],
    method: str,
    count: Callable[[str], int],
    cap: int,
    target: int,
    preserve_tables: bool,
) -> list[dict[str, Any]]:
    units: list[dict[str, Any]] = []
    parts: list[str] = []
    spans: list[tuple[int, int, int]] = []
    page_by_number: dict[int, dict[str, Any]] = {}
    last_section: str | None = None
    section_by_page: dict[int, str | None] = {}
    pos = 0
    for page in ordered:
        page_number = int(page["page"])
        page_by_number[page_number] = page
        layout = chunk_units._page_layout(page, preserve_tables=preserve_tables)
        heading = _page_section(page)
        section = heading or last_section
        if heading:
            last_section = heading
        section_by_page[page_number] = section
        units.extend(
            _table_units(
                page,
                layout,
                method=method,
                page_number=page_number,
                section=section,
                cap=cap,
                count=count,
            )
        )
        text = str(layout.get("normal_text") or "").strip()
        if not text:
            continue
        if parts:
            parts.append("\n\n")
            pos += 2
        start = pos
        parts.append(text)
        pos += len(text)
        spans.append((page_number, start, pos))
    stream = "".join(parts)
    if not stream.strip() or not spans:
        return units

    def page_at(offset: int) -> int:
        for page_number, start, end in spans:
            if start <= offset < end:
                return page_number
        return spans[-1][0]

    def section_at(page_number: int) -> str | None:
        return section_by_page.get(page_number)

    sentences = rec_adapters.sentence_spans(stream)
    if not sentences:
        sentences = [(0, len(stream))]
    overlap = max(0, int(plan.get("overlapTokens") or 0))
    windows: list[tuple[int, int]] = []
    index = 0
    total = len(sentences)
    while index < total:
        window_start = sentences[index][0]
        window_end = sentences[index][1]
        last = index
        while (
            last + 1 < total
            and count(stream[window_start : sentences[last + 1][1]]) <= target
        ):
            last += 1
            window_end = sentences[last][1]
        if last == index and count(stream[window_start:window_end]) > target:
            for start, end in chunk_units._split_to_limit(
                stream, window_start, window_end, target, count
            ):
                clean_start, clean_end = chunk_units._clean_span(stream, start, end)
                if clean_end > clean_start:
                    windows.append((clean_start, clean_end))
            index += 1
            continue
        windows.append((window_start, window_end))
        if last + 1 >= total:
            break
        next_index = last + 1
        if overlap > 0:
            tail = last
            while (
                tail > index
                and count(stream[sentences[tail][0] : window_end]) <= overlap
            ):
                tail -= 1
            next_index = min(last + 1, max(index + 1, tail))
        index = next_index

    for start, end in windows:
        clean_start, clean_end = chunk_units._clean_span(stream, start, end)
        if clean_end <= clean_start:
            continue
        text = stream[clean_start:clean_end]
        page_start = page_at(clean_start)
        page_end = page_at(clean_end - 1)
        units.append(
            _base_unit(
                method=method,
                text=text,
                page_start=page_start,
                page_end=page_end,
                section=section_at(page_start),
                boundary_reason="token_window",
                verbatim_source=stream,
                page_obj=page_by_number.get(page_start),
                figure=any(
                    _page_has_figure(page_by_number[p])
                    for p in range(page_start, page_end + 1)
                    if p in page_by_number
                ),
            )
        )
    return units


def build_units(
    pages: list[dict[str, Any]],
    *,
    method: str,
    plan: dict[str, Any] | None = None,
    document: dict[str, Any] | None = None,
    count_tokens: Callable[[str], int] | None = None,
    embedder_limit: int | None = None,
) -> list[dict[str, Any]]:
    """Build units for ``whole_page`` / ``related_pages`` / ``tokenizer``."""
    method_key = str(method or "").strip().lower()
    if method_key not in PAGE_CHUNKER_METHODS:
        raise ValueError(f"Unknown page chunker method: {method!r}")
    plan = dict(plan or {})
    count = count_tokens or embed_tokens.estimate_tokens
    cap, target = _text_limits(plan, embedder_limit)
    preserve_tables = bool(plan.get("preserveTables", True))
    ordered = _ordered_pages(pages, plan)
    if not ordered:
        return []
    if method_key == "whole_page":
        units = _whole_page(
            ordered,
            plan=plan,
            method=method_key,
            count=count,
            cap=cap,
            preserve_tables=preserve_tables,
        )
    elif method_key == "related_pages":
        units = _related_pages(
            ordered,
            plan=plan,
            method=method_key,
            count=count,
            cap=cap,
            preserve_tables=preserve_tables,
        )
    else:
        units = _tokenizer(
            ordered,
            plan=plan,
            method=method_key,
            count=count,
            cap=cap,
            target=target,
            preserve_tables=preserve_tables,
        )
    for position, unit in enumerate(units):
        unit["chunkIndex"] = position
    return units
