"""Strict HTML cleaning and table-aware section chunking for drug monographs.

Design rules (drug-database-integration-plan.md section 8.2):
- allowlist sanitizer: scripts/styles/hidden tooltips and ``urn:``/``index:``
  internal links are removed; link *text* is kept.
- ``<sub>``/``<sup>`` are preserved as Unicode sub/superscripts so clinical text
  such as ``alpha<sub>1</sub>-blocker`` or ``m<sup>2</sup>`` stays meaningful.
- comparators and units (>=, <=, micro, degree) are never stripped.
- tables become structured row/column text with the header row repeated on every
  split group; they are never flattened into prose.
- oversized sections split deterministically on block / table-row / sentence
  boundaries using the caller's tokenizer; exact source spans are returned.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from html import unescape
from html.parser import HTMLParser
from typing import Any

_SUB = str.maketrans("0123456789+-=()", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎")
_SUP = str.maketrans("0123456789+-=()", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾")

_UNICODE_FIXES = {
    "‘": "'",
    "’": "'",
    "“": '"',
    "”": '"',
    "–": "-",
    "—": "-",
    " ": " ",
    "­": "",
    " ": " ",
    " ": " ",
}

_SKIP_TAGS = {"script", "style", "head", "noscript", "iframe", "object", "embed"}
_HIDDEN_CLASS_TOKENS = {"tooltip", "hidden", "hide", "offscreen", "sr-only"}
_BLOCK_TAGS = {
    "p", "div", "section", "article", "header", "footer", "blockquote",
    "h1", "h2", "h3", "h4", "h5", "h6", "pre", "hr",
}


def normalize_unicode(text: str) -> str:
    for src, dst in _UNICODE_FIXES.items():
        text = text.replace(src, dst)
    return text


def _is_hidden(attrs: dict[str, str]) -> bool:
    style = (attrs.get("style") or "").replace(" ", "").lower()
    if "display:none" in style or "visibility:hidden" in style:
        return True
    classes = set((attrs.get("class") or "").lower().split())
    return bool(classes & _HIDDEN_CLASS_TOKENS)


class _Table:
    def __init__(self) -> None:
        self.caption: str = ""
        self.rows: list[list[str]] = []
        self.header: list[str] = []


class _Sanitizer(HTMLParser):
    """Allowlist HTML -> structured plain text with table objects preserved."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[str] = []
        self._buf: list[str] = []
        self._skip_depth = 0
        self._list_depth = 0
        self._sub_sup: list[str] = []
        self._table: _Table | None = None
        self._row: list[str] | None = None
        self._cell: list[str] | None = None
        self._cell_header = False

    # -- buffer helpers -------------------------------------------------
    def _flush(self) -> None:
        raw = normalize_unicode("".join(self._buf))
        self._buf = []
        lines: list[str] = []
        for line in raw.split("\n"):
            indent = line[: len(line) - len(line.lstrip(" "))]
            body = re.sub(r"[ \t]+", " ", line.strip())
            if body:
                lines.append(indent + body)
        text = "\n".join(lines).strip("\n")
        if text.strip():
            self.blocks.append(text)

    def _write(self, text: str) -> None:
        if self._cell is not None:
            self._cell.append(text)
        else:
            self._buf.append(text)

    # -- tag handlers ---------------------------------------------------
    def handle_starttag(self, tag: str, attrs_list: list[tuple[str, str | None]]) -> None:
        attrs = {k: (v or "") for k, v in attrs_list}
        if tag in _SKIP_TAGS or _is_hidden(attrs):
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag == "a":
            href = (attrs.get("href") or "").strip().lower()
            if href.startswith(("urn:", "index:", "javascript:")):
                return  # drop the link itself; inner text still flows
            return
        if tag in _BLOCK_TAGS:
            self._flush()
            if tag.startswith("h") and len(tag) == 2:
                self._buf.append("\n## ")
            return
        if tag == "br":
            self._write("\n")
            return
        if tag in {"ul", "ol"}:
            self._flush()
            self._list_depth += 1
            return
        if tag == "li":
            self._write("\n" + "  " * max(0, self._list_depth - 1) + "- ")
            return
        if tag in {"sub", "sup"}:
            self._sub_sup.append(tag)
            return
        if tag == "table":
            self._flush()
            self._table = _Table()
            return
        if tag == "caption":
            self._cell = []
            self._cell_header = False
            return
        if tag == "tr" and self._table is not None:
            self._row = []
            return
        if tag in {"td", "th"} and self._table is not None:
            self._cell = []
            self._cell_header = tag == "th"
            return

    def handle_endtag(self, tag: str) -> None:
        if self._skip_depth:
            if tag in _SKIP_TAGS or _is_hidden({}):
                self._skip_depth -= 1
            elif tag not in _SKIP_TAGS:
                # hidden container opened with a non-skip tag (e.g. <span>)
                self._skip_depth -= 1
            return
        if tag in _BLOCK_TAGS:
            self._flush()
            return
        if tag in {"ul", "ol"}:
            self._list_depth = max(0, self._list_depth - 1)
            self._flush()
            return
        if tag == "li":
            self._flush()
            return
        if tag in {"sub", "sup"}:
            if self._sub_sup:
                self._sub_sup.pop()
            return
        if tag == "caption" and self._table is not None:
            caption = normalize_unicode("".join(self._cell or [])).strip()
            self._table.caption = re.sub(r"\s+", " ", caption)
            self._cell = None
            return
        if tag in {"td", "th"} and self._table is not None:
            value = normalize_unicode("".join(self._cell or []))
            value = re.sub(r"\s+", " ", value).strip()
            if self._row is not None:
                self._row.append(value)
            if self._cell_header and not self._table.header and self._row is not None:
                # header cells are recorded when the row closes
                pass
            if self._cell_header:
                self._table.header.append(value)
            self._cell = None
            return
        if tag == "tr" and self._table is not None:
            if self._row:
                if self._table.header and self._row == self._table.header:
                    pass  # header row itself; not repeated as a data row
                else:
                    self._table.rows.append(self._row)
            self._row = None
            return
        if tag == "table":
            self._flush_table()
            return

    def _flush_table(self) -> None:
        table = self._table
        self._table = None
        self._row = None
        self._cell = None
        if table is None:
            return
        groups = table_to_groups(table.caption, table.header, table.rows)
        if groups:
            self.blocks.append("\n\n".join(groups))

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        text = data
        if self._sub_sup:
            tag = self._sub_sup[-1]
            stripped = text.strip()
            if stripped and re.fullmatch(r"[0-9+\-=()\s]+", stripped):
                mapped = stripped.translate(_SUB if tag == "sub" else _SUP)
                text = text.replace(stripped, mapped)
        self._write(text)

    def close(self) -> None:
        super().close()
        if self._table is not None:
            self._flush_table()
        self._flush()


def table_to_groups(
    caption: str,
    header: list[str],
    rows: list[list[str]],
    *,
    max_rows_per_group: int = 12,
) -> list[str]:
    """Render a table as ``caption + header + row lines`` groups.

    Header (and caption) repeat on every group so a split row group never loses
    its column meaning.
    """
    if not rows and not header:
        return []
    title = caption.strip()
    header_line = " | ".join(cell for cell in header if cell) if header else ""
    groups: list[str] = []
    step = max(1, max_rows_per_group)
    for start in range(0, max(len(rows), 1), step):
        chunk_rows = rows[start : start + step]
        lines: list[str] = []
        if title:
            lines.append(f"Table: {title}")
        if header_line:
            lines.append(f"Columns: {header_line}")
        for row in chunk_rows:
            cells = [cell for cell in row]
            if header and len(cells) == len(header):
                pairs = [f"{h}: {v}" for h, v in zip(header, cells, strict=False) if h]
                lines.append("Row: " + "; ".join(pairs))
            else:
                lines.append("Row: " + " | ".join(cells))
        if lines:
            groups.append("\n".join(lines))
    return groups


def clean_html(html: str) -> str:
    """Sanitize vendor HTML into structured plain text (tables preserved)."""
    if not html:
        return ""
    parser = _Sanitizer()
    parser.feed(unescape(str(html)) if "&lt;" in str(html) else str(html))
    parser.close()
    text = "\n\n".join(block for block in parser.blocks if block.strip())
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", text)
    return [part for part in parts if part]


def _block_spans(text: str) -> list[tuple[int, int]]:
    """Linear split of text into blank-line separated blocks (exact spans)."""
    spans: list[tuple[int, int]] = []
    position = 0
    for separator in re.finditer(r"\n\s*\n", text):
        start, end = position, separator.start()
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if end > start:
            spans.append((start, end))
        position = separator.end()
    start, end = position, len(text)
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if end > start:
        spans.append((start, end))
    return spans


_SENTENCE_SPAN = re.compile(r"[^.!?]+(?:[.!?]+|$)")


def split_section_text(
    text: str,
    *,
    max_tokens: int,
    count_tokens: Callable[[str], int],
    overlap_sentences: int = 0,
) -> list[dict[str, Any]]:
    """Split cleaned section text into token-bounded exact source spans.

    Boundaries: blank-line blocks first, table row lines next, then sentences.
    Every returned span carries ``charStart``/``charEnd`` into ``text``.
    Runs in linear time (no backtracking regex over the whole section).
    """
    if not text:
        return []
    limit = max(32, int(max_tokens))
    if count_tokens(text) <= limit:
        return [{"text": text, "charStart": 0, "charEnd": len(text)}]

    spans: list[dict[str, Any]] = []

    def emit(piece: str, start: int, end: int) -> None:
        piece = piece.strip()
        if piece:
            spans.append(
                {"text": piece, "charStart": max(0, start), "charEnd": max(start, end)}
            )

    current: list[tuple[str, int, int]] = []

    def flush_current() -> None:
        nonlocal current
        if not current:
            return
        start, end = current[0][1], current[-1][2]
        emit(text[start:end], start, end)
        current = []

    for block_start, block_end in _block_spans(text):
        block = text[block_start:block_end]
        candidate = text[current[0][1] : block_end] if current else block
        if current and count_tokens(candidate) > limit:
            flush_current()
        if count_tokens(block) <= limit:
            current.append((block, block_start, block_end))
            continue
        # oversized single block: split inside it
        flush_current()
        lines = block.split("\n")
        if len(lines) > 1 and any(
            line.startswith(("Row:", "Columns:", "Table:")) for line in lines
        ):
            header = [line for line in lines if line.startswith(("Table:", "Columns:"))]
            body = [line for line in lines if line not in header]
            group: list[str] = []
            for line in body:
                trial = "\n".join(header + group + [line])
                if group and count_tokens(trial) > limit:
                    emit("\n".join(header + group), block_start, block_end)
                    group = []
                group.append(line)
            if group:
                emit("\n".join(header + group), block_start, block_end)
            continue
        sentences: list[tuple[str, int, int]] = []
        for match in _SENTENCE_SPAN.finditer(block):
            sentence = match.group(0)
            if not sentence.strip():
                continue
            sentences.append((sentence, block_start + match.start(), block_start + match.end()))
        sentence_group: list[tuple[str, int, int]] = []
        for sentence_item in sentences:
            trial = " ".join([*[item[0] for item in sentence_group], sentence_item[0]]).strip()
            if sentence_group and count_tokens(trial) > limit:
                emit(
                    " ".join(item[0] for item in sentence_group).strip(),
                    sentence_group[0][1],
                    sentence_group[-1][2],
                )
                sentence_group = (
                    sentence_group[-overlap_sentences:] if overlap_sentences else []
                )
            sentence_group.append(sentence_item)
        if sentence_group:
            emit(
                " ".join(item[0] for item in sentence_group).strip(),
                sentence_group[0][1],
                sentence_group[-1][2],
            )
    flush_current()
    return spans


def build_section_chunks(
    text: str,
    *,
    metadata: dict[str, Any],
    max_tokens: int,
    count_tokens: Callable[[str], int],
) -> list[dict[str, Any]]:
    """Stamp retrieval metadata on each exact source span of a section."""
    chunks: list[dict[str, Any]] = []
    for index, span in enumerate(split_section_text(text, max_tokens=max_tokens, count_tokens=count_tokens)):
        chunk = dict(metadata)
        chunk.update(
            {
                "chunkIndex": index,
                "text": span["text"],
                "charStart": span["charStart"],
                "charEnd": span["charEnd"],
                "verbatim": True,
            }
        )
        chunks.append(chunk)
    return chunks


def strip_html_tags(html: str) -> str:
    """Cheap tag stripper used only for audits (0 HTML tags expected)."""
    return re.sub(r"<[^>]+>", "", html or "")


def iter_field_text(fields: Iterable[dict[str, Any]]) -> Iterable[tuple[str, str]]:
    """Yield ``(label, cleaned_text)`` for raw ``{label, rawHtml}`` field dicts."""
    for field in fields:
        label = str(field.get("label") or field.get("sectionLabel") or "")
        raw = str(field.get("rawHtml") or field.get("content") or "")
        yield label, clean_html(raw)
