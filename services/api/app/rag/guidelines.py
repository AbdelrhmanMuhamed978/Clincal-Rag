"""Guideline-derived abbreviations and glossary entries.

Nothing in this module contains clinical knowledge. It reads the loaded
guideline pages, extracts abbreviation definitions that the guideline itself
states, and returns them with page/chunk provenance. Ambiguity is preserved:
if one abbreviation has several definitions, all of them are returned.
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

GLOSSARY_HEADING = re.compile(
    r"^\s*(?:appendix\s+[a-z0-9]+\s*[:\-]?\s*)?"
    r"(abbreviations?|acronyms?|glossary|list\s+of\s+abbreviations|"
    r"abbreviations?\s+and\s+acronyms?)\s*:?\s*$",
    re.I,
)
NUMBERED_HEADING = re.compile(r"^\s*\d+(?:\.\d+)*\s+[A-Z][A-Za-z]")
CHAPTER_HEADING = re.compile(r"^\s*[A-Z][A-Z\s,&/\-]{12,}$")
TABLE_HEADER = re.compile(
    r"^\s*(abbreviations?|acronyms?|term|symbol|meaning|definition|expansion)\s*$",
    re.I,
)
ENTRY_SEPARATOR = re.compile(r"^\s*([A-Za-z][A-Za-z0-9&/.\-]{1,14})\s*[:\u2013\u2014\-]\s*(.{3,200})$")
ENTRY_COLUMNS = re.compile(r"^\s*([A-Za-z][A-Za-z0-9&/.\-]{1,14})\s{2,}(.{3,200})$")
INLINE_FULL_FIRST = re.compile(
    r"(?<![\w])("
    r"[A-Za-z][A-Za-z0-9'’\-\s]{3,90}?"
    r")\s*\((?!\d)([A-Za-z][A-Za-z0-9&/.\-]{1,14})\)"
)
INLINE_ABBR_FIRST = re.compile(
    r"(?<![\w])([A-Za-z][A-Za-z0-9&/.\-]{1,14})\s*\(\s*"
    r"([A-Za-z][A-Za-z0-9'’\-\s]{3,120}?)\s*\)"
)
SENTENCE_SPLIT = re.compile(r"(?<=[.;])\s+|\n+")

STOP_ABBRS = {
    "A", "AN", "AND", "THE", "OR", "OF", "IN", "ON", "TO", "FOR", "WITH",
    "BY", "AS", "AT", "IF", "IS", "IT", "BE", "NO", "NOT", "ALL", "ANY",
    "MG", "ML", "KG", "CM", "MM", "DL", "IU", "BPM", "FIG", "FIG.", "TABLE",
    "PAGE", "BOX", "CHAPTER", "SECTION", "APPENDIX", "PANEL", "SUMMARY",
    "NOTE", "NOTES", "SOURCE", "SOURCES", "TOTAL", "YES", "NO.",
}
METHOD_PRIORITY = {"glossary": 3, "table": 2, "inline": 1}
MAX_ENTRIES = 800
MAX_GLOSSARY_PAGES = 10


def _clean_space(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip(" \t.;,")


def _strip_numbering(line: str) -> str:
    return re.sub(r"^\s*(?:\d+(?:\.\d+)*|[a-z]\)|[ivx]+\.)\s+", "", line, flags=re.I)


def _valid_abbr(value: str) -> bool:
    abbr = _clean_space(value)
    if not (2 <= len(abbr) <= 15):
        return False
    if abbr.upper() in STOP_ABBRS:
        return False
    if not re.search(r"[A-Za-z]", abbr):
        return False
    if abbr.isdigit():
        return False
    upper = sum(1 for char in abbr if char.isupper())
    has_digit = any(char.isdigit() for char in abbr)
    has_symbol = any(char in "&/.-" for char in abbr)
    if upper < 2 and not (has_digit and upper >= 1) and not (has_symbol and upper >= 1):
        return False
    if re.fullmatch(r"[a-z]+", abbr):
        return False
    return True


def _valid_expansion(value: str, abbr: str) -> bool:
    expansion = _clean_space(value)
    if not (3 <= len(expansion) <= 220):
        return False
    if expansion.upper() == abbr.upper():
        return False
    if not re.search(r"[A-Za-z]{2}", expansion):
        return False
    if expansion.lower().startswith(("see ", "e.g.", "i.e.")):
        return False
    if expansion.count(" ") == 0 and len(expansion) < 8:
        return False
    if expansion.isupper() and len(expansion.split()) < 2:
        return False
    return True


def _add(
    found: list[dict[str, Any]],
    *,
    abbr: str,
    expansion: str,
    page: int,
    section: str,
    method: str,
) -> None:
    abbr = _clean_space(abbr)
    expansion = _clean_space(expansion)
    if not _valid_abbr(abbr) or not _valid_expansion(expansion, abbr):
        return
    found.append(
        {
            "abbr": abbr,
            "expansion": expansion,
            "page": int(page),
            "section": _clean_space(section),
            "method": method,
            "confidence": "high" if method in {"glossary", "table"} else "medium",
        }
    )


def _parse_entry_line(line: str, page: int, section: str, found: list[dict[str, Any]]) -> bool:
    cleaned = _strip_numbering(line).strip()
    if not cleaned or len(cleaned) > 280:
        return False
    if TABLE_HEADER.match(cleaned):
        return True
    match = ENTRY_SEPARATOR.match(cleaned) or ENTRY_COLUMNS.match(cleaned)
    if match:
        _add(
            found,
            abbr=match.group(1),
            expansion=match.group(2),
            page=page,
            section=section,
            method="glossary",
        )
        return True
    if ";" in cleaned:
        matched = False
        for part in cleaned.split(";"):
            part = part.strip()
            if not part:
                continue
            inner = ENTRY_SEPARATOR.match(part) or ENTRY_COLUMNS.match(part)
            if inner:
                _add(
                    found,
                    abbr=inner.group(1),
                    expansion=inner.group(2),
                    page=page,
                    section=section,
                    method="glossary",
                )
                matched = True
        if matched:
            return True
    return False


def _page_section(line: str) -> str:
    cleaned = _clean_space(_strip_numbering(line))
    if 2 <= len(cleaned) <= 100 and not cleaned.endswith("."):
        return cleaned
    return ""


def _extract_glossary_sections(pages: list[dict[str, Any]], found: list[dict[str, Any]]) -> None:
    in_glossary = False
    glossary_pages = 0
    blank_run = 0
    section = ""
    for page in pages:
        page_number = int(page.get("page") or 0)
        lines = str(page.get("text") or "").splitlines()
        for line in lines:
            stripped = line.strip()
            if not stripped:
                blank_run += 1
                continue
            blank_run = 0
            heading = _strip_numbering(stripped)
            if GLOSSARY_HEADING.match(heading):
                in_glossary = True
                glossary_pages = 0
                section = heading
                continue
            if not in_glossary:
                continue
            if (
                NUMBERED_HEADING.match(stripped)
                or (
                    CHAPTER_HEADING.match(stripped)
                    and "  " not in stripped
                    and not _parse_entry_line(stripped, page_number, section, found)
                )
            ):
                in_glossary = False
                continue
            if _parse_entry_line(stripped, page_number, section, found):
                continue
            if len(stripped.split()) <= 4 and stripped.endswith(":"):
                section = _page_section(stripped)
        if in_glossary:
            glossary_pages += 1
            if glossary_pages > MAX_GLOSSARY_PAGES:
                in_glossary = False


def _extract_tables(pages: list[dict[str, Any]], found: list[dict[str, Any]]) -> None:
    for page in pages:
        page_number = int(page.get("page") or 0)
        for table in page.get("tables") or []:
            if not isinstance(table, dict):
                continue
            for row in table.get("rows") or []:
                if not isinstance(row, list) or len(row) < 2:
                    continue
                abbr = _clean_space(row[0])
                expansion = _clean_space(row[1])
                if TABLE_HEADER.match(abbr):
                    continue
                _add(
                    found,
                    abbr=abbr,
                    expansion=expansion,
                    page=page_number,
                    section="",
                    method="table",
                )


def _extract_inline(pages: list[dict[str, Any]], found: list[dict[str, Any]]) -> None:
    for page in pages:
        page_number = int(page.get("page") or 0)
        text = str(page.get("text") or "")
        for sentence in SENTENCE_SPLIT.split(text):
            sentence = _clean_space(sentence)
            if not (8 <= len(sentence) <= 500):
                continue
            for match in INLINE_FULL_FIRST.finditer(sentence):
                term, abbr = match.group(1), match.group(2)
                if not _valid_abbr(abbr):
                    continue
                if len(term.split()) < 2 and len(term) < 10:
                    continue
                if not any(char.islower() for char in term):
                    continue
                _add(
                    found,
                    abbr=abbr,
                    expansion=term,
                    page=page_number,
                    section="",
                    method="inline",
                )
            for match in INLINE_ABBR_FIRST.finditer(sentence):
                abbr, term = match.group(1), match.group(2)
                if not _valid_abbr(abbr):
                    continue
                if len(term.split()) < 2 and len(term) < 10:
                    continue
                _add(
                    found,
                    abbr=abbr,
                    expansion=term,
                    page=page_number,
                    section="",
                    method="inline",
                )


def _chunk_for_definition(
    entry: dict[str, Any],
    chunks_by_page: dict[int, list[dict[str, Any]]],
    all_chunks: list[dict[str, Any]],
) -> dict[str, Any] | None:
    candidates = chunks_by_page.get(int(entry.get("page") or 0)) or []
    if not candidates:
        page = int(entry.get("page") or 0)
        candidates = sorted(
            all_chunks,
            key=lambda chunk: abs(int(chunk.get("page") or 0) - page),
        )[:3]
    if not candidates:
        return None
    tokens = {
        token
        for token in re.findall(r"[a-z]{4,}", str(entry.get("expansion") or "").lower())
    }
    best: tuple[int, dict[str, Any]] | None = None
    for chunk in candidates:
        text = str(chunk.get("text") or "").lower()
        score = len(tokens & set(re.findall(r"[a-z]{4,}", text)))
        if entry["abbr"].lower() in text:
            score += 2
        if best is None or score > best[0]:
            best = (score, chunk)
    return best[1] if best else candidates[0]


def extract_glossary(
    pages: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    *,
    document_id: str,
    document_label: str,
) -> list[dict[str, Any]]:
    """Extract abbreviation definitions stated by one guideline document."""
    found: list[dict[str, Any]] = []
    _extract_glossary_sections(pages, found)
    _extract_tables(pages, found)
    _extract_inline(pages, found)

    chunks_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for chunk in chunks:
        chunks_by_page[int(chunk.get("page") or 0)].append(chunk)
    for page_chunks in chunks_by_page.values():
        page_chunks.sort(key=lambda chunk: int(chunk.get("chunkIndex") or 0))

    best: dict[tuple[str, str], dict[str, Any]] = {}
    for entry in found:
        key = (entry["abbr"].upper(), entry["expansion"].lower())
        current = best.get(key)
        if current is None or METHOD_PRIORITY.get(entry["method"], 0) > METHOD_PRIORITY.get(
            current["method"], 0
        ):
            best[key] = entry

    out: list[dict[str, Any]] = []
    for entry in best.values():
        matched = _chunk_for_definition(entry, chunks_by_page, chunks)
        out.append(
            {
                "abbr": entry["abbr"],
                "expansion": entry["expansion"],
                "documentId": document_id,
                "documentLabel": document_label,
                "chunkId": str(matched.get("_id")) if matched else None,
                "page": entry["page"],
                "section": entry["section"] or str((matched or {}).get("section") or ""),
                "method": entry["method"],
                "confidence": entry["confidence"],
            }
        )

    out.sort(key=lambda item: (item["abbr"].upper(), item["expansion"].lower()))
    return out[:MAX_ENTRIES]


def flatten(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten documents that store their entries in a nested list."""
    out: list[dict[str, Any]] = []
    for entry in entries:
        if isinstance(entry.get("entries"), list):
            out.extend(item for item in entry["entries"] if isinstance(item, dict))
        elif entry.get("abbr") and entry.get("expansion"):
            out.append(entry)
    return out


def _abbr_map(entries: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    mapping: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in flatten(entries):
        abbr = _clean_space(entry.get("abbr") or "")
        if not abbr:
            continue
        mapping[abbr.upper()].append(entry)
    return mapping


def _tokens(text: str, mapping: dict[str, list[dict[str, Any]]]) -> list[str]:
    tokens: list[str] = []
    for match in re.finditer(r"(?<![\w-])([A-Za-z][A-Za-z0-9&/.\-]{1,14})(?![\w-])", text or ""):
        token = match.group(1)
        if token.upper() in mapping:
            tokens.append(token.upper())
    return tokens


def lookup(entries: list[dict[str, Any]], text: str, *, limit: int = 15) -> list[dict[str, Any]]:
    """Return definitions for abbreviations that occur in `text`.

    An abbreviation with multiple definitions is returned once per definition
    and marked ambiguous, so the caller can show all alternatives.
    """
    mapping = _abbr_map(entries)
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, Any]] = []
    for abbr in _tokens(text, mapping):
        definitions = mapping.get(abbr) or []
        unique: dict[str, dict[str, Any]] = {}
        for definition in definitions:
            expansion = _clean_space(definition.get("expansion") or "")
            if expansion and expansion.lower() not in unique:
                unique[expansion.lower()] = definition
        for definition in unique.values():
            key = (abbr, str(definition.get("expansion") or "").lower())
            if key in seen:
                continue
            seen.add(key)
            alternatives = sorted(
                {
                    _clean_space(item.get("expansion") or "")
                    for item in definitions
                    if _clean_space(item.get("expansion") or "")
                }
            )
            out.append(
                {
                    **definition,
                    "abbr": abbr,
                    "ambiguous": len(alternatives) > 1,
                    "alternatives": alternatives,
                }
            )
            if len(out) >= limit:
                return out
    return out


def expand_query(query: str, entries: list[dict[str, Any]]) -> str:
    """Append guideline-defined expansions to a retrieval query."""
    matches = lookup(entries, query, limit=6)
    expansions: list[str] = []
    for match in matches:
        expansion = _clean_space(match.get("expansion") or "")
        if expansion and expansion.lower() not in query.lower() and expansion not in expansions:
            expansions.append(expansion)
    if not expansions:
        return query
    suffix = "; ".join(expansions[:3])
    return _clean_space(f"{query} ({suffix})")[:400]


def expand_plan(
    plan: list[dict[str, Any]], entries: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Expand abbreviations in every search query while keeping the original."""
    if not entries:
        return plan
    out: list[dict[str, Any]] = []
    for problem in plan:
        queries: list[str] = []
        for query in problem.get("queries") or []:
            expanded = expand_query(str(query), entries)
            if expanded not in queries:
                queries.append(expanded)
        facets: list[dict[str, Any]] = []
        for facet in problem.get("facets") or []:
            facet = dict(facet)
            facet["query"] = expand_query(str(facet.get("query") or ""), entries)
            facets.append(facet)
        out.append(
            {**problem, "queries": queries or problem.get("queries"), "facets": facets}
        )
    return out


def for_answer(entries: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    """Select the definitions worth showing beside an answer."""
    matches = lookup(entries, text, limit=20)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for match in matches:
        key = str(match.get("abbr") or "").upper()
        if key in seen:
            continue
        seen.add(key)
        out.append(
            {
                "abbr": match.get("abbr"),
                "expansion": match.get("expansion"),
                "documentId": match.get("documentId"),
                "documentLabel": match.get("documentLabel"),
                "chunkId": match.get("chunkId"),
                "page": match.get("page"),
                "section": match.get("section"),
                "method": match.get("method"),
                "ambiguous": bool(match.get("ambiguous")),
                "alternatives": match.get("alternatives") or [],
            }
        )
        if len(out) >= 15:
            break
    return out
