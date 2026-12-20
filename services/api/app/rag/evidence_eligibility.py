"""Deterministic evidence-eligibility classifier for guideline units.

The classifier labels a chunk unit as non-evidence when its text is front
matter, a table of contents, a reference list, acknowledgements / author list
/ conflict-of-interest text, an abbreviations list, an index, or a cover /
front-matter block.  Everything else is evidence-eligible (``None``).

Design rules:
- Deterministic: regexes and line statistics only, no LLM and no randomness.
- Page-aware but unit-level: page-level signals (TOC leader density, reference
  entry density, abbreviation pair density) only *support* a decision; the
  unit's own text must still match the category pattern.
- Tables are never classified as non-evidence here (``is_table=True`` returns
  ``None``): tables are clinical evidence candidates even when they contain
  citation-like strings or page numbers.
- Boilerplate running headers/footers are ignored before classification so a
  journal footer cannot turn a body paragraph into a cover/reference unit.

Task 2 uses this module for the BASELINE_v3 audit counts; Task 3 wires the
labels into indexing and retrieval policy.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal, overload

NON_EVIDENCE_TYPES: tuple[str, ...] = (
    "cover",
    "toc",
    "references",
    "acknowledgements",
    "abbreviations",
    "index",
)

# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

_DOTTED_LEADER = re.compile(r"(?:\.{4,}|…{2,}|\.\s*\.\s*\.\s*\.)")
_TRAILING_PAGE = re.compile(
    r"(?:\s|\.{2,}|…+)(\d{1,4}|[ivxlcdm]{1,8})\s*$", re.IGNORECASE
)
_TABLE_FIG_START = re.compile(
    r"^(?:Table|Figure|Fig\.|Appendix|Chapter|Box|Section|Part)\s+[A-Z0-9]",
    re.IGNORECASE,
)
_SECTION_NUM_START = re.compile(r"^\d+(?:\.\d+)*\.?\s+\S")
_ROMAN_PAGE = re.compile(
    r"^(?:i{1,3}|iv|v|vi{1,3}|ix|x{1,3}|xi{1,3}|xii)$", re.IGNORECASE
)
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_REF_DOI = re.compile(r"(?i)\b(?:doi|pmid)\b|10\.\d{4,9}/")
# Formatting that appears inside reference-list entries.
_REF_VOLUME_YEAR = re.compile(
    r"\b(?:19|20)\d{2}\s*[;:]\s*\d+\s*(?:[:(–\-]|\b)"
)
_REF_ETAL = re.compile(r"\bet al\.?\s*(?:\(|,|\s)+(?:19|20)\d{2}")
# Reference entry starts: "11." on its own line (KDIGO), "11. Author", or
# ESC-style "1 Mazzolai L,".
_REF_NUMBERED = re.compile(
    r"^\s*(\d{1,4})\.\s*$"
    r"|^\s*(\d{1,4})\.\s+(?=[A-Z])"
    r"|^\s*(\d{1,4})\s+(?:[a-z]{2,}\s+)?[A-Z][a-zà-ÿ'’\-]+[A-Za-zà-ÿ'’\-]*\s+[A-Z]{1,3}[,.]"
)
# ESC reference lists put the entry number on its own line right before the
# author line ("5\nde Miguel-Diez J, Jimenez-Garcia R, ...").
_REF_ENTRY_AUTHOR = re.compile(
    r"^(?:[A-Z][a-zà-ÿ'’\-]+|[a-z]{2,}\s+[A-Z][a-zà-ÿ'’\-]+)"
    r"(?:\s+[A-Z][a-zà-ÿ'’\-]+)*\s+[A-Z]{1,3}[,.]"
)
_REF_AUTHOR_START = re.compile(
    r"^(?:[A-Z][A-Za-z'’\-]+,\s+[A-Z]{1,3}(?:[,\s]|$)"
    r"|(?:[A-Z][a-zà-ÿ'’\-]+|[a-z]{2,}\s+[A-Z][a-zà-ÿ'’\-]+)\s+[A-Z]{1,3}[,.])"
)
_JOURNAL_RE = re.compile(
    r"\b(?:N Engl J Med|Lancet|JAMA|BMJ|Ann Intern Med|Intensive Care Med|"
    r"Crit Care Med|Am J Respir Crit Care Med|Clin Infect Dis|Eur Heart J|"
    r"Eur Respir J|Kidney Int|J Am Soc Nephrol|Cochrane|Chest|Crit Care|"
    r"Am J Kidney Dis|PLoS|BMC|J Crit Care|Shock|Ann Intensive Care|CJASN|"
    r"JASN|Nephrol Dial Transplant|Clin J Am Soc Nephrol|"
    r"J Antimicrob Chemother|Antimicrob Agents Chemother|Ann Pharmacother|"
    r"Pharmacotherapy|J Hosp Med|Infect Control Hosp Epidemiol|"
    r"Clin Microbiol Rev|J Infect Dis|Eur J Clin Microbiol Infect Dis)\b"
)

_ABBREV_HEADING = re.compile(r"(?i)\b(?:abbreviations?|acronyms?)\b")
_ABBREV_PAIR = re.compile(
    r"^[A-Za-z][A-Za-z0-9\-./]{0,13}(?:\s[A-Z0-9]{1,3})?\s{1,6}"
    r"[A-Za-z][A-Za-z0-9 ,;()/’'\-]{3,}$"
)
_ABBREV_TOKEN = re.compile(
    r"^[A-Za-z][A-Za-z0-9\-./]{0,13}(?:\s[A-Z0-9]{1,3})?$"
)

_ACK_HEADING = re.compile(
    r"(?i)^\s*(?:acknowledg(?:e)?ments?|potential conflicts? of interest|"
    r"conflicts? of interest|author disclosures?|financial disclosures?|"
    r"disclosures?|committee composition|work group membership|"
    r"author/task force members?|document reviewers?)\s*:?\s*$"
)
_ACK_HEADING_SEARCH = (
    "disclosure",
    "work group membership",
    "committee composition",
    "acknowledg",
    "document reviewers",
    "author/task force",
    "conflict of interest",
)
_ACK_STRONG = re.compile(
    r"(?i)(?:author disclosures?\s*:|potential conflict of interest|"
    r"potential conflicts of interest|the panel expresses its gratitude|"
    r"the authors thank|all other authors report no potential conflicts|"
    r"no potential conflicts|icmje form for disclosure|financial disclosure|"
    r"reports? grants? from|personal fees? from|served as a consultant|"
    r"received research support|stock options?|equity interests?|"
    r"speaker'?s? bureaus?|has served on the advisory committee|"
    r"served on an advisory committee|received grant support|"
    r"potential conflicts? of interest\.|no conflict\.|"
    r"disclosure and management of potential conflicts|"
    r"members of the committee are as follows|committee composition|"
    r"author/task force members?:|author/task force member affiliations:|"
    r"document reviewers?:)"
)
_DEGREE_RE = re.compile(
    r"(?i)\b(?:M\.D\.|Ph\.D\.|M\.Sc\.|M\.S\.|M\.P\.H\.|A\.P\.R\.N\.|M\.S\.N\.|"
    r"R\.R\.T\.|J\.D\.|R\.N\.|M\.B\.B\.S\.|F\.R\.C\.P\.|F\.A\.C\.P\.|D\.O\.|"
    r"M\.B\.A\.|M\.L\.S\.)"
)
_AFFIL_RE = re.compile(
    r"(?i)\b(?:department of|division of|university|school of medicine|"
    r"medical center|medical school|hospital|institute|college of medicine|"
    r"universit[äéà]t|hôpital|national heart|foundation|centre|center for)\b"
)
_AFFIL_LINE_START = re.compile(
    r"^\d{0,3}\s*(?:Department|Division|School|University|Hospital|Institute|"
    r"College|Center|Centre|Medical School|Foundation)\b"
)

_COVER_STRONG = re.compile(
    r"(?i)(?:copyright\s*©|©\s*(?:19|20)\d{2}|all rights reserved|"
    r"\bdoi:\s*10\.|\bhttps?://doi\.org/10\.|"
    r"cite this article as|reprints? or correspondence|correspondence:|"
    r"received\s+\d{1,2}\s+\w+\s+(?:19|20)\d{2}.*accepted|"
    r"internet address:|this is a draft document shared for public review|"
    r"public review draft|am j respir crit care med vol|"
    r"reproduced by permission|no part of the esc guidelines may be translated|"
    r"the disclosure forms of all experts|supplementary data with additional|"
    r"this article is simultaneously published|"
    r"co-first authors|co-senior authors|full author information is available|"
    r"permission can be obtained upon submission|"
    r"these versions are abridged)"
)
_COVER_LINE_START = re.compile(
    r"(?i)^\s*(?:correspondence:|reprints? or correspondence|e-mail:|"
    r"cite this article as|doi:\s*10\.)"
)
_MASTHEAD_COMPACT = {
    "CLINICALINFECTIOUSDISEASES",
    "IDSAGUIDELINE",
    "IDSAGUIDELINES",
    "GUIDELINES",
    "AMERICANTHORACICSOCIETY",
    "AMERICANTHORACICSOCIETYDOCUMENTS",
    "INTENSIVECAREMED",
    "@ERSPUBLICATIONS",
    "ERJERSJOURNALSCOM",
}
_PREAMBLE_RE = re.compile(
    r"(?i)\b(?:guidelines summarize and evaluate available evidence|"
    r"the esc carries out a number of registries|"
    r"the members of this task force were selected by the esc|"
    r"guidelines and their recommendations should facilitate decision making|"
    r"this publication in the european respiratory journal comprises a reprint|"
    r"the national societies of the esc are encouraged|"
    r"it is important to realize that guidelines cannot always account)\b"
)
_FRONT_MATTER_HEADING = (
    "notice",
    "use of the clinical practice guideline",
    "preamble",
    "disclaimer",
)
_INDEX_HEADING = re.compile(r"(?i)^\s*index\s*$")
_INDEX_LINE = re.compile(r"^[A-Za-z][^.]{1,60},\s*\d{1,4}(?:[–\-]\d{1,4})?\s*$")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _lines(text: str) -> list[str]:
    return [line.strip() for line in str(text or "").splitlines() if line.strip()]


def _is_running_line(line: str, page_number: int | None) -> bool:
    """True for running headers, footers, page numbers and download stamps."""
    low = line.lower()
    if _ROMAN_PAGE.match(line) or re.fullmatch(r"\d{1,4}", line):
        return True
    if line == "DRAFT":
        return True
    if low.startswith(("http://", "https://", "www.")) and len(line) < 200:
        if not re.search(r"[.!?]\s+[A-Z]", line) or "download" in low:
            return True
    if low.startswith("downloaded from") and ("by guest" in low or len(line) < 40):
        return True
    if "by guest on" in low:
        return True
    if "by guest" in low and (
        "licens" in low or "downloaded" in low or "please see" in low
    ):
        return True
    if re.search(r"(?i)\bCID\s+\d{4}:\d+\b", line) and ("•" in line or "|" in line):
        return True
    # Journal footers such as "e61 • CID 2016:63 • Kalil et al" or
    # "| S.V. KONSTANTINIDES ET AL": case-sensitive all-caps author surnames,
    # so a table caption like "Table 6 | Severity staging system" never matches.
    if (
        re.search(
            r"\|\s*(?:[A-Z]\.\s*)*[A-Z]{2,}(?:\s+[A-Z]{2,})*(?:\s+ET AL\.?)?\s*$",
            line,
        )
        and len(line) < 160
    ):
        return True
    if re.search(r"(?i)\bET AL\.?\s*$", line) and len(line) < 160:
        return True
    if re.search(
        r"(?i)^(?:am j respir crit care med vol|eur respir j \d{4}|"
        r"intensive care med https?://)",
        line,
    ):
        return True
    if re.search(
        r"(?i)\b(?:e\d+\s*•\s*CID|CID\s+\d{4}:\d+\s*\(|"
        r"Practice Guidelines for Bacterial Meningitis\s*•)",
        line,
    ):
        return True
    if page_number and page_number > 1 and low in {
        "american thoracic society documents",
        "american thoracic society",
        "draft",
    }:
        return True
    return False


def _content_lines(text: str, page_number: int | None = None) -> list[str]:
    raw = _lines(text)
    out: list[str] = []
    for index, line in enumerate(raw):
        if _is_running_line(line, page_number):
            # A bare number is a page number unless it introduces a
            # reference-list entry ("5" followed by "de Miguel-Diez J, ...").
            if (
                re.fullmatch(r"\d{1,4}", line)
                and index + 1 < len(raw)
                and _REF_ENTRY_AUTHOR.match(raw[index + 1])
            ):
                out.append(line)
            continue
        out.append(line)
    return out


def _entry_count(content: Sequence[str]) -> int:
    """Count numbered reference entries, including standalone entry numbers."""
    count = 0
    for index, line in enumerate(content):
        if _REF_NUMBERED.match(line):
            count += 1
        elif (
            re.fullmatch(r"\d{1,4}", line)
            and index + 1 < len(content)
            and _REF_ENTRY_AUTHOR.match(content[index + 1])
        ):
            count += 1
    return count


def _is_masthead(line: str) -> bool:
    compact = re.sub(r"[^A-Za-z@]", "", line).upper()
    return compact in _MASTHEAD_COMPACT


def _is_abbrev_token(token: str) -> bool:
    token = token.strip()
    if not token or len(token) > 16 or len(token.split()) > 2:
        return False
    return sum(1 for ch in token if ch.isupper()) >= 2


def _is_abbrev_pair(line: str) -> bool:
    if not _ABBREV_PAIR.match(line):
        return False
    parts = line.split()
    for split in range(1, min(3, len(parts)) + 1):
        if _is_abbrev_token(" ".join(parts[:split])):
            return True
    return False


def _count_alternating_abbrev(lines: Sequence[str]) -> int:
    count = 0
    for index in range(len(lines) - 1):
        if (
            _is_abbrev_token(lines[index])
            and not _is_abbrev_token(lines[index + 1])
            and len(lines[index + 1]) > 6
        ):
            count += 1
    return count


# ---------------------------------------------------------------------------
# Page signals
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PageSignals:
    line_count: int
    content_line_count: int
    leader_count: int
    trailing_count: int
    numbered_entry_count: int
    ref_signal_count: int
    year_count: int
    abbrev_pair_count: int
    index_count: int
    toc_entry_pairs: int
    country_author_count: int
    affiliation_line_count: int
    toc_like: bool
    reference_like: bool
    abbreviation_like: bool
    index_like: bool
    abbrev_heading_line: bool
    author_page_like: bool
    affiliation_page_like: bool


@lru_cache(maxsize=512)
def analyze_page(text: str) -> PageSignals:
    """Compute page-level evidence signals from page text."""
    lines = _lines(text)
    content = _content_lines(text, None)
    n = len(lines)
    cn = len(content)
    if not n:
        return PageSignals(
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            False, False, False, False, False, False, False,
        )
    leader = sum(1 for line in lines if _DOTTED_LEADER.search(line))
    trailing = sum(
        1
        for line in content
        if _TRAILING_PAGE.search(line) and not line.endswith((".", ";", ","))
    )
    entries = _entry_count(content)
    ref_signal = sum(
        1
        for line in content
        if _REF_VOLUME_YEAR.search(line)
        or _REF_DOI.search(line)
        or _REF_ETAL.search(line)
        or _REF_AUTHOR_START.match(line)
    )
    years = sum(1 for line in content if _YEAR_RE.search(line))
    pairs = sum(1 for line in content if _is_abbrev_pair(line))
    pairs = max(pairs, _count_alternating_abbrev(content))
    index_lines = sum(1 for line in content if _INDEX_LINE.match(line))
    # TOC pages often place the page number on its own line right after the
    # entry line ("Table 38. ... \n 225").
    entry_pairs = 0
    raw = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    for index, line in enumerate(raw[:-1]):
        if _TABLE_FIG_START.match(line) or _SECTION_NUM_START.match(line):
            nxt = raw[index + 1]
            if re.fullmatch(r"\d{1,4}|[ivxlcdm]{1,8}", nxt, re.IGNORECASE):
                entry_pairs += 1
    countries = len(
        re.findall(r"\([A-Z][a-z]+(?:/[A-Z][a-z]+)?\)", " ".join(content))
    )
    affil_lines = sum(1 for line in content if _AFFIL_LINE_START.match(line))

    reference_like = (
        entries >= 4
        and ref_signal >= max(3, int(entries * 0.5))
        and years >= max(3, int(entries * 0.5))
    ) or (
        ref_signal >= max(8, int(cn * 0.45))
        and years >= max(5, int(cn * 0.25))
    )
    tf_start = sum(
        1
        for line in content
        if _TABLE_FIG_START.match(line) or _SECTION_NUM_START.match(line)
    )
    toc_like = (
        (leader >= 3 and leader / max(1, cn) >= 0.3)
        or (
            trailing >= 4
            and trailing / max(1, cn) >= 0.4
            and tf_start >= max(2, int(trailing * 0.5))
        )
        or (entry_pairs >= 4 and tf_start >= 4)
    )
    abbreviation_like = pairs >= max(6, int(cn * 0.45))
    abbrev_heading_line = any(
        _ABBREV_HEADING.search(line) and len(line) < 80 for line in lines[:4]
    )
    index_like = index_lines >= max(5, int(cn * 0.5))
    author_page_like = countries >= 4 or affil_lines >= 4
    return PageSignals(
        line_count=n,
        content_line_count=cn,
        leader_count=leader,
        trailing_count=trailing,
        numbered_entry_count=entries,
        ref_signal_count=ref_signal,
        year_count=years,
        abbrev_pair_count=pairs,
        index_count=index_lines,
        toc_entry_pairs=entry_pairs,
        country_author_count=countries,
        affiliation_line_count=affil_lines,
        toc_like=toc_like,
        reference_like=reference_like,
        abbreviation_like=abbreviation_like,
        index_like=index_like,
        abbrev_heading_line=abbrev_heading_line,
        author_page_like=author_page_like,
        affiliation_page_like=affil_lines >= 4,
    )


# ---------------------------------------------------------------------------
# Unit-level category rules
# ---------------------------------------------------------------------------


def _heading(section: str | None, section_path: Sequence[str] | None) -> str:
    parts: list[str] = []
    if section_path:
        parts.extend(str(part) for part in section_path if part)
    if section:
        parts.append(str(section))
    return " ".join(parts)


def _index_reason(
    text: str,
    section: str | None,
    section_path: Sequence[str] | None,
    signals: PageSignals | None,
    page_number: int | None,
) -> str | None:
    content = _content_lines(text, page_number)
    heading = _heading(section, section_path)
    if _INDEX_HEADING.match(heading or "") or (
        section_path and any(_INDEX_HEADING.match(str(part)) for part in section_path)
    ):
        return "index_heading"
    index_lines = sum(1 for line in content if _INDEX_LINE.match(line))
    if index_lines >= max(3, int(len(content) * 0.6)):
        return "index_lines"
    if signals and signals.index_like and index_lines >= 1:
        return "index_page"
    return None


def _abbrev_reason(
    text: str,
    section: str | None,
    section_path: Sequence[str] | None,
    signals: PageSignals | None,
    page_number: int | None,
) -> str | None:
    content = _content_lines(text, page_number)
    heading = _heading(section, section_path)
    pairs = sum(1 for line in content if _is_abbrev_pair(line))
    pairs = max(pairs, _count_alternating_abbrev(content))
    ratio = pairs / max(1, len(content))
    if _ABBREV_HEADING.search(heading) and (
        pairs >= 2 or ratio >= 0.4 or len(content) <= 4
    ):
        return "abbrev_heading"
    if (
        signals
        and (signals.abbreviation_like or signals.abbrev_heading_line)
        and ratio >= 0.35
        and pairs >= 3
    ):
        return "abbrev_page"
    if len(content) >= 4 and ratio >= 0.7 and pairs >= 4:
        return "abbrev_pairs"
    return None


_TOC_PROSE_RE = re.compile(
    r"(?i)\b(?:we\s+recommend|we\s+suggest|should\s+be|is\s+recommended|"
    r"are\s+recommended|recommendation\s+\d|patients?\s+with|in\s+patients|"
    r"there\s+is|have\s+been)\b"
)


def _looks_like_toc_entry(line: str) -> bool:
    """True for a contents-style line ending in a page number.

    Rejects clinical sentences that happen to end in a number ("... (Class I,
    Level A). Page 46") so recommendation text is never treated as a TOC.
    """
    if len(line) > 160 or _TOC_PROSE_RE.search(line):
        return False
    stripped = _TRAILING_PAGE.sub("", line).strip()
    if not stripped or stripped.endswith((".", ";", ",")):
        return False
    if len(stripped.split()) > 18:
        return False
    body = stripped
    if _TABLE_FIG_START.match(body):
        body = re.sub(
            r"^(?:Table|Figure|Fig\.|Appendix|Chapter|Box|Section|Part)"
            r"\s+[A-Z0-9]+\.?",
            "",
            body,
            count=1,
        )
    elif _SECTION_NUM_START.match(body):
        body = re.sub(r"^\d+(?:\.\d+)*\.?", "", body, count=1)
    return not re.search(r"[.!?]\s+[A-Z]", body)


def _toc_reason(
    text: str,
    section: str | None,
    section_path: Sequence[str] | None,
    signals: PageSignals | None,
    page_number: int | None,
) -> str | None:
    content = _content_lines(text, page_number)
    if not content:
        return None
    heading = _heading(section, section_path).lower()
    leaders = sum(1 for line in content if _DOTTED_LEADER.search(line))
    if leaders >= 2 or (
        leaders >= 1 and any(_TRAILING_PAGE.search(line) for line in content)
    ):
        return "leaders"
    trailing = [
        line
        for line in content
        if _TRAILING_PAGE.search(line) and _looks_like_toc_entry(line)
    ]
    tf_start = [
        line
        for line in content
        if _TABLE_FIG_START.match(line) or _SECTION_NUM_START.match(line)
    ]
    heading_toc = bool(
        re.search(
            r"(?i)(?:^|\b)(?:table of contents|contents|list of tables|"
            r"list of figures|tables|figures|supplementary material)(?:\b|$)",
            heading,
        )
    )
    if heading_toc:
        if re.search(r"(?i)\b(?:table of contents|contents)\b", heading):
            return "heading_contents"
        if tf_start or trailing:
            return "heading_toc"
    if (
        len(content) >= 2
        and len(trailing) >= max(2, int(len(content) * 0.6))
        and tf_start
    ):
        return "trailing_entries"
    if signals and signals.toc_like:
        if tf_start and (trailing or signals.toc_entry_pairs >= 2):
            return "page_toc"
        if len(tf_start) >= 2 and signals.toc_entry_pairs >= 2:
            return "page_toc"
    return None


def _looks_like_author_line(line: str) -> bool:
    if re.search(r"\([A-Z][a-z]+(?:/[A-Z][a-z]+)?\)", line):
        return True
    if _DEGREE_RE.search(line):
        return True
    if _AFFIL_RE.search(line):
        return True
    if re.search(r"\b[A-Z][a-z]+(?:\s+[A-Z]\.){1,3}\s+[A-Z][a-z]+", line):
        return True
    if re.search(
        r"[A-Z][a-zà-ÿ'’\-]+(?:\s+[A-Z]\.)*\s+[A-Z][a-zà-ÿ'’\-]+(?:\d+|,\d+)",
        line,
    ):
        return True
    if re.search(r"\b[A-Z][a-z]+ [A-Z][a-z]+,\s*[A-Z][a-z]+", line):
        return True
    return False


def _ack_reason(
    text: str,
    section: str | None,
    section_path: Sequence[str] | None,
    signals: PageSignals | None,
    page_number: int | None,
) -> str | None:
    content = _content_lines(text, page_number)
    heading = _heading(section, section_path)
    if _ACK_HEADING.match(heading or ""):
        return "ack_heading"
    low_heading = (heading or "").lower()
    if (
        any(key in low_heading for key in _ACK_HEADING_SEARCH)
        and content
        and not re.fullmatch(r"[ivxlcdm\d]+", content[0], re.IGNORECASE)
    ):
        return "ack_heading_search"
    body = " ".join(content) if content else ""
    hits = _ACK_STRONG.findall(body)
    if len(hits) >= 2:
        return "ack_markers"
    if hits and len(content) <= 3:
        return "ack_short"
    # Author/committee blocks are lists of names, degrees and affiliations.
    # Mixed units (a clinical paragraph that happens to end with a committee
    # list or an author footnote) must stay eligible, so every rule below also
    # requires that the matching lines dominate the unit.
    n_lines = max(1, len(content))
    degree_lines = sum(1 for line in content if _DEGREE_RE.search(line))
    if degree_lines >= 3 and degree_lines / n_lines >= 0.5:
        return "degrees"
    initials = len(
        re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z]\.){1,3}\s+[A-Z][a-z]+", body)
    )
    initials_lines = sum(
        1
        for line in content
        if re.search(r"\b[A-Z][a-z]+(?:\s+[A-Z]\.){1,3}\s+[A-Z][a-z]+", line)
    )
    if initials >= 4 and initials_lines / n_lines >= 0.4:
        return "author_list"
    superscript_names = len(
        re.findall(
            r"[A-Z][a-zà-ÿ'’\-]+(?:\s+[A-Z]\.)*\s+[A-Z][a-zà-ÿ'’\-]+(?:\d+|,\d+)",
            body,
        )
    )
    superscript_lines = sum(
        1
        for line in content
        if re.search(
            r"[A-Z][a-zà-ÿ'’\-]+(?:\s+[A-Z]\.)*\s+[A-Z][a-zà-ÿ'’\-]+(?:\d+|,\d+)",
            line,
        )
    )
    if superscript_names >= 4 and superscript_lines / n_lines >= 0.4:
        return "author_list_superscript"
    countries = len(
        re.findall(r"\([A-Z][a-z]+(?:/[A-Z][a-z]+)?\)", body)
    )
    country_lines = sum(
        1
        for line in content
        if re.search(r"\([A-Z][a-z]+(?:/[A-Z][a-z]+)?\)", line)
    )
    if countries >= 4 and country_lines / n_lines >= 0.4:
        return "author_list_country"
    societies = len(
        re.findall(r"[A-Z][a-z]+:\s+[A-Z][^;]{3,90}(?:Society|Association)", body)
    )
    if societies >= 2:
        return "reviewer_societies"
    affil_lines = sum(
        1
        for line in content
        if _AFFIL_RE.search(line)
        and ("," in line or ";" in line)
        and re.search(
            r"(?i)\b(?:department|division|university|hospital|institute|"
            r"school|college|foundation|centre|center)\b",
            line,
        )
    )
    if affil_lines >= 3 and affil_lines / n_lines >= 0.6:
        return "affiliations"
    if signals and signals.author_page_like:
        author_lines = sum(
            1
            for line in content
            if _looks_like_author_line(line)
        )
        if author_lines >= 2 and author_lines / n_lines >= 0.3:
            return "author_page"
    if (
        signals
        and signals.affiliation_page_like
        and affil_lines >= 3
        and affil_lines / n_lines >= 0.5
    ):
        return "affiliation_page"
    if initials >= 2 and re.search(
        r"(?i)\b(?:committee|subcommittee|work group|reviewers?)\b", heading
    ):
        return "committee"
    return None


def _ref_reason(
    text: str,
    section: str | None,
    section_path: Sequence[str] | None,
    signals: PageSignals | None,
    page_number: int | None,
) -> str | None:
    content = _content_lines(text, page_number)
    path_ref = bool(
        section_path
        and any(
            re.match(
                r"(?i)^\s*(?:references|bibliography|reference list)\s*$",
                str(part).strip(),
            )
            for part in section_path
        )
    )
    leaf_ref = bool(
        section
        and re.match(
            r"(?i)^\s*(?:references|bibliography|reference list)\s*$",
            str(section).strip(),
        )
    )
    if path_ref or leaf_ref:
        return "heading"
    if not content:
        return None
    if re.match(r"(?i)^\s*references\b", content[0]) and len(content) >= 2:
        return "references_heading_text"
    body = " ".join(content)
    rec_like = bool(
        re.search(
            r"(?i)\b(?:we\s+recommend|we\s+suggest|should\s+be|"
            r"recommendation\s+\d+)\b",
            body,
        )
    )
    entries = _entry_count(content)
    vol_year = sum(1 for line in content if _REF_VOLUME_YEAR.search(line))
    dois = sum(1 for line in content if _REF_DOI.search(line))
    etal = sum(1 for line in content if _REF_ETAL.search(line))
    author_starts = sum(1 for line in content if _REF_AUTHOR_START.match(line))
    journal_year = sum(
        1
        for line in content
        if _JOURNAL_RE.search(line) and _YEAR_RE.search(line)
    )
    if rec_like and vol_year == 0 and dois == 0 and etal == 0 and journal_year == 0:
        return None
    if entries >= 2 and (
        vol_year >= 1 or dois >= 1 or etal >= 1 or journal_year >= 1
    ):
        return "numbered_entries"
    if (
        entries >= 1
        and (vol_year >= 1 or dois >= 1)
        and (etal >= 1 or journal_year >= 1 or len(content) <= 4)
    ):
        return "numbered_entry_signal"
    if signals and signals.reference_like:
        if (vol_year >= 1 and (journal_year >= 1 or etal >= 1 or author_starts >= 1)) or dois >= 1:
            return "ref_page_signal"
        if entries >= 1 and (_YEAR_RE.search(text) or dois >= 1):
            return "ref_page_numbered"
        if author_starts >= 2 and _YEAR_RE.search(text):
            return "ref_page_authors"
    return None


def _cover_reason(
    text: str,
    section: str | None,
    section_path: Sequence[str] | None,
    signals: PageSignals | None,
    page_number: int | None,
    page_count: int | None,
) -> str | None:
    content = _content_lines(text, page_number)
    if not content:
        return "boilerplate_only"
    heading = _heading(section, section_path).lower()
    if any(key in heading for key in _FRONT_MATTER_HEADING):
        return "front_matter_heading"
    body = " ".join(content)
    if _PREAMBLE_RE.search(body):
        initials_n = len(
            re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z]\.){1,3}\s+[A-Z][a-z]+", body)
        )
        sup_n = len(
            re.findall(
                r"[A-Z][a-zà-ÿ'’\-]+(?:\s+[A-Z]\.)*\s+[A-Z][a-zà-ÿ'’\-]+(?:\d+|,\d+)",
                body,
            )
        )
        if (
            len(_DEGREE_RE.findall(body)) < 3
            and initials_n < 4
            and sup_n < 4
        ):
            return "preamble"
    marker_lines = sum(1 for line in content if _COVER_STRONG.search(line))
    if marker_lines >= 2 and marker_lines / len(content) >= 0.5:
        return "cover_markers"
    if marker_lines >= 1 and len(content) <= 4:
        return "cover_short"
    if _COVER_LINE_START.match(content[0]):
        return "cover_line_start"
    masthead = sum(1 for line in content if _is_masthead(line))
    if masthead >= 1 and page_number == 1 and len(content) <= 4:
        return "masthead"
    if (
        page_number == 1
        and re.search(
            r"(?i)\b(?:guidelines? for|clinical practice guideline|"
            r"practice guidelines|management of)\b",
            body,
        )
        and len(body) < 400
        and not re.search(r"(?i)\b(?:patients? should|we recommend|we suggest)\b", body)
    ):
        return "title_block"
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@overload
def classify_unit(
    text: str,
    *,
    section: str | None = None,
    section_path: Sequence[str] | None = None,
    page_signals: PageSignals | None = None,
    page_number: int | None = None,
    page_count: int | None = None,
    is_table: bool = False,
    return_reason: Literal[False] = False,
) -> str | None: ...


@overload
def classify_unit(
    text: str,
    *,
    section: str | None = None,
    section_path: Sequence[str] | None = None,
    page_signals: PageSignals | None = None,
    page_number: int | None = None,
    page_count: int | None = None,
    is_table: bool = False,
    return_reason: Literal[True],
) -> tuple[str | None, str | None]: ...


def classify_unit(
    text: str,
    *,
    section: str | None = None,
    section_path: Sequence[str] | None = None,
    page_signals: PageSignals | None = None,
    page_number: int | None = None,
    page_count: int | None = None,
    is_table: bool = False,
    return_reason: bool = False,
) -> str | None | tuple[str | None, str | None]:
    """Return the non-evidence type of a unit, or ``None`` if eligible.

    ``is_table=True`` always returns ``None`` (tables stay evidence candidates).
    ``return_reason=True`` returns ``(type, rule_name)`` for debugging/tests.
    """
    if is_table or not str(text or "").strip():
        return (None, None) if return_reason else None
    checks = (
        ("index", _index_reason),
        ("abbreviations", _abbrev_reason),
        ("toc", _toc_reason),
        ("acknowledgements", _ack_reason),
        ("references", _ref_reason),
    )
    for label, rule in checks:
        reason = rule(text, section, section_path, page_signals, page_number)
        if reason:
            return (label, reason) if return_reason else label
    cover_reason = _cover_reason(
        text,
        section,
        section_path,
        page_signals,
        page_number,
        page_count,
    )
    if cover_reason:
        return ("cover", cover_reason) if return_reason else "cover"
    return (None, None) if return_reason else None


def annotate_units(
    units: Sequence[dict[str, Any]],
    pages: Sequence[Mapping[str, Any]] | None = None,
    *,
    page_signals: Mapping[int, PageSignals] | None = None,
    page_count: int | None = None,
) -> list[dict[str, Any]]:
    """Label every unit in place with ``evidenceEligible``/``nonEvidenceType``.

    ``pages`` supplies page texts for the page-level signals. When only
    ``page_signals`` is given (for example a cache of parsed PDFs) the page
    count may be passed explicitly.
    """
    signals: dict[int, PageSignals] = dict(page_signals or {})
    if pages:
        if page_count is None:
            page_count = len(pages)
        if not signals:
            for page_rec in pages:
                number = int(page_rec.get("page") or 0)
                signals[number] = analyze_page(str(page_rec.get("text") or ""))
    for unit in units:
        page_no = int(unit.get("page") or 0)
        is_table = str(unit.get("unitType") or "") == "table" or bool(
            unit.get("table")
        )
        label = classify_unit(
            str(unit.get("text") or ""),
            section=unit.get("section"),
            section_path=unit.get("sectionPath") or unit.get("section_path"),
            page_signals=signals.get(page_no),
            page_number=page_no or None,
            page_count=page_count,
            is_table=is_table,
        )
        unit["evidenceEligible"] = label is None
        unit["nonEvidenceType"] = label
    return list(units)


def classify_units(
    units: Iterable[Mapping[str, Any]],
    pages: Sequence[Mapping[str, Any]] | None = None,
) -> list[str | None]:
    """Classify a sequence of unit dicts (``text``, ``section``, ``sectionPath``,
    ``page``, ``unitType``) using page texts when supplied."""
    page_signals: dict[int, PageSignals] = {}
    page_count: int | None = None
    if pages:
        page_count = len(pages)
        for page_rec in pages:
            number = int(page_rec.get("page") or 0)
            page_signals[number] = analyze_page(str(page_rec.get("text") or ""))
    results: list[str | None] = []
    for unit in units:
        page_no = int(unit.get("page") or 0)
        is_table = str(unit.get("unitType") or "") == "table" or bool(
            unit.get("table")
        )
        results.append(
            classify_unit(
                str(unit.get("text") or ""),
                section=unit.get("section"),
                section_path=unit.get("sectionPath") or unit.get("section_path"),
                page_signals=page_signals.get(page_no),
                page_number=page_no or None,
                page_count=page_count,
                is_table=is_table,
            )
        )
    return results
