"""Deterministic recommendation adapters (Phase C2).

Each adapter recognises one guideline grade convention and returns verbatim
character spans.  Adapters only locate spans; the deterministic unit builder
slices ``source[start:end]`` so recommendation text is never authored or
rewritten by a model.

Result fields per match:

``number``
    Recommendation number (``int`` when plain digits, else the dotted/string
    label such as ``"2.1.2"``) or ``None`` when the statement is unnumbered.
``start`` / ``end``
    Character offsets into the searched text; ``text[start:end]`` is the
    statement including its grade marker.
``strength``
    Raw strength category of the grade system: IDSA letter (A-D), KDIGO
    ``1``/``2``, GRADE ``strong``/``weak``/``conditional``, ESC ``Class I``...
``evidenceQuality``
    Raw quality category: IDSA ``I``-``V``, KDIGO ``A``-``D``, GRADE
    ``high``/``moderate``/``low``/``very low``, ESC ``Level A``-``C``.
``grade``
    Display grade string (e.g. ``"A-II"``, ``"1C"``,
    ``"strong recommendation, moderate certainty evidence"``,
    ``"Class I, Level A"``).  Empty for ungraded/generic statements.
``gradeSystem``
    Adapter name: ``idsa``, ``kdigo``, ``ssc``, ``esc`` or ``generic``.

The document-level adapter is chosen by :func:`select_adapter`: the profile
LLM may suggest a grade system, but the suggestion is accepted only when that
adapter finds at least ``min_matches`` (3) statements in the document.
Otherwise the specific adapter with the most matches (>= 3) is used, and
``generic`` is the final fallback.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

MIN_MATCHES = 3

_ABBREVIATIONS = frozenset(
    {
        "e.g",
        "i.e",
        "vs",
        "fig",
        "figs",
        "no",
        "nos",
        "dr",
        "mr",
        "mrs",
        "ms",
        "prof",
        "approx",
        "ca",
        "cf",
        "al",
        "ref",
        "refs",
        "tab",
        "vol",
        "pp",
        "mg",
        "ml",
        "kg",
        "hr",
        "hrs",
        "min",
        "sec",
        "etc",
        "inc",
        "ltd",
        "st",
        "resp",
        "wk",
        "wks",
        "yr",
        "yrs",
        "ed",
        "eds",
        "am",
        "pm",
    }
)

_SENTENCE_END_RE = re.compile(r"[.!?][\"'\u201d\u2019)\]]*(?=\s|$)")
_TOKEN_BEFORE_RE = re.compile(r"([A-Za-z][A-Za-z.]*|\d+)$")
_LABEL_LINE_RE = re.compile(
    r"(?m)^[ \t]*(?=(?:Recommendation|Practice Point|Rec\.)\s+[\d.]+|\d{1,2}[.)]\s)"
)
_LABEL_PREFIX_RE = re.compile(
    r"(?:Recommendation|Practice Point|Rec\.?)\s+[\d.]+\.?\s*$"
)
_BARE_NUMBER_LINE_RE = re.compile(r"(?:^|\n)[ \t]*\d{1,2}[.)][ \t]*\n?[ \t]*\Z")
_LABEL_NUMBER_RE = re.compile(
    r"\b(?:Recommendation|Practice Point|Rec\.?)\s+(\d+(?:\.\d+){0,3})"
)
_LEADING_NUMBER_RE = re.compile(r"^\s*(\d{1,2})[.)]\s")
_PARAGRAPH_BREAK_RE = re.compile(r"\n[ \t]*\n\s*")
_GRADE_WINDOW_RE = re.compile(r"\s*([,;]|\s*[a-z])")
_MAX_STATEMENT_CHARS = 3000


@dataclass(frozen=True)
class RecommendationMatch:
    number: int | str | None
    start: int
    end: int
    strength: str = ""
    evidenceQuality: str = ""
    grade: str = ""
    gradeSystem: str = ""

    def text(self, source: str) -> str:
        return source[self.start : self.end]


def _token_before(text: str, position: int) -> str:
    start = max(0, position - 40)
    match = _TOKEN_BEFORE_RE.search(text[start:position])
    return match.group(1) if match else ""


def _is_abbreviation(token: str) -> bool:
    if not token:
        return False
    lowered = token.lower().rstrip(".")
    if lowered in _ABBREVIATIONS:
        return True
    # Single-letter initials ("J. Smith") and "e.g."/"i.e." tail letters.
    if len(lowered) == 1 and lowered.isalpha():
        return True
    return False


def _statement_start(text: str, position: int) -> int:
    """Nearest sentence/paragraph/label boundary before ``position``.

    Only the last ``_MAX_STATEMENT_CHARS`` characters are scanned so large
    documents stay linear.
    """
    window_start = max(0, position - _MAX_STATEMENT_CHARS)
    prefix = text[window_start:position]
    best = 0
    for match in _PARAGRAPH_BREAK_RE.finditer(prefix):
        best = max(best, match.end())
    for match in _SENTENCE_END_RE.finditer(prefix):
        if _is_abbreviation(_token_before(text, window_start + match.start())):
            continue
        best = max(best, match.end())
    for match in _LABEL_LINE_RE.finditer(prefix):
        best = max(best, match.end())
    head = prefix[:best]
    label = _LABEL_PREFIX_RE.search(head)
    if label:
        best = label.start()
    else:
        bare = _BARE_NUMBER_LINE_RE.search(head)
        if bare:
            best = bare.start() + (1 if head[bare.start()] == "\n" else 0)
    while best < len(prefix) and prefix[best].isspace():
        best += 1
    return window_start + best


def _sentence_end(text: str, position: int) -> int:
    """End of the sentence containing ``position`` (or end of window)."""
    window_end = min(len(text), position + _MAX_STATEMENT_CHARS)
    for match in _SENTENCE_END_RE.finditer(text, position, window_end):
        if _is_abbreviation(_token_before(text, match.start())):
            continue
        return match.end()
    return window_end


_SPACE_RE = re.compile(r"\s+")
_UPPER_START_RE = re.compile(r"[ \t]*[A-Z]")


def _statement_end(
    text: str,
    end: int,
    grade_pattern: re.Pattern[str],
) -> int:
    """Extend a grade span to the full statement it closes."""
    if end < len(text) and text[end] == ".":
        end += 1
    # A statement may carry several grade parentheticals in a row.
    while True:
        space = _SPACE_RE.match(text, end)
        nxt = space.end() if space else end
        if nxt < len(text) and text[nxt] == "(":
            grade = grade_pattern.match(text, nxt)
            if grade:
                end = grade.end()
                if end < len(text) and text[end] == ".":
                    end += 1
                continue
        break
    if (
        end < len(text)
        and _GRADE_WINDOW_RE.match(text, end)
        and not _UPPER_START_RE.match(text, end)
    ):
        end = _sentence_end(text, end)
    return end


def _extract_number(text: str, start: int, end: int) -> int | str | None:
    segment = text[start:end]
    label = _LABEL_NUMBER_RE.search(segment[:160])
    if label:
        raw = label.group(1)
        return int(raw) if raw.isdigit() else raw
    leading = _LEADING_NUMBER_RE.match(segment)
    if leading:
        return int(leading.group(1))
    return None


def _clean_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _valid_statement(text: str, start: int, end: int) -> bool:
    return 15 <= end - start <= _MAX_STATEMENT_CHARS


def _merge_overlaps(
    matches: list[RecommendationMatch],
) -> list[RecommendationMatch]:
    """Collapse overlapping spans; a graded match wins over an ungraded one."""
    ordered = sorted(matches, key=lambda match: (match.start, -match.end))
    merged: list[RecommendationMatch] = []
    for match in ordered:
        if not merged:
            merged.append(match)
            continue
        previous = merged[-1]
        if match.start >= previous.end:
            merged.append(match)
            continue
        end = max(previous.end, match.end)
        if not previous.grade and match.grade:
            merged[-1] = replace(
                previous,
                end=end,
                number=match.number if previous.number is None else previous.number,
                strength=match.strength,
                evidenceQuality=match.evidenceQuality,
                grade=match.grade,
                gradeSystem=match.gradeSystem,
            )
        else:
            merged[-1] = replace(previous, end=end)
    return merged


def sentence_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_END_RE.finditer(text):
        if _is_abbreviation(_token_before(text, match.start())):
            continue
        begin, end = _clean_span(text, start, match.end())
        if end > begin:
            spans.append((begin, end))
        start = match.end()
    begin, end = _clean_span(text, start, len(text))
    if end > begin:
        spans.append((begin, end))
    return spans


class RecommendationAdapter:
    """Base class: subclasses implement :meth:`find`."""

    name = "generic"

    def find(self, text: str) -> list[RecommendationMatch]:  # pragma: no cover
        raise NotImplementedError


_IDSA_GRADE_RE = re.compile(r"\(([A-D])-(I{1,3}|IV|V)\)")


class IdsaAdapter(RecommendationAdapter):
    """IDSA style: ``N. <text> (A-II)``."""

    name = "idsa"

    def find(self, text: str) -> list[RecommendationMatch]:
        matches: list[RecommendationMatch] = []
        for grade in _IDSA_GRADE_RE.finditer(text):
            start = _statement_start(text, grade.start())
            end = _statement_end(text, grade.end(), _IDSA_GRADE_RE)
            start, end = _clean_span(text, start, end)
            if not _valid_statement(text, start, end):
                continue
            letter, roman = grade.group(1), grade.group(2)
            matches.append(
                RecommendationMatch(
                    number=_extract_number(text, start, end),
                    start=start,
                    end=end,
                    strength=letter,
                    evidenceQuality=roman,
                    grade=f"{letter}-{roman}",
                    gradeSystem=self.name,
                )
            )
        return _merge_overlaps(matches)


_KDIGO_GRADE_RE = re.compile(r"\((1[ABCD]|2[ABCD]|Not Graded)\)")
_KDIGO_PRACTICE_RE = re.compile(
    r"(?m)^[ \t]*(Practice Point)\s+(\d+(?:\.\d+){1,2})\s*:"
)


class KdigoAdapter(RecommendationAdapter):
    """KDIGO style: ``Recommendation 1.2.3: ... (1A)`` and Practice Points."""

    name = "kdigo"

    def find(self, text: str) -> list[RecommendationMatch]:
        matches: list[RecommendationMatch] = []
        for grade in _KDIGO_GRADE_RE.finditer(text):
            start = _statement_start(text, grade.start())
            end = _statement_end(text, grade.end(), _KDIGO_GRADE_RE)
            start, end = _clean_span(text, start, end)
            if not _valid_statement(text, start, end):
                continue
            token = grade.group(1)
            strength = token[0] if token[:1] in {"1", "2"} else ""
            quality = token[1] if len(token) == 2 and token[1] in "ABCD" else ""
            matches.append(
                RecommendationMatch(
                    number=_extract_number(text, start, end),
                    start=start,
                    end=end,
                    strength=strength,
                    evidenceQuality=quality,
                    grade=token,
                    gradeSystem=self.name,
                )
            )
        # Practice Points are guidance statements without a grade; they are
        # returned with an empty grade so the builder can flag gradeMissing.
        for practice in _KDIGO_PRACTICE_RE.finditer(text):
            start = practice.start(1)
            end = _sentence_end(text, practice.end())
            start, end = _clean_span(text, start, end)
            if not _valid_statement(text, start, end):
                continue
            matches.append(
                RecommendationMatch(
                    number=practice.group(2),
                    start=start,
                    end=end,
                    grade="",
                    gradeSystem=self.name,
                )
            )
        return _merge_overlaps(matches)


_SS_GRADE_RE = re.compile(
    r"\((strong|weak|conditional)\s+recommendation,\s*"
    r"(high|moderate|low|very low)[\s\-\u2010\u2011]+(?:certainty|quality)"
    r"(?:[\s\-]+of)?[\s\-]+evidence(?:\s+for\s+[^)]{0,80})?\)",
    re.IGNORECASE,
)
_SS_FOR_CLAUSE_RE = re.compile(r"\s+for\s+[^,]+$", re.IGNORECASE)


class SscAdapter(RecommendationAdapter):
    """GRADE strength/quality style used by SSC and newer IDSA guidelines."""

    name = "ssc"

    def find(self, text: str) -> list[RecommendationMatch]:
        matches: list[RecommendationMatch] = []
        for grade in _SS_GRADE_RE.finditer(text):
            start = _statement_start(text, grade.start())
            end = _statement_end(text, grade.end(), _SS_GRADE_RE)
            start, end = _clean_span(text, start, end)
            if not _valid_statement(text, start, end):
                continue
            strength = grade.group(1).lower()
            quality = grade.group(2).lower()
            inner = " ".join(grade.group(0)[1:-1].split())
            inner = _SS_FOR_CLAUSE_RE.sub("", inner)
            matches.append(
                RecommendationMatch(
                    number=_extract_number(text, start, end),
                    start=start,
                    end=end,
                    strength=strength,
                    evidenceQuality=quality,
                    grade=inner,
                    gradeSystem=self.name,
                )
            )
        return _merge_overlaps(matches)


_ESC_CLASS_RE = re.compile(r"\bClass\s+(I|IIa|IIb|III)\b")
_ESC_LEVEL_RE = re.compile(r"\bLevel\s+([ABC])\b")


class EscAdapter(RecommendationAdapter):
    """ESC style: ``Class I, Level A`` (class and level in one statement)."""

    name = "esc"

    def find(self, text: str) -> list[RecommendationMatch]:
        matches: list[RecommendationMatch] = []
        for cls in _ESC_CLASS_RE.finditer(text):
            start = _statement_start(text, cls.start())
            end = _sentence_end(text, cls.end())
            start, end = _clean_span(text, start, end)
            if not _valid_statement(text, start, end):
                continue
            level = _ESC_LEVEL_RE.search(text, start, end)
            if level is None:
                continue
            strength = f"Class {cls.group(1)}"
            quality = f"Level {level.group(1)}"
            matches.append(
                RecommendationMatch(
                    number=_extract_number(text, start, end),
                    start=start,
                    end=end,
                    strength=strength,
                    evidenceQuality=quality,
                    grade=f"{strength}, {quality}",
                    gradeSystem=self.name,
                )
            )
        return _merge_overlaps(matches)


_GENERIC_TRIGGER_RE = re.compile(
    r"\b(?:we\s+recommend|we\s+suggest|is\s+recommended|are\s+recommended|"
    r"is\s+not\s+recommended|are\s+not\s+recommended|should\s+not|should)\b",
    re.IGNORECASE,
)


class GenericAdapter(RecommendationAdapter):
    """Sentence-level fallback for ungraded recommendation wording."""

    name = "generic"

    def find(self, text: str) -> list[RecommendationMatch]:
        matches: list[RecommendationMatch] = []
        for start, end in sentence_spans(text):
            sentence = text[start:end]
            if len(sentence) > _MAX_STATEMENT_CHARS:
                continue
            if not _GENERIC_TRIGGER_RE.search(sentence):
                continue
            matches.append(
                RecommendationMatch(
                    number=_extract_number(text, start, end),
                    start=start,
                    end=end,
                    grade="",
                    gradeSystem=self.name,
                )
            )
        return matches


ADAPTERS: dict[str, RecommendationAdapter] = {
    "idsa": IdsaAdapter(),
    "kdigo": KdigoAdapter(),
    "ssc": SscAdapter(),
    "esc": EscAdapter(),
    "generic": GenericAdapter(),
}
GRADE_SYSTEMS: tuple[str, ...] = ("idsa", "kdigo", "ssc", "esc", "generic")
_SPECIFIC_ORDER: tuple[str, ...] = ("idsa", "kdigo", "ssc", "esc")
_ALIASES = {
    "idsa": "idsa",
    "idsa_style": "idsa",
    "idsa-style": "idsa",
    "kdigo": "kdigo",
    "kdigo_style": "kdigo",
    "kdigo-style": "kdigo",
    "ssc": "ssc",
    "ssc_style": "ssc",
    "ssc-style": "ssc",
    "grade": "ssc",
    "grade_style": "ssc",
    "esc": "esc",
    "esc_style": "esc",
    "esc-style": "esc",
    "generic": "generic",
    "generic_style": "generic",
}


def normalize_adapter_name(value: object) -> str | None:
    if value is None:
        return None
    key = str(value).strip().lower()
    return _ALIASES.get(key)


@dataclass(frozen=True)
class AdapterSelection:
    adapter: RecommendationAdapter
    name: str
    matches: int
    suggested: str | None
    accepted_suggestion: bool
    reason: str


def select_adapter(
    document_text: str,
    suggested: str | None = None,
    *,
    min_matches: int = MIN_MATCHES,
) -> AdapterSelection:
    """Pick one adapter for a document.

    A suggested grade system is accepted only when its adapter finds at least
    ``min_matches`` statements in the document.  Otherwise the specific
    adapter with the most matches (>= ``min_matches``) is used; when none
    qualifies, the generic sentence adapter is the fallback.
    """
    suggested_name = normalize_adapter_name(suggested)
    counts: dict[str, int] = {}

    def count(name: str) -> int:
        if name not in counts:
            counts[name] = len(ADAPTERS[name].find(document_text))
        return counts[name]

    if suggested_name == "generic":
        return AdapterSelection(
            adapter=ADAPTERS["generic"],
            name="generic",
            matches=count("generic"),
            suggested="generic",
            accepted_suggestion=False,
            reason="suggested_generic",
        )
    if suggested_name is not None:
        matched = count(suggested_name)
        if matched >= min_matches:
            return AdapterSelection(
                adapter=ADAPTERS[suggested_name],
                name=suggested_name,
                matches=matched,
                suggested=suggested_name,
                accepted_suggestion=True,
                reason="suggested_adapter_accepted",
            )

    best_name: str | None = None
    best_count = 0
    for name in _SPECIFIC_ORDER:
        matched = count(name)
        if matched > best_count:
            best_name, best_count = name, matched
    if best_name is not None and best_count >= min_matches:
        return AdapterSelection(
            adapter=ADAPTERS[best_name],
            name=best_name,
            matches=best_count,
            suggested=suggested_name,
            accepted_suggestion=False,
            reason=(
                "suggestion_below_min_matches"
                if suggested_name is not None
                else "auto_detected"
            ),
        )
    return AdapterSelection(
        adapter=ADAPTERS["generic"],
        name="generic",
        matches=count("generic"),
        suggested=suggested_name,
        accepted_suggestion=False,
        reason=(
            "suggestion_below_min_matches"
            if suggested_name is not None
            else "generic_fallback"
        ),
    )
