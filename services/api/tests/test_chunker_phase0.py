"""Phase 0 chunker characterisation: heading fix before/after.

The Phase 0 working tree already contained an uncommitted chunking rewrite, so
``git show HEAD`` is not a valid "before" baseline for this fix. The pre-change
``is_heading`` below is the exact function from before the Phase 0 edit: it
rejected every short line (<= 3 words) that did not start with a number/table
label. The golden chunk text and hashes were captured by running the current
chunker with that pre-change function restored.

Result: for the samples below the chunk text and ``contentHash`` are unchanged;
only the ``section`` label differs. Section is part of the embedded context
header, so re-indexing those chunks would still change their vectors.
"""
from __future__ import annotations

import re

from app.rag import chunker

HEADER_FREE_TEXT = (
    "# Hemodynamics\n"
    "In adults with septic shock, we recommend norepinephrine as the first-line "
    "vasopressor. We suggest a MAP target of 65 mmHg.\n\n"
    "# Antimicrobials\n"
    "We recommend empirical antibiotics within one hour of recognition. "
    "Obtain cultures before administration when this does not delay therapy."
)
HEADER_FREE_CHUNK = (
    "# Hemodynamics\n"
    "In adults with septic shock, we recommend norepinephrine as the first-line "
    "vasopressor. We suggest a MAP target of 65 mmHg.\n"
    "# Antimicrobials\n"
    "We recommend empirical antibiotics within one hour of recognition. "
    "Obtain cultures before administration when this does not delay therapy."
)
HEADER_FREE_HASH = (
    "c6f3c3f2cec5e9368bff49603d9bd1e1552d02a05b32413033861ee39735ee6d"
)

SHORT_HEADING_TEXT = (
    "Hemodynamics\n"
    "In adults with septic shock, we recommend norepinephrine as the first-line "
    "vasopressor. We suggest a MAP target of 65 mmHg."
)
SHORT_HEADING_HASH = (
    "03bb7d7e78045a6967bd856948db8b8c1b1c33517297d94e39e554ccf1e5a92a"
)

RUNNING_HEADER_TEXT = (
    "European Heart Journal\n"
    "In adults with septic shock, we recommend norepinephrine as the first-line "
    "vasopressor. We suggest a MAP target of 65 mmHg."
)
RUNNING_HEADER_HASH = (
    "038da8d32ecf436220eaf303a4a05b77e0b11ffe198c13c408a6758cb23c9334"
)


def _pre_phase0_is_heading(line: str) -> bool:
    """The heading detector from before the Phase 0 fix (verbatim)."""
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
    if re.match(r"^\d{1,4}$", stripped):  # lone page number
        return False
    # The Phase 0 regression: every short unnumbered line was treated as a
    # running header, including legitimate section labels.
    if len(words) <= 3 and not re.match(
        r"^(\d+\.|Table\s+\d+|Figure\s+\d+|Appendix)", stripped, re.IGNORECASE
    ):
        if not (stripped.isupper() and len(words) >= 3):
            return False
    if stripped.endswith(":"):
        return True
    if stripped.isupper():
        return True
    if len(words) == 1:
        return stripped[0].isupper()
    capitals = sum(1 for word in words if word[:1].isupper())
    return capitals >= max(2, len(words) - 1)


def _chunks(text: str) -> list[dict]:
    return chunker.chunk_pages(
        [{"page": 1, "text": text}],
        max_tokens=120,
        plan={"preserveTables": True, "maxTokens": 120},
    )


def test_header_free_page_has_identical_text_and_hash() -> None:
    chunks = _chunks(HEADER_FREE_TEXT)
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk["text"] == HEADER_FREE_CHUNK
    assert chunk["contentHash"] == HEADER_FREE_HASH
    assert chunk["section"] == "Hemodynamics"
    assert chunk["verbatim"] is True
    # Every line was classified identically before and after the fix, so the
    # boundary choices cannot have changed for this page.
    for line in HEADER_FREE_TEXT.splitlines():
        if line.strip():
            assert chunker.is_heading(line) is _pre_phase0_is_heading(line)


def test_short_section_heading_changes_only_section() -> None:
    assert _pre_phase0_is_heading("Hemodynamics") is False
    assert chunker.is_heading("Hemodynamics") is True

    chunks = _chunks(SHORT_HEADING_TEXT)
    assert len(chunks) == 1
    assert chunks[0]["text"] == SHORT_HEADING_TEXT
    assert chunks[0]["contentHash"] == SHORT_HEADING_HASH
    assert chunks[0]["section"] == "Hemodynamics"


def test_running_header_changes_only_section() -> None:
    assert _pre_phase0_is_heading("European Heart Journal") is False
    assert chunker.is_heading("European Heart Journal") is True

    chunks = _chunks(RUNNING_HEADER_TEXT)
    assert len(chunks) == 1
    before = {
        "text": RUNNING_HEADER_TEXT,
        "section": None,
        "contentHash": RUNNING_HEADER_HASH,
    }
    after = {
        "text": chunks[0]["text"],
        "section": chunks[0]["section"],
        "contentHash": chunks[0]["contentHash"],
    }
    assert after == {**before, "section": "European Heart Journal"}


def test_title_and_toc_are_not_headings() -> None:
    # The old broad short-line rule already rejected these; the explicit check
    # preserves that behaviour after the rule was narrowed.
    assert _pre_phase0_is_heading("Title") is False
    assert chunker.is_heading("Title") is False
    assert chunker.is_heading("Contents") is False
    assert chunker.is_heading("Table of Contents") is False


def test_footer_metadata_and_page_numbers_are_still_rejected() -> None:
    assert chunker.is_heading("Downloaded from https://example.org") is False
    assert chunker.is_heading("© 2026 Example Society") is False
    assert chunker.is_heading("123") is False
