"""Deterministic redaction of direct patient identifiers before inference.

Names and free-text identifiers cannot be detected reliably. The patterns here
cover structured identifiers that should never be sent to a model provider:
email addresses, phone numbers, SSNs, medical record numbers and URLs.
"""
from __future__ import annotations

import re

PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("EMAIL", re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)),
    ("URL", re.compile(r"\bhttps?://\S+\b", re.I)),
    (
        "SSN",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    ),
    (
        "MRN",
        re.compile(
            r"\b(?:MRN|MR#|Medical Record(?: Number)?|Patient ID|Hospital ID)"
            r"\s*[:#-]?\s*[A-Z0-9][A-Z0-9-]{3,}\b",
            re.I,
        ),
    ),
    (
        "PHONE",
        re.compile(
            r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?)?"
            r"\d{3,4}[\s.-]\d{3,4}(?!\d)"
        ),
    ),
)


def redact(text: str) -> tuple[str, dict[str, int]]:
    """Return text with direct identifiers replaced and a count per pattern."""
    counts: dict[str, int] = {}
    redacted = text
    for label, pattern in PATTERNS:
        redacted, count = pattern.subn(f"[{label}]", redacted)
        if count:
            counts[label] = count
    return redacted, counts
