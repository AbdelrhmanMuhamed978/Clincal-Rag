"""Redaction of direct patient identifiers before inference or logging.

Structured identifiers are removed deterministically. Optional Presidio
PERSON detection is enabled with PHI_NER_ENABLED=true plus the "phi" extra;
when the model is not installed redaction falls back to the deterministic
patterns instead of failing a clinical request.
"""
from __future__ import annotations

import re
from typing import Any

from app.core.config import get_settings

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

_analyzer: Any = None
_analyzer_checked = False


def _ner_analyzer() -> Any:
    global _analyzer, _analyzer_checked
    if _analyzer_checked:
        return _analyzer
    _analyzer_checked = True
    try:
        from presidio_analyzer import AnalyzerEngine

        _analyzer = AnalyzerEngine()
    except Exception:
        _analyzer = None
    return _analyzer


def redact_identifiers(text: str) -> tuple[str, dict[str, int]]:
    """Deterministic, cheap redaction used on every log line."""
    counts: dict[str, int] = {}
    redacted = text
    for label, pattern in PATTERNS:
        redacted, count = pattern.subn(f"[{label}]", redacted)
        if count:
            counts[label] = count
    return redacted, counts


def redact(text: str) -> tuple[str, dict[str, int]]:
    """Return text with direct identifiers replaced and a count per pattern."""
    settings = get_settings()
    redacted = text
    counts: dict[str, int] = {}
    if settings.phi_ner_enabled:
        analyzer = _ner_analyzer()
        if analyzer is not None:
            try:
                findings = analyzer.analyze(
                    text=text, language="en", entities=["PERSON"]
                )
                for finding in sorted(
                    findings, key=lambda value: value.start, reverse=True
                ):
                    redacted = (
                        redacted[: finding.start] + "[NAME]" + redacted[finding.end :]
                    )
                if findings:
                    counts["NER_PERSON"] = len(findings)
            except Exception:
                pass
    redacted, pattern_counts = redact_identifiers(redacted)
    for label, count in pattern_counts.items():
        counts[label] = counts.get(label, 0) + count
    return redacted, counts
