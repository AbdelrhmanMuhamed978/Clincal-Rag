"""Phase 2 ratchet for the verifier misses documented in the safety audit.

Every test here asserts the *safe* behaviour and is marked ``xfail(strict=True)``:
the verifier currently admits the audit's synthetic miss, so the test fails and
is reported as xfail. When Phase 2 fixes the check, the test starts passing,
strict xfail turns that into a suite failure, and the marker must be removed.

Findings:
- P0-2: 50% support and missing drug/route/frequency/duration/population atoms.
- P0-3: scope/negation/condition lexicon misses.
- P0-6: strength escalation vocabulary.

Source: docs/safety-audit.md, P0-2 / P0-3 / P0-6 synthetic repros.
"""
from __future__ import annotations

import pytest

from app.rag import pipeline

P02 = "P0-2 (docs/safety-audit.md): drug/route/frequency/duration atoms are not verified"
P03 = "P0-3 (docs/safety-audit.md): scope/negation/condition lexicon misses"
P06 = "P0-6 (docs/safety-audit.md): strength escalation is not detected"


def _sources(text: str, strength: str = "") -> dict[str, dict]:
    return {
        "S1": {
            "id": "S1",
            "label": "Synthetic 2026",
            "section": "Synthetic",
            "page": "1",
            "strength": strength,
            "text": text,
        }
    }


def _verify(rec: str, quote: str, *, strength: str = "") -> list[str]:
    item = {"tag": "S1", "rec": rec, "quote": quote}
    return pipeline.verify_item(item, _sources(quote, strength))


@pytest.mark.xfail(strict=True, reason=P02)
def test_route_flip_is_rejected():
    # Audit repro: intravenously -> orally passes with support 0.8.
    assert _verify(
        "Give ceftriaxone 2 g orally once daily.",
        "Give ceftriaxone 2 g intravenously once daily.",
    )


@pytest.mark.xfail(strict=True, reason=P02)
def test_drug_swap_is_rejected():
    # Audit repro: vancomycin -> linezolid passes with support 0.8.
    assert _verify(
        "Give linezolid 1 g intravenously once daily.",
        "Give vancomycin 1 g intravenously once daily.",
    )


@pytest.mark.xfail(strict=True, reason=P02)
def test_vasopressor_swap_is_rejected():
    # Audit repro: norepinephrine -> epinephrine passes with support 0.667.
    assert _verify(
        "Start epinephrine at 0.1 mcg/kg/min for shock.",
        "Start norepinephrine at 0.1 mcg/kg/min for shock.",
    )


@pytest.mark.xfail(strict=True, reason=P02)
def test_frequency_change_is_rejected():
    # Audit P0-2 table: frequency is passed through unchecked.
    assert _verify(
        "Give ceftriaxone 2 g intravenously twice daily.",
        "Give ceftriaxone 2 g intravenously once daily.",
    )


@pytest.mark.xfail(strict=True, reason=P02)
def test_dropped_duration_is_rejected():
    # Audit P0-3 row "Continue aspirin for at least 6 weeks"; duration dropped.
    assert _verify(
        "Continue aspirin after stent placement.",
        "Continue aspirin for at least 6 weeks after stent placement.",
    )


@pytest.mark.xfail(strict=True, reason=P03)
@pytest.mark.parametrize(
    ("rec", "quote"),
    [
        # adults -> all patients
        (
            "Give aspirin to all patients with suspected MI.",
            "Give aspirin to adults with suspected MI.",
        ),
        # ICU setting -> all hospitalized patients
        (
            "Start norepinephrine in all hospitalized patients.",
            "Start norepinephrine in patients in the ICU.",
        ),
        # used -> contraindicated
        (
            "Aspirin is contraindicated in pregnancy.",
            "Aspirin can be used in pregnancy.",
        ),
        # only when -> when
        (
            "Use vancomycin when infection is suspected.",
            "Use vancomycin only when MRSA is suspected.",
        ),
    ],
)
def test_scope_negation_and_condition_changes_are_rejected(rec: str, quote: str):
    assert _verify(rec, quote)


@pytest.mark.xfail(strict=True, reason=P06)
@pytest.mark.parametrize(
    ("rec", "quote", "strength"),
    [
        # Audit repro 1: suggest -> recommended, empty strength metadata.
        ("Aspirin is recommended in these patients.", "We suggest using aspirin in these patients.", ""),
        # Audit repro 2: suggest -> recommended with explicit weak strength.
        ("Aspirin is recommended in these patients.", "We suggest using aspirin in these patients.", "weak"),
        # Audit repro 3: should -> must with explicit strong strength.
        ("Aspirin must be used in these patients.", "We should use aspirin in these patients.", "strong"),
    ],
)
def test_strength_escalation_is_rejected(rec: str, quote: str, strength: str):
    assert _verify(rec, quote, strength=strength)
