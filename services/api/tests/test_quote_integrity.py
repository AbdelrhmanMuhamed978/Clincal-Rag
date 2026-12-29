"""Ellipsis quotes must not stitch separate statements into a new recommendation."""
from __future__ import annotations

from app.core.config import Settings
from app.rag import pipeline

SOURCE = (
    "Ceftriaxone 2 g IV is recommended. "
    "Azithromycin 500 mg is recommended."
)
SOURCES = {"S1": {"id": "S1", "text": SOURCE, "strength": "strong"}}
COMPOSITE = {
    "tag": "S1",
    "rec": "Ceftriaxone 2 g IV plus azithromycin 500 mg is recommended for 7 days.",
    "quote": (
        "Ceftriaxone 2 g IV is recommended ... "
        "Azithromycin 500 mg is recommended"
    ),
}


def test_ellipsis_allowance_defaults_off():
    assert Settings(_env_file=None).allow_ellipsis_quotes is False


def test_ellipsis_composite_quote_is_rejected_by_default():
    issues = pipeline.verify_item(COMPOSITE, SOURCES)
    assert any("ellipsis" in issue for issue in issues), issues
    checks = pipeline.verify_item_checks(COMPOSITE, SOURCES)
    assert any("ellipsis" in issue for issue in checks["quote"]), checks


def test_ellipsis_composite_quote_is_never_repaired_into_silence():
    repaired = pipeline.repair_item(COMPOSITE, SOURCES)
    assert repaired["quote"] == COMPOSITE["quote"]
    assert pipeline.verify_item(repaired, SOURCES)


def test_limited_allowance_still_rejects_the_composite_repro():
    issues = pipeline.verify_item(COMPOSITE, SOURCES, allow_ellipsis=True)
    assert any("ellipsis" in issue for issue in issues), issues


def test_limited_allowance_accepts_a_contiguous_recommendation():
    source = "Ceftriaxone 2 g IV is recommended for 7 days in adults."
    item = {
        "tag": "S1",
        "rec": source,
        "quote": "Ceftriaxone 2 g IV ... for 7 days in adults",
    }
    assert (
        pipeline.verify_item(item, {"S1": {"id": "S1", "text": source}}, allow_ellipsis=True)
        == []
    )
