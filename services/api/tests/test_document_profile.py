import pytest

pytest.importorskip("structlog")
pytest.importorskip("pydantic_settings")

from app.services.document_profile import (  # noqa: E402
    _coerce_plan,
    _parse_profile,
    _ProfileParseError,
)


def test_fenced_plan_with_aliases_is_coerced():
    raw = """```json
    {
      "suggestedMetadata": {"society": "SCCM", "year": "2025"},
      "chunkingPlan": {
        "strategy": "section-aware",
        "maxTokens": 900,
        "minTokens": 10,
        "overlapTokens": "25",
        "preserveTables": "false",
        "excludePages": ["x", 2, 99],
        "notes": "keep recommendation boxes"
      },
      "risks": ["two-column layout"],
      "confidence": 1.4
    }
    ```"""
    plan, suggested, risks, confidence = _parse_profile(raw, 20)
    assert plan.strategy == "section_aware"
    assert plan.maxTokens == 500
    assert plan.minTokens == 10
    assert plan.overlapTokens == 25
    assert plan.preserveTables is False
    assert plan.excludePages == [2]
    assert suggested == {"society": "SCCM", "year": 2025}
    assert risks == ["two-column layout"]
    assert confidence == 1.0


def test_plan_without_nested_object_falls_back_to_top_level_keys():
    plan = _coerce_plan({"strategy": "semantic", "maxTokens": 380}, 5)
    assert plan is not None
    assert plan.strategy == "section_aware"
    assert plan.maxTokens == 380


def test_unknown_strategy_uses_the_default_boundary():
    plan = _coerce_plan({"strategy": "magic"}, 5)
    assert plan is not None
    assert plan.strategy == "page_bounded"


def test_prose_reply_is_rejected():
    with pytest.raises(_ProfileParseError):
        _parse_profile("Here is the plan you asked for.", 10)
