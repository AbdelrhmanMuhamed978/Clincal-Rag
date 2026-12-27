import pytest

pytest.importorskip("structlog")
pytest.importorskip("pydantic_settings")

from app.services.document_profile import (  # noqa: E402
    PROFILE_PROMPT,
    _coerce_plan,
    _parse_profile,
    _ProfileParseError,
)


def test_fenced_profile_is_coerced_and_ignores_chunk_splitting_fields():
    raw = """```json
    {
      "suggestedMetadata": {"society": "SCCM", "year": "2025"},
      "documentScope": "Adults with sepsis and septic shock; not intended for pediatric patients",
      "layout": "two-column",
      "hasTables": true,
      "chunkingPlan": {
        "strategy": "section_aware",
        "maxTokens": 900,
        "minTokens": 10,
        "overlapTokens": 25,
        "preserveTables": "false",
        "detectHeadings": false,
        "excludePages": ["x", 2, 99],
        "gradeSystem": "KDIGO",
        "notes": "keep recommendation boxes"
      },
      "risks": ["two-column layout"],
      "confidence": 1.4
    }
    ```"""
    parsed = _parse_profile(raw, 20)
    plan = parsed.plan
    # Deterministic C4 defaults; LLM chunk-splitting fields are ignored.
    assert plan.chunkerStrategy == "structure_v3"
    assert plan.targetTokens == 220
    assert plan.maxTokens == 500
    assert plan.minTokens == 80
    assert plan.overlapTokens == 0
    assert plan.embeddingHeaderContent == "basic"
    assert plan.parentExpansion is False
    assert plan.strategy == "page_bounded"
    assert plan.preserveTables is True
    assert plan.detectHeadings is True
    assert plan.excludePages == [2]
    assert plan.gradeSystem == "kdigo"
    assert plan.notes == "keep recommendation boxes"
    assert parsed.suggested == {"society": "SCCM", "year": 2025}
    assert parsed.scope.startswith("Adults with sepsis")
    assert parsed.layout == "two-column"
    assert parsed.has_tables is True
    assert parsed.risks == ["two-column layout"]
    assert parsed.confidence == 1.0


def test_coerce_plan_ignores_legacy_strategy_and_sizes():
    plan = _coerce_plan(
        {
            "strategy": "semantic",
            "maxTokens": 380,
            "minTokens": 5,
            "overlapTokens": 90,
            "preserveTables": False,
            "detectHeadings": False,
            "excludePages": [3],
            "gradeSystem": "made-up",
        },
        5,
    )
    assert plan.chunkerStrategy == "structure_v3"
    assert plan.targetTokens == 220
    assert plan.maxTokens == 500
    assert plan.overlapTokens == 0
    assert plan.preserveTables is True
    assert plan.detectHeadings is True
    assert plan.excludePages == [3]
    assert plan.gradeSystem == "made-up"


def test_missing_chunking_plan_uses_deterministic_defaults():
    parsed = _parse_profile(
        '{"suggestedMetadata": {"title": "X"}, "documentScope": "Adults only"}', 10
    )
    assert parsed.plan.chunkerStrategy == "structure_v3"
    assert parsed.plan.excludePages == []
    assert parsed.scope == "Adults only"


def test_profile_prompt_never_offers_chunk_splitting_parameters():
    for forbidden in (
        "strategy",
        "maxTokens",
        "minTokens",
        "overlapTokens",
        "preserveTables",
        "detectHeadings",
    ):
        assert forbidden not in PROFILE_PROMPT
    for required in (
        "suggestedMetadata",
        "documentScope",
        "hasTables",
        "risks",
        "excludePages",
        "gradeSystem",
    ):
        assert required in PROFILE_PROMPT


def test_prose_reply_is_rejected():
    with pytest.raises(_ProfileParseError):
        _parse_profile("Here is the plan you asked for.", 10)


def test_flat_profile_shape_extracts_metadata_scope_and_exclusions():
    raw = """{
      "suggestedMetadata": {
        "title": "Practice Guidelines for the Management of Bacterial Meningitis",
        "society": "Infectious Diseases Society of America (IDSA)",
        "year": 2004,
        "gradeSystem": "IDSA"
      },
      "documentScope": "Adults with community-acquired bacterial meningitis; not intended for neonatal or nosocomial meningitis",
      "excludePages": [1, 2, 18],
      "hasTables": true,
      "risks": ["2004 guideline"],
      "confidence": 0.9
    }"""
    parsed = _parse_profile(raw, 18)
    assert parsed.plan.chunkerStrategy == "structure_v3"
    assert parsed.plan.excludePages == [1, 2, 18]
    assert parsed.plan.gradeSystem == "idsa"
    assert parsed.suggested["title"].startswith("Practice Guidelines")
    assert parsed.suggested["year"] == 2004
    assert parsed.scope.startswith("Adults with community-acquired")
    assert parsed.has_tables is True
    assert parsed.risks == ["2004 guideline"]


def test_placeholder_and_filename_titles_are_rejected():
    parsed = _parse_profile(
        '{"suggestedMetadata": {"title": "Topic"}, "excludePages": []}', 5
    )
    assert "title" not in parsed.suggested
    parsed = _parse_profile(
        '{"suggestedMetadata": {"title": "meningitis IDSA.pdf"}}', 5
    )
    assert "title" not in parsed.suggested


def test_strict_json_rejects_trailing_prose_and_bad_types():
    with pytest.raises(_ProfileParseError):
        _parse_profile(
            '{"suggestedMetadata": {"title": "X"}} Here is the plan.', 5
        )
    with pytest.raises(_ProfileParseError):
        _parse_profile('{"suggestedMetadata": "not-an-object"}', 5)
    with pytest.raises(_ProfileParseError):
        _parse_profile('{"excludePages": "1,2"}', 5)


def test_custom_grade_system_labels_are_preserved():
    parsed = _parse_profile(
        '{"suggestedMetadata": {"gradeSystem": "NICE"}, "gradeSystem": "NICE"}', 5
    )
    assert parsed.plan.gradeSystem == "NICE"
    for blank in ("unknown", "none", "ungraded"):
        assert _coerce_plan({"gradeSystem": blank}, 5).gradeSystem == ""
