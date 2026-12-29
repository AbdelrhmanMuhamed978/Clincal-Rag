from app.rag import pipeline


def source(text: str, strength: str = "strong") -> dict:
    return {"id": "S1", "text": text, "strength": strength}


def test_valid_item_passes():
    src = {
        "S1": source(
            "In adults with septic shock, we recommend using norepinephrine as the first-line agent."
        )
    }
    item = {
        "tag": "S1",
        "rec": "Norepinephrine is recommended as the first-line agent in adults with septic shock.",
        "quote": "we recommend using norepinephrine as the first-line agent",
    }
    assert pipeline.verify_item(item, src) == []


def test_fabricated_quote_is_rejected():
    src = {"S1": source("In adults with septic shock, we recommend norepinephrine.")}
    item = {
        "tag": "S1",
        "rec": "Norepinephrine is recommended in septic shock.",
        "quote": "we strongly recommend epinephrine",
    }
    issues = pipeline.verify_item(item, src)
    assert "quote not found in the cited source" in issues


def test_altered_number_is_rejected():
    src = {"S1": source("Give 30 mL/kg of crystalloid within the first 3 hours.")}
    item = {
        "tag": "S1",
        "rec": "Give 20 mL/kg of crystalloid within the first 3 hours.",
        "quote": "Give 30 mL/kg of crystalloid",
    }
    issues = pipeline.verify_item(item, src)
    assert any(issue.startswith("number(s) not in source") for issue in issues)


def test_negation_flip_is_rejected():
    item = {
        "tag": "S1",
        "rec": "Aspirin should be continued.",
        "quote": "we suggest against aspirin",
    }
    issues = pipeline.scope_issues(item["rec"], item["quote"])
    assert any("negation" in issue for issue in issues)


def test_dropped_population_is_rejected():
    item = {
        "tag": "S1",
        "rec": "Use drug X in children with shock.",
        "quote": "we suggest drug X in adults with shock",
    }
    issues = pipeline.scope_issues(item["rec"], item["quote"])
    assert any("children" in issue for issue in issues)


def test_strength_escalation_is_rejected():
    src = {
        "S1": source(
            "We suggest norepinephrine as the first-line agent in septic shock.",
            strength="weak",
        )
    }
    item = {
        "tag": "S1",
        "rec": "Norepinephrine must be used as the first-line agent in septic shock.",
        "quote": "We suggest norepinephrine as the first-line agent",
    }
    issues = pipeline.verify_item(item, src)
    assert "wording is stronger than the source" in issues


def test_unknown_citation_is_rejected():
    item = {"tag": "S9", "rec": "Anything.", "quote": "anything"}
    issues = pipeline.verify_item(item, {"S1": source("something")})
    assert issues == ["cited source is not among the retrieved sources"]


def test_parse_items_handles_format():
    text = (
        "SOURCE: S1\nRECOMMENDATION: Use norepinephrine.\nQUOTE: we recommend norepinephrine\n\n"
        "SOURCE: S2\nRECOMMENDATION: Give fluids.\nQUOTE: give crystalloid"
    )
    items = pipeline.parse_items(text)
    assert len(items) == 2
    assert items[0]["tag"] == "S1"
    assert items[1]["quote"] == "give crystalloid"


def test_grade_certainty_metadata_is_not_strength_or_severity_escalation():
    src = {
        "S1": source(
            "For adults with septic shock, we suggest 30 mL/kg IV crystalloid in the first 3 h "
            "(conditional recommendation, low certainty evidence).",
            strength="conditional recommendation, low certainty evidence",
        )
    }
    item = {
        "tag": "S1",
        "rec": (
            "For adults with septic shock, we “suggest” 30 mL/kg IV crystalloid in the "
            "first 3 h (conditional recommendation, low certainty evidence)."
        ),
        "quote": "we suggest 30 mL/kg IV crystalloid in the first 3 h",
    }
    checks = pipeline.verify_item_checks(item, src)
    assert checks["strength"] == [] and checks["scope"] == [] and checks["atoms"] == [], checks
    assert pipeline.verify_item(item, src) == []

    # A strong recommendation with moderate certainty is not "weak" either.
    assert pipeline._strength_issues(
        "We recommend antibiotics (strong recommendation, moderate certainty evidence).",
        "we recommend antibiotics",
        "strong recommendation, moderate certainty evidence",
    ) == []
    assert pipeline.scope_issues(
        "We recommend antibiotics (strong recommendation, moderate certainty evidence).",
        "we recommend antibiotics",
    ) == []


def test_grade_certainty_does_not_hide_real_escalation():
    # "suggest" -> "recommended" with weak/conditional metadata is still rejected.
    issues = pipeline._strength_issues(
        "Aspirin is recommended in these patients.",
        "We suggest using aspirin in these patients.",
        "conditional recommendation, low certainty evidence",
    )
    assert issues == ["wording is stronger than the source"]


def test_line_break_hyphenation_is_tolerated_in_quotes():
    src = {
        "S1": source(
            "we suggest starting vaso-\npressors peripherally in adults with septic shock"
        )
    }
    item = {
        "tag": "S1",
        "rec": "We suggest starting vasopressors peripherally in adults with septic shock.",
        "quote": "we suggest starting vasopressors peripherally in adults with septic shock",
    }
    issues = pipeline.verify_item(item, src)
    assert "quote not found in the cited source" not in issues, issues
