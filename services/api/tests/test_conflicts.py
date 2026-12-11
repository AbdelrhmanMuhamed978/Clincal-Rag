from app.rag import pipeline


def _problem(*items):
    return {"title": "Septic shock", "items": list(items)}


def _item(text, citation_id):
    return {
        "recommendation": text,
        "quote": "quoted passage",
        "citation": {"id": citation_id, "label": citation_id},
    }


def test_detects_opposite_polarity_about_same_drug():
    problems = [
        _problem(
            _item("Dopamine is recommended as first-line therapy.", "C1"),
            _item("Dopamine is not recommended for this indication.", "C2"),
        )
    ]
    conflicts = pipeline.detect_conflicts(problems)
    assert len(conflicts) == 1
    assert conflicts[0]["topic"] == "dopamine"
    assert conflicts[0]["supports"]["citation"] == "C1"
    assert conflicts[0]["opposes"]["citation"] == "C2"


def test_ignores_same_citation_and_same_polarity():
    problems = [
        _problem(
            _item("Dopamine is recommended first.", "C1"),
            _item("Dopamine is not recommended second.", "C1"),
            _item("Norepinephrine is preferred.", "C2"),
        )
    ]
    assert pipeline.detect_conflicts(problems) == []


def test_do_not_delay_is_not_treated_as_opposition():
    problems = [
        _problem(
            _item("Start antibiotics within one hour.", "C1"),
            _item("Do not delay antibiotics for cultures.", "C2"),
        )
    ]
    assert pipeline.detect_conflicts(problems) == []


def test_conflict_between_guideline_and_local_policy_is_flagged():
    problems = [
        _problem(
            _item("Vancomycin is recommended for MRSA.", "C1"),
            {
                **_item("Vancomycin is not recommended empirically here.", "C2"),
                "citation": {"id": "C2", "label": "Local", "documentType": "local_policy"},
            },
        )
    ]
    conflicts = pipeline.detect_conflicts(problems)
    assert conflicts[0]["opposes"]["documentType"] == "local_policy"
