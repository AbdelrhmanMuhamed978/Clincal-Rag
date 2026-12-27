from app.rag.case_snapshot import AgeInfo, CaseSnapshot, PatientSnapshot, VitalSigns
from app.rag.pipeline import _answer_checks


def snapshot(*, band="adult", systolic=120, care="outpatient"):
    return CaseSnapshot(
        patients=[
            PatientSnapshot(
                age=AgeInfo(band=band),
                vitals=VitalSigns(systolic=systolic),
                careContext=care,
            )
        ]
    )


def test_pediatric_text_on_adult_case_is_flagged():
    answer = {"patientApplication": "In children, start narrow-spectrum therapy."}
    issues = _answer_checks(answer, [], snapshot(band="adult"))
    assert any("pediatric" in issue for issue in issues)


def test_severe_claim_on_non_severe_case_is_flagged():
    answer = {"patientApplication": "This patient has severe sepsis and needs ICU care."}
    issues = _answer_checks(answer, [], snapshot(systolic=125, care="outpatient"))
    assert any("severe disease" in issue for issue in issues)


def test_rationale_without_overlap_with_cited_item_is_flagged():
    answer = {
        "patientApplication": "",
        "rationale": [
            {"text": "Renal replacement removes the drug", "citations": ["C1"]}
        ],
    }
    verified = [
        {
            "citation": "C1",
            "recommendation": "We recommend percutaneous drainage of the abscess.",
            "quote": "percutaneous drainage of the abscess",
        }
    ]
    issues = _answer_checks(answer, verified, None)
    assert any("overlap" in issue for issue in issues)


def test_consistent_answer_passes_checks():
    answer = {
        "patientApplication": "In this adult outpatient, start oral therapy.",
        "rationale": [
            {"text": "Percutaneous drainage is recommended", "citations": ["C1"]}
        ],
    }
    verified = [
        {
            "citation": "C1",
            "recommendation": "We recommend percutaneous drainage.",
            "quote": "percutaneous drainage",
        }
    ]
    assert _answer_checks(answer, verified, snapshot()) == []

def test_verified_payload_keeps_numeric_table_lookup_items():
    from app.rag.pipeline import _verified_payload

    problems = [
        {
            "title": "table lookup",
            "items": [
                {
                    "recommendation": "70 (154) 2.1 2.1 2.1",
                    "quote": "70 (154) 2.1 2.1 2.1",
                    "citation": {"id": "C8"},
                }
            ],
        }
    ]
    payload = _verified_payload(problems)
    assert len(payload) == 1
    assert payload[0]["recommendation"].startswith("70 (154)")
    assert payload[0]["citation"] == "C8"
