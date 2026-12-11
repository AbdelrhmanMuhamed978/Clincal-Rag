from app.rag.pipeline import _drop_unsupported_numbers


def test_drops_only_sentences_with_unsupported_numbers():
    answer = {
        "bottomLine": "Start empiric therapy. Give 15 mg/kg daily.",
        "patientApplication": "No change for this patient.",
        "rationale": [
            {"text": "Dose 15 mg/kg is used. C1", "citations": ["C1"]},
            {"text": "Source control is urgent. C2", "citations": ["C2"]},
        ],
        "uncertainty": [],
        "missingData": ["Weight is missing."],
        "nextSteps": ["Reassess at 48 hours. C2"],
    }
    _drop_unsupported_numbers(answer, {"15"})
    assert answer["bottomLine"] == "Start empiric therapy."
    assert answer["patientApplication"] == "No change for this patient."
    assert [item["text"] for item in answer["rationale"]] == [
        "Source control is urgent. C2"
    ]
    assert answer["nextSteps"] == ["Reassess at 48 hours. C2"]
    assert answer["missingData"] == ["Weight is missing."]


def test_keeps_numbers_when_none_are_forbidden():
    answer = {
        "bottomLine": "Give 15 mg/kg daily. C1",
        "patientApplication": "",
        "rationale": [],
        "uncertainty": [],
        "missingData": [],
        "nextSteps": [],
    }
    _drop_unsupported_numbers(answer, set())
    assert answer["bottomLine"] == "Give 15 mg/kg daily. C1"