"""Synthetic Phase C2 tests for recommendation adapters.

All fixtures are short synthetic guideline sentences; no real guideline text
or patient data is used.
"""
from __future__ import annotations

from app.rag import chunker, rec_adapters

IDSA_TEXT = (
    "Diagnostic Evaluation\n"
    "1.\n"
    "Routine history, physical examination, and laboratory studies will "
    "identify most patients with suspected infection (A-II).\n"
    "2.\n"
    "In adult patients not undergoing immediate laparotomy, computed "
    "tomography is the imaging modality of choice (B-II).\n"
    "3. Blood cultures should be obtained before antibiotics are started (C-III).\n"
)

KDIGO_TEXT = (
    "Chapter 2.1\n"
    "Recommendation 2.1.2: We recommend using externally validated clinical "
    "risk models to identify adults at risk (1C).\n"
    "Recommendation 2.1.3: We suggest using serum cystatin C when creatinine "
    "is less accurate (2B).\n"
    "Practice Point 1.1.2: A baseline serum creatinine value should be "
    "ascertained for all patients with suspected AKI.\n"
)

SSC_TEXT = (
    "1. For hospitals and health systems, we \u201crecommend\u201d using a "
    "performance improvement program (strong recommendation, moderate "
    "certainty evidence for screening) (strong recommendation, very low "
    "certainty evidence for standard operating procedures).\n"
    "Recommendation 1. We suggest noninvasive sampling rather than invasive "
    "sampling (weak recommendation, low-quality evidence).\n"
)

ESC_TEXT = (
    "Anticoagulation is recommended for patients with high-risk pulmonary "
    "embolism (Class I, Level A).\n"
    "Thrombolysis may be considered in haemodynamically unstable patients "
    "(Class IIa, Level B).\n"
    "Routine vena cava filters are not recommended (Class III, Level B).\n"
)

GENERIC_TEXT = (
    "We recommend early administration of antibiotics in suspected sepsis. "
    "Patients should be reassessed within one hour. "
    "The appendix lists the search strategy. "
    "We suggest using lactate to guide resuscitation. "
    "Renal replacement therapy is not recommended for every patient."
)


def test_idsa_adapter_returns_number_grade_and_verbatim_spans() -> None:
    matches = rec_adapters.ADAPTERS["idsa"].find(IDSA_TEXT)
    assert [m.number for m in matches] == [1, 2, 3]
    assert [m.grade for m in matches] == ["A-II", "B-II", "C-III"]
    assert [m.strength for m in matches] == ["A", "B", "C"]
    assert [m.evidenceQuality for m in matches] == ["II", "II", "III"]
    assert all(m.gradeSystem == "idsa" for m in matches)
    for match in matches:
        span = match.text(IDSA_TEXT)
        assert span in IDSA_TEXT
        assert chunker.is_verbatim(span, IDSA_TEXT)
    assert "Routine history" in matches[0].text(IDSA_TEXT)
    assert matches[2].text(IDSA_TEXT).startswith("3. Blood cultures")


def test_kdigo_adapter_reads_numbered_recommendations_and_practice_points() -> None:
    matches = rec_adapters.ADAPTERS["kdigo"].find(KDIGO_TEXT)
    assert [m.number for m in matches] == ["2.1.2", "2.1.3", "1.1.2"]
    graded, second, practice = matches
    assert graded.grade == "1C"
    assert graded.strength == "1"
    assert graded.evidenceQuality == "C"
    assert graded.text(KDIGO_TEXT).startswith("Recommendation 2.1.2:")
    assert second.grade == "2B"
    assert second.strength == "2"
    assert second.evidenceQuality == "B"
    assert practice.grade == ""
    assert practice.strength == ""
    assert practice.evidenceQuality == ""
    assert practice.text(KDIGO_TEXT).startswith("Practice Point 1.1.2:")
    assert all(chunker.is_verbatim(m.text(KDIGO_TEXT), KDIGO_TEXT) for m in matches)


def test_ssc_adapter_handles_strength_certainty_and_multi_parentheticals() -> None:
    matches = rec_adapters.ADAPTERS["ssc"].find(SSC_TEXT)
    assert len(matches) == 2
    first, second = matches
    assert first.number == 1
    assert first.strength == "strong"
    assert first.evidenceQuality == "moderate"
    assert "very low certainty evidence for standard operating procedures" in first.text(
        SSC_TEXT
    )
    assert second.number == 1
    assert second.strength == "weak"
    assert second.evidenceQuality == "low"
    assert "noninvasive sampling" in second.text(SSC_TEXT)
    assert all(chunker.is_verbatim(m.text(SSC_TEXT), SSC_TEXT) for m in matches)


def test_esc_adapter_reads_class_and_level() -> None:
    matches = rec_adapters.ADAPTERS["esc"].find(ESC_TEXT)
    assert [m.strength for m in matches] == ["Class I", "Class IIa", "Class III"]
    assert [m.evidenceQuality for m in matches] == ["Level A", "Level B", "Level B"]
    assert [m.grade for m in matches] == [
        "Class I, Level A",
        "Class IIa, Level B",
        "Class III, Level B",
    ]
    assert all(m.gradeSystem == "esc" for m in matches)
    assert all(chunker.is_verbatim(m.text(ESC_TEXT), ESC_TEXT) for m in matches)
    assert "Thrombolysis" in matches[1].text(ESC_TEXT)


def test_generic_adapter_matches_recommendation_sentences_only() -> None:
    matches = rec_adapters.ADAPTERS["generic"].find(GENERIC_TEXT)
    spans = [m.text(GENERIC_TEXT) for m in matches]
    assert len(matches) == 4
    assert spans[0].startswith("We recommend early administration")
    assert spans[1].startswith("Patients should be reassessed")
    assert spans[2].startswith("We suggest using lactate")
    assert spans[3].startswith("Renal replacement therapy is not recommended")
    assert all("appendix" not in span for span in spans)
    assert all(m.grade == "" and m.gradeSystem == "generic" for m in matches)
    assert all(chunker.is_verbatim(span, GENERIC_TEXT) for span in spans)


def test_select_adapter_accepts_suggestion_only_with_three_matches() -> None:
    accepted = rec_adapters.select_adapter(IDSA_TEXT, suggested="idsa")
    assert accepted.name == "idsa"
    assert accepted.accepted_suggestion is True
    assert accepted.matches == 3

    rejected = rec_adapters.select_adapter(IDSA_TEXT, suggested="kdigo")
    assert rejected.name == "idsa"
    assert rejected.accepted_suggestion is False
    assert rejected.reason == "suggestion_below_min_matches"

    fallback = rec_adapters.select_adapter(GENERIC_TEXT, suggested="kdigo")
    assert fallback.name == "generic"
    assert fallback.accepted_suggestion is False


def test_select_adapter_auto_detects_without_suggestion() -> None:
    selection = rec_adapters.select_adapter(KDIGO_TEXT)
    assert selection.name == "kdigo"
    assert selection.matches == 3
    assert selection.suggested is None


def test_adapter_registry_names_and_aliases() -> None:
    assert set(rec_adapters.ADAPTERS) == {"idsa", "kdigo", "ssc", "esc", "generic"}
    assert rec_adapters.normalize_adapter_name("idsa_style") == "idsa"
    assert rec_adapters.normalize_adapter_name("KDIGO") == "kdigo"
    assert rec_adapters.normalize_adapter_name("unknown-system") is None
