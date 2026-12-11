from app.rag import units


def test_mass_conversion_is_equivalent():
    assert units.number_issues("Give 1 g once daily.", "Give 1000 mg once daily.") == []


def test_volume_conversion_is_equivalent():
    assert units.number_issues("Give 500 mL.", "Give 0.5 L.") == []


def test_mass_volume_conversion_is_equivalent():
    assert units.number_issues("Glucose 10 mg/dL.", "Glucose 100 mg/L.") == []


def test_count_conversion_is_equivalent():
    assert (
        units.number_issues(
            "Platelets 150,000/µL.", "Platelets 150 ×10⁹/L."
        )
        == []
    )


def test_mass_versus_volume_is_a_unit_mismatch():
    issues = units.number_issues("Give 10 mg.", "Give 10 mL.")
    assert any(issue.startswith("unit mismatch") for issue in issues)


def test_charge_versus_amount_is_a_unit_mismatch():
    issues = units.number_issues(
        "Potassium was 4.0 mmol/L.", "Potassium was 4.0 mEq/L."
    )
    assert any(issue.startswith("unit mismatch") for issue in issues)


def test_dose_forms_do_not_silently_convert():
    issues = units.number_issues("Take 2 tablets.", "Take 2 capsules.")
    assert any(issue.startswith("unit mismatch") for issue in issues)


def test_unrelated_literal_number_cannot_mask_the_dose():
    issues = units.number_issues("Give 1 g.", "Review in 1 hour.")
    assert issues


def test_converted_missing_number_is_detected():
    issues = units.number_issues("Give 2 g.", "Give 900 mg.")
    assert "number(s) not in source: 2" in issues


def test_plain_numbers_without_units_keep_literal_behaviour():
    assert units.number_issues("Aim for a MAP of 65.", "Aim for a MAP of 65.") == []
    assert units.number_issues("Aim for a MAP of 70.", "Aim for a MAP of 65.") == [
        "number(s) not in source: 70"
    ]
