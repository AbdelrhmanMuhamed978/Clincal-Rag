"""Deterministic calculator unit tests (no DB, no vendor JS)."""
from __future__ import annotations

from app.rag import calculators


def test_crcl_male_and_female():
    male = calculators.cockcroft_gault_crcl(60, 70, 1.0, "male")
    assert male["status"] == "ok"
    assert male["value"] == round((140 - 60) * 70 / 72, 2)
    female = calculators.cockcroft_gault_crcl(60, 70, 1.0, "F")
    assert female["value"] == round(male["value"] * 0.85, 2)
    assert female["units"] == "mL/min"


def test_crcl_missing_inputs_never_zero_substituted():
    result = calculators.cockcroft_gault_crcl(None, 70, 1.0, "male")
    assert result["status"] == "incomplete"
    assert result["score"] is None and result["value"] is None
    assert result["missing_fields"] == ["age_years"]
    result = calculators.cockcroft_gault_crcl(None, None, None, None)
    assert result["status"] == "incomplete"
    assert result["missing_fields"] == ["age_years", "weight_kg", "scr_mg_dl", "sex"]


def test_crcl_invalid_inputs():
    assert calculators.cockcroft_gault_crcl(60, 70, 0, "male")["status"] == "invalid"
    assert calculators.cockcroft_gault_crcl(60, 70, 1.0, "unknown")["status"] == "invalid"


def test_curb65_scoring_and_components():
    result = calculators.curb65(True, 8.0, 32, 85, 55, 70)
    assert result["status"] == "ok"
    assert result["score"] == 5
    assert result["components"]["urea_gt_7_mmol_l"] == 1
    low = calculators.curb65(False, 5.0, 18, 120, 80, 40)
    assert low["score"] == 0
    incomplete = calculators.curb65(None, 5.0, 18, 120, 80, 40)
    assert incomplete["status"] == "incomplete"
    assert incomplete["missing_fields"] == ["confusion"]


def test_cha2ds2_vasc_age_and_sex_scoring():
    result = calculators.cha2ds2_vasc(
        chf=True, hypertension=True, age_years=76, diabetes=True,
        stroke_tia_history=True, vascular_disease=True, sex="female",
    )
    assert result["score"] == 9
    male_young = calculators.cha2ds2_vasc(
        chf=False, hypertension=False, age_years=50, diabetes=False,
        stroke_tia_history=False, vascular_disease=False, sex="male",
    )
    assert male_young["score"] == 0
    female_only = calculators.cha2ds2_vasc(
        chf=False, hypertension=False, age_years=50, diabetes=False,
        stroke_tia_history=False, vascular_disease=False, sex="female",
    )
    assert female_only["score"] == 1


def test_has_bled_scores_and_missing():
    result = calculators.has_bled(
        hypertension=True, abnormal_renal=True, abnormal_liver=False,
        stroke_history=True, bleeding_history=False, labile_inr=True,
        age_years=70, drugs_antiplatelet_nsaid=True, alcohol=False,
    )
    assert result["status"] == "ok"
    assert result["score"] == 6
    incomplete = calculators.has_bled(
        hypertension=None, abnormal_renal=True, abnormal_liver=False,
        stroke_history=True, bleeding_history=False, labile_inr=True,
        age_years=70, drugs_antiplatelet_nsaid=True, alcohol=False,
    )
    assert incomplete["status"] == "incomplete"
    assert incomplete["missing_fields"] == ["hypertension"]


def test_body_weight_and_bsa():
    ibw = calculators.ideal_body_weight_kg(170, "male")
    assert ibw["status"] == "ok"
    expected = 50 + 2.3 * ((170 / 2.54) - 60)
    assert ibw["value"] == round(expected, 2)
    adj = calculators.adjusted_body_weight_kg(100, 170, "male")
    assert adj["value"] == round(ibw["value"] + 0.4 * (100 - ibw["value"]), 2)
    bsa = calculators.bsa_mosteller(70, 170)
    assert bsa["value"] == 1.818
    assert calculators.ideal_body_weight_kg(None, "male")["status"] == "incomplete"


def test_unit_conversion_same_dimension_only():
    result = calculators.convert_units(500, "mg", "g")
    assert result["status"] == "ok" and result["value"] == 0.5
    back = calculators.convert_units(2, "l", "ml")
    assert back["value"] == 2000
    invalid = calculators.convert_units(5, "mg", "mmol/L")
    assert invalid["status"] == "invalid"
    assert calculators.convert_units(None, "mg", "g")["status"] == "incomplete"


def test_compute_dispatch_and_unknown():
    ok = calculators.compute("curb65", confusion=False, urea_mmol_l=5,
                             respiratory_rate=20, systolic_bp=120,
                             diastolic_bp=80, age_years=50)
    assert ok["status"] == "ok"
    unknown = calculators.compute("not_a_score")
    assert unknown["status"] == "invalid"
    # Missing inputs are "incomplete" with the exact missing_fields list (never 0).
    missing_inputs = calculators.compute("bsa_mosteller", wrong=1)
    assert missing_inputs["status"] == "incomplete"
    assert missing_inputs["score"] is None and missing_inputs["value"] is None
    assert missing_inputs["missing_fields"] == ["weight_kg", "height_cm"]
    assert calculators.compute("ideal_body_weight_kg", height_cm=175, sex="male")["status"] == "ok"
