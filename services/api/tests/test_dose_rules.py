"""DB-free tests for deterministic dose-rule selection and calculation (Phase 3)."""
from __future__ import annotations

from app.rag import dose_rules

CEF_QUOTE = (
    "Ceftriaxone 2 g intravenously once daily is recommended for community-acquired "
    "pneumonia. Maximum dose 4 g/day."
)
VANCO_QUOTE = (
    "Vancomycin 15 mg/kg intravenously every 12 hours for CrCl 50 mL/min or greater; "
    "for CrCl 30 to 50 mL/min give 15 mg/kg every 24 hours. Maximum 2000 mg per dose."
)


def _cef_rule(**overrides):
    rule = {
        "ruleId": "lxp:1:dosing-adult:0",
        "drugId": "drug:ceftriaxone",
        "indication": "community-acquired pneumonia",
        "population": {"ageGroup": "adult", "weightBased": False},
        "route": "intravenous",
        "dose": {"amount": 2, "unit": "g", "perKg": False},
        "frequency": "once daily",
        "duration": None,
        "maxDose": {"amount": "4", "unit": "g"},
        "renalBands": [],
        "source": {"quote": CEF_QUOTE},
        "review": {"status": "pharmacist_approved", "reviewer": "pharm-1"},
    }
    rule.update(overrides)
    return rule


def _vanco_rule(**overrides):
    rule = {
        "ruleId": "lxp:9:dosing-adult:0",
        "drugId": "drug:vancomycin",
        "indication": None,
        "population": {"ageGroup": "adult", "weightBased": True},
        "route": "intravenous",
        "dose": {"amount": 15, "unit": "mg", "perKg": True},
        "frequency": "every 12 hours",
        "duration": None,
        "maxDose": {"amount": "2000", "unit": "mg"},
        "renalBands": [
            {"minGfr": 50, "maxGfr": None, "gfrUnit": "mL/min", "dose": "15 mg/kg every 12 hours"},
            {"minGfr": 30, "maxGfr": 50, "gfrUnit": "mL/min", "dose": "15 mg/kg every 24 hours"},
        ],
        "source": {"quote": VANCO_QUOTE},
        "review": {"status": "pharmacist_approved", "reviewer": "pharm-1"},
    }
    rule.update(overrides)
    return rule


def test_select_rule_requires_pharmacist_approval():
    unreviewed = _cef_rule(review={"status": "unreviewed"})
    result = dose_rules.select_rule(
        [unreviewed], drug_id="drug:ceftriaxone", indication="community-acquired pneumonia"
    )
    assert result["status"] == "no_approved_rule"
    assert result["rule"] is None
    assert result["unapprovedCandidates"] == 1

    rejected = _cef_rule(review={"status": "rejected"})
    assert dose_rules.select_rule([rejected], drug_id="drug:ceftriaxone")["status"] == "no_approved_rule"


def test_select_rule_matches_population_route_and_indication():
    rule = _cef_rule()
    selected = dose_rules.select_rule(
        [rule],
        drug_id="drug:ceftriaxone",
        age_group="adult",
        route="IV",
        indication="Community-acquired pneumonia",
    )
    assert selected["status"] == "selected"
    assert selected["rule"]["ruleId"] == "lxp:1:dosing-adult:0"

    # Pediatric request never falls back to an adult-only rule.
    pediatric = dose_rules.select_rule(
        [rule], drug_id="drug:ceftriaxone", age_group="pediatric", indication="pneumonia"
    )
    assert pediatric["status"] == "no_matching_rule"

    # Route mismatch is excluded.
    oral = dose_rules.select_rule(
        [rule], drug_id="drug:ceftriaxone", route="oral", indication="pneumonia"
    )
    assert oral["status"] == "no_matching_rule"

    # Indication mismatch is excluded (never silently reuse another indication's rule).
    other = dose_rules.select_rule(
        [rule], drug_id="drug:ceftriaxone", indication="meningitis"
    )
    assert other["status"] == "no_matching_rule"

    # A generic rule (no indication) is eligible and ranks below an exact match.
    generic = _cef_rule(ruleId="lxp:1:dosing-adult:1", indication=None)
    ranked = dose_rules.select_rule(
        [generic, rule], drug_id="drug:ceftriaxone", indication="community-acquired pneumonia"
    )
    assert ranked["rule"]["ruleId"] == "lxp:1:dosing-adult:0"


def test_select_rule_renal_band_requires_gfr_and_selects_band():
    rule = _vanco_rule()
    missing = dose_rules.select_rule([rule], drug_id="drug:vancomycin", age_group="adult")
    assert missing["status"] == "renal_function_required"

    band_50 = dose_rules.select_rule(
        [rule], drug_id="drug:vancomycin", gfr_ml_min=60, gfr_basis="crcl"
    )
    assert band_50["status"] == "selected"
    assert band_50["band"]["minGfr"] == 50

    band_30 = dose_rules.select_rule(
        [rule], drug_id="drug:vancomycin", gfr_ml_min=40, gfr_basis="crcl"
    )
    assert band_30["band"]["minGfr"] == 30

    # Upper bound is exclusive: 50 falls into the >=50 band.
    boundary = dose_rules.select_rule(
        [rule], drug_id="drug:vancomycin", gfr_ml_min=50, gfr_basis="crcl"
    )
    assert boundary["band"]["minGfr"] == 50

    no_band = dose_rules.select_rule(
        [rule], drug_id="drug:vancomycin", gfr_ml_min=20, gfr_basis="crcl"
    )
    assert no_band["status"] == "no_matching_renal_band"

    # eGFR cannot select a CrCl (mL/min) band.
    wrong_basis = dose_rules.select_rule(
        [rule], drug_id="drug:vancomycin", gfr_ml_min=60, gfr_basis="eGFR"
    )
    assert wrong_basis["status"] == "no_matching_renal_band"


def test_calculate_dose_standard_rule():
    result = dose_rules.calculate_dose(_cef_rule())
    assert result["status"] == "calculated"
    dose = result["dose"]
    assert dose["amount"] == 2
    assert dose["unit"] == "g"
    assert dose["route"] == "intravenous"
    assert dose["frequency"] == "once daily"
    assert dose["text"] == "2 g intravenous once daily"
    assert result["ruleId"] == "lxp:1:dosing-adult:0"


def test_calculate_dose_weight_based_requires_weight_and_checks_max():
    rule = _vanco_rule(renalBands=[])
    missing = dose_rules.calculate_dose(rule)
    assert missing["status"] == "weight_required"
    assert missing["dose"] is None

    normal = dose_rules.calculate_dose(rule, weight_kg=70)
    assert normal["status"] == "calculated"
    assert normal["dose"]["amount"] == 1050
    assert normal["dose"]["unit"] == "mg"
    assert normal["dose"]["perKg"] is True
    assert normal["dose"]["weightKg"] == 70

    exceeded = dose_rules.calculate_dose(rule, weight_kg=150)
    assert exceeded["status"] == "max_dose_exceeded"
    assert exceeded["dose"] is None
    assert "exceeds" in exceeded["reasons"][0]


def test_calculate_dose_renal_band_parses_and_applies_weight():
    rule = _vanco_rule()
    missing = dose_rules.calculate_dose(rule)
    assert missing["status"] == "renal_function_required"

    band = dose_rules.calculate_dose(rule, weight_kg=70, gfr_ml_min=40, gfr_basis="crcl")
    assert band["status"] == "calculated"
    assert band["dose"]["amount"] == 1050
    assert band["dose"]["frequency"] == "every 24 hours"
    assert band["dose"]["bandText"] == "15 mg/kg every 24 hours"

    high = dose_rules.calculate_dose(rule, weight_kg=70, gfr_ml_min=60, gfr_basis="crcl")
    assert high["status"] == "calculated"
    assert high["dose"]["frequency"] == "every 12 hours"


def test_calculate_dose_band_text_unparsed_never_guesses():
    rule = _vanco_rule(
        renalBands=[{"minGfr": 30, "maxGfr": 50, "gfrUnit": "mL/min", "dose": "reduce dose"}]
    )
    result = dose_rules.calculate_dose(rule, weight_kg=70, gfr_ml_min=40, gfr_basis="crcl")
    assert result["status"] == "band_dose_unparsed"
    assert result["dose"] is None


def test_calculate_dose_rejects_unapproved_and_unproven_numbers():
    unapproved = _cef_rule(review={"status": "unreviewed"})
    assert dose_rules.calculate_dose(unapproved)["status"] == "unapproved_rule"

    bad_quote = _cef_rule(source={"quote": "Ceftriaxone is given once daily."})
    result = dose_rules.calculate_dose(bad_quote)
    assert result["status"] == "rule_quote_mismatch"
    assert result["dose"] is None

    no_quote = _cef_rule(source={"quote": ""})
    assert dose_rules.calculate_dose(no_quote)["status"] == "rule_quote_missing"

    assert dose_rules.calculate_dose(None)["status"] == "no_approved_rule"


def test_calculate_dose_range_amount_requires_selection():
    rule = _cef_rule(
        dose={"amount": 1, "unit": "g", "perKg": False, "amountText": "1 to 2"}
    )
    result = dose_rules.calculate_dose(rule)
    assert result["status"] == "range_dose_requires_selection"
    assert result["dose"] is None
    assert dose_rules.parse_band_dose("10 to 15 mg/kg every 12 hours") is None


def test_normalizers_and_dose_text():
    assert dose_rules.normalize_route("P.O.") == "oral"
    assert dose_rules.normalize_route("IV") == "intravenous"
    assert dose_rules.normalize_age_group("paediatric") == "pediatric"
    assert dose_rules.normalize_age_group("elderly") == "geriatric"
    assert dose_rules.normalize_gfr_basis("CKD-EPI eGFR") == "egfr"
    assert dose_rules.normalize_gfr_basis("Cockcroft-Gault CrCl") == "crcl"
    assert dose_rules.dose_text({"amount": 1.5, "unit": "g", "route": "oral"}) == "1.5 g oral"


def test_renal_mention_without_parsed_bands_signals_unparsed():
    quote = "Ceftriaxone 2 g intravenously once daily; adjust dose in renal impairment."
    rule = _cef_rule(source={"quote": quote}, indication=None)
    assert dose_rules.renal_bands_unparsed(rule) is True
    selected = dose_rules.select_rule([rule], drug_id="drug:ceftriaxone")
    assert selected["status"] == "selected"
    assert selected["renalBandsUnparsed"] is True
    assert dose_rules.RENAL_UNPARSED_WARNING in selected["warnings"]

    calc = dose_rules.calculate_dose(rule)
    assert calc["status"] == "calculated"
    assert calc["renalBandsUnparsed"] is True
    assert dose_rules.RENAL_UNPARSED_WARNING in calc["warnings"]
    warning = dose_rules.RENAL_UNPARSED_WARNING.lower()
    assert "must be confirmed" in warning and "never" in warning

    # A rule with no renal wording and no bands is not flagged.
    assert dose_rules.renal_bands_unparsed(_cef_rule()) is False
    # A rule with parsed bands is not flagged either.
    assert dose_rules.renal_bands_unparsed(_vanco_rule()) is False
