"""DB-free tests for the Phase 2 drug/plan atom verifier."""
from __future__ import annotations

from app.rag import plan_verifier
from app.rag.drugs import EntityResolver

QUOTE = (
    "Ceftriaxone 2 g intravenously once daily is recommended for adult bacterial "
    "sepsis therapy. Maximum dose 4 g/day."
)
RESOLVER = EntityResolver.static_fallback()
CANONICAL = {"drug:ceftriaxone", "drug:warfarin", "drug:clopidogrel", "drug:amiodarone"}


def _rule(**overrides):
    rule = {
        "ruleId": "lxp:1:dosing-adult:0",
        "drugId": "drug:ceftriaxone",
        "population": {"ageGroup": "adult", "weightBased": False},
        "route": "intravenous",
        "dose": {"amount": 2, "unit": "g", "text": "2 g"},
        "frequency": "once daily",
        "duration": None,
        "maxDose": {"amount": "4", "unit": "g"},
        "renalBands": [],
        "source": {"source": "lexicomp", "sourceDocId": 1, "fieldLabel": "Dosing: Adult", "quote": QUOTE},
        "review": {"status": "pharmacist_approved", "reviewer": "pharm-1", "reviewedAt": "2026-12-29"},
    }
    rule.update(overrides)
    return rule


def _option(**overrides):
    option = {
        "drugId": "drug:ceftriaxone",
        "displayName": "ceftriaxone",
        "role": "first-line",
        "doseRuleId": "lxp:1:dosing-adult:0",
        "doseRuleReview": "pharmacist_approved",
        "dose": {
            "amount": 2,
            "unit": "g",
            "route": "intravenous",
            "frequency": "once daily",
            "duration": None,
        },
        "interactions": [],
        "safetyStatus": "cleared",
        "safetyReasons": [],
        "citations": ["C1", "drug:ceftriaxone", "lxp:1"],
    }
    option.update(overrides)
    return option


def _verify_option(option, **kwargs):
    params = dict(
        canonical_ids=CANONICAL,
        resolver=RESOLVER,
        dose_rules={"lxp:1:dosing-adult:0": _rule()},
        interactions=[],
        lxp_interactions=[],
        names_by_id={},
    )
    params.update(kwargs)
    return plan_verifier.verify_drug_option(option, **params)


def _codes(issues):
    return {issue["code"] for issue in issues}


def test_dose_rule_structural_and_numeric_checks():
    assert plan_verifier.verify_dose_rule(_rule()) == []
    bad_number = _rule(dose={"amount": 5, "unit": "g", "text": "5 g"})
    assert "rule_number_mismatch" in _codes(plan_verifier.verify_dose_rule(bad_number))
    bad_review = _rule(review={"status": "maybe"})
    assert "rule_review_status" in _codes(plan_verifier.verify_dose_rule(bad_review))
    bad_band = _rule(
        renalBands=[{"minGfr": 30, "maxGfr": 50, "gfrUnit": "eGFR units", "dose": "1 g every 12 hours"}]
    )
    codes = _codes(plan_verifier.verify_dose_rule(bad_band))
    assert "rule_gfr_unit" in codes
    assert "rule_number_mismatch" in codes  # 12 / 1 are not in the quote
    no_quote = _rule(source={"quote": ""})
    assert _codes(plan_verifier.verify_dose_rule(no_quote)) == {"rule_quote_missing"}


def test_valid_drug_option_passes():
    assert _verify_option(_option()) == []


def test_unknown_drug_entity_and_display_mismatch():
    issues = _verify_option(_option(drugId="drug:notreal", displayName="ceftriaxone"))
    assert "unknown_drug_entity" in _codes(issues)
    mismatch = _verify_option(_option(displayName="warfarin"))
    assert "drug_entity_mismatch" in _codes(mismatch)
    assert "unknown_drug_entity" in _codes(_verify_option(_option(displayName="notarealdrug")))


def test_uncited_drug_row_and_checklist_citation():
    assert "uncited_drug_row" in _codes(_verify_option(_option(citations=[])))
    issues = _verify_option(_option(citations=["C1", "cco:5356331"]))
    assert "checklist_citation_in_drug_row" in _codes(issues)


def test_dose_requires_approved_rule():
    unreviewed = {"lxp:1:dosing-adult:0": _rule(review={"status": "unreviewed"})}
    issues = _verify_option(_option(doseRuleReview="unreviewed"), dose_rules=unreviewed)
    assert "dose_rule_unapproved" in _codes(issues)
    # With review not required, the quote provenance check still runs.
    assert _verify_option(_option(doseRuleReview="unreviewed"), dose_rules=unreviewed, rule_review_required=False) == []
    assert "dose_without_rule" in _codes(_verify_option(_option(doseRuleId="")))
    missing = _verify_option(_option(doseRuleId="lxp:missing"))
    assert "dose_rule_missing" in _codes(missing)
    stale_review = _verify_option(_option(doseRuleReview="unreviewed"))
    assert "dose_rule_review_mismatch" in _codes(stale_review)


def test_dose_quote_and_rule_mismatches():
    wrong_dose = _option(
        dose={"amount": 1, "unit": "g", "route": "intravenous", "frequency": "once daily"}
    )
    issues = _verify_option(wrong_dose)
    assert "dose_quote_mismatch" in _codes(issues)
    assert "dose_rule_mismatch" in _codes(issues)
    wrong_route = _option(
        dose={"amount": 2, "unit": "g", "route": "oral", "frequency": "once daily"}
    )
    assert "route_mismatch" in _codes(_verify_option(wrong_route))
    wrong_freq = _option(
        dose={"amount": 2, "unit": "g", "route": "intravenous", "frequency": "twice daily"}
    )
    assert "frequency_mismatch" in _codes(_verify_option(wrong_freq))
    over_max = _option(
        dose={"amount": 6, "unit": "g", "route": "intravenous", "frequency": "once daily"}
    )
    codes = _codes(_verify_option(over_max))
    assert "max_dose_exceeded" in codes
    assert "dose_quote_mismatch" in codes


def test_interactions_ddi_lxp_and_unknown():
    partner = {"with": "warfarin", "severity": "Major", "summary": "bleeding risk"}
    option = _option(interactions=[partner])
    ddi_records = [
        {
            "interactionId": "ddi:1",
            "objectDrugId": "drug:warfarin",
            "precipitantDrugId": "drug:ceftriaxone",
            "severityLabel": "Major",
            "riskRaw": 3,
        }
    ]
    assert _verify_option(option, interactions=ddi_records) == []
    # Unknown pair is rejected (absence of a pair is not evidence of safety).
    unknown = _verify_option(option)
    assert "interaction_not_found" in _codes(unknown)
    # Severity mismatch against the record is rejected.
    mismatch = _verify_option(
        _option(interactions=[{**partner, "severity": "Minor"}]), interactions=ddi_records
    )
    assert "interaction_severity_mismatch" in _codes(mismatch)
    # LXP-only evidence mentioning the partner satisfies the check.
    lxp = [{"drugId": "drug:warfarin", "text": "Ceftriaxone may increase warfarin effect."}]
    names = {"drug:warfarin": ["warfarin"], "drug:ceftriaxone": ["ceftriaxone"]}
    assert _verify_option(option, lxp_interactions=lxp, names_by_id=names) == []
    # LXP text about another drug does not count.
    other_lxp = [{"drugId": "drug:warfarin", "text": "Aspirin may increase bleeding risk."}]
    assert "interaction_not_found" in _codes(
        _verify_option(option, lxp_interactions=other_lxp, names_by_id=names)
    )
    # Unknown partner entity is flagged.
    assert "unknown_drug_entity" in _codes(
        _verify_option(_option(interactions=[{"with": "notarealdrug"}]))
    )
    # Claiming a DDI source without a DDI record is flagged even with LXP evidence.
    claimed = _option(interactions=[{**partner, "source": "ddi2102.db/monograph"}])
    assert "interaction_source_mismatch" in _codes(
        _verify_option(claimed, lxp_interactions=lxp, names_by_id=names)
    )


def test_blocked_safety_gate_can_never_be_dropped():
    blocked_reason = {"type": "allergy", "status": "blocked", "source": "drug_monographs"}
    dropped = _option(safetyStatus="cleared", safetyReasons=[blocked_reason])
    assert "blocked_gate_dropped" in _codes(_verify_option(dropped))
    warning = _option(safetyStatus="warning", safetyReasons=[blocked_reason])
    assert "blocked_gate_dropped" in _codes(_verify_option(warning))
    kept = _option(safetyStatus="blocked", safetyReasons=[blocked_reason])
    assert _verify_option(kept) == []
    no_reason = _option(safetyStatus="blocked", safetyReasons=[])
    assert "blocked_without_reason" in _codes(_verify_option(no_reason))
    invalid = _option(safetyStatus="fine")
    assert "invalid_safety_status" in _codes(_verify_option(invalid))


def _plan(**overrides):
    plan = {
        "planId": "plan:1",
        "status": "draft_requires_review",
        "problems": [
            {
                "title": "Bacterial sepsis",
                "guidelineEvidence": [{"text": "Ceftriaxone 2 g IV once daily.", "citation": "C1"}],
                "planChecklist": [{"text": "Give antibiotics early", "source": "5MCC", "use": "checklist-only"}],
                "drugOptions": [_option()],
            }
        ],
    }
    plan.update(overrides)
    return plan


def test_plan_verifier_valid_plan_passes():
    issues = plan_verifier.verify_plan(
        _plan(),
        canonical_ids=CANONICAL,
        resolver=RESOLVER,
        dose_rules={"lxp:1:dosing-adult:0": _rule()},
    )
    assert issues == []


def test_plan_status_and_5mcc_separation():
    bad_status = _plan(status="approved")
    assert "plan_not_draft" in _codes(
        plan_verifier.verify_plan(bad_status, canonical_ids=CANONICAL, resolver=RESOLVER, dose_rules={"lxp:1:dosing-adult:0": _rule()})
    )
    checklist_as_guideline = _plan()
    checklist_as_guideline["problems"][0]["guidelineEvidence"].append(
        {"text": "Give antibiotics early", "label": "5MCC checklist", "citation": "cco:5356331"}
    )
    issues = plan_verifier.verify_plan(
        checklist_as_guideline,
        canonical_ids=CANONICAL,
        resolver=RESOLVER,
        dose_rules={"lxp:1:dosing-adult:0": _rule()},
    )
    assert "checklist_in_guideline" in _codes(issues)
    unlabelled = _plan()
    unlabelled["problems"][0]["planChecklist"] = [{"text": "Give antibiotics early", "source": "5MCC"}]
    issues = plan_verifier.verify_plan(
        unlabelled,
        canonical_ids=CANONICAL,
        resolver=RESOLVER,
        dose_rules={"lxp:1:dosing-adult:0": _rule()},
    )
    assert "checklist_unlabelled" in _codes(issues)


def test_plan_verifier_aggregates_drug_option_issues_with_paths():
    bad = _plan()
    bad["problems"][0]["drugOptions"] = [
        _option(drugId="drug:notreal"),
        _option(safetyStatus="cleared", safetyReasons=[{"type": "renal", "status": "blocked"}]),
    ]
    issues = plan_verifier.verify_plan(
        bad,
        canonical_ids=CANONICAL,
        resolver=RESOLVER,
        dose_rules={"lxp:1:dosing-adult:0": _rule()},
    )
    paths = {issue["path"] for issue in issues}
    assert "problems[0].drugOptions[0]" in paths
    assert "problems[0].drugOptions[1]" in paths
    assert {"unknown_drug_entity", "blocked_gate_dropped"} <= _codes(issues)


def test_gbx_and_5mcc_citations_are_blocked_in_guideline_evidence():
    plan = _plan()
    plan["problems"][0]["guidelineEvidence"] = [
        {"text": "Ceftriaxone 2 g IV once daily.", "citation": "C1"},
        {"text": "Ceftriaxone 1 g vial", "citation": "gbx:123", "label": "GBX product"},
        {"text": "Give antibiotics early", "citation": "cco:5356331", "label": "5MCC checklist"},
        {"text": "Ceftriaxone entity", "citation": "drug:ceftriaxone"},
    ]
    issues = plan_verifier.verify_plan(
        plan,
        canonical_ids=CANONICAL,
        resolver=RESOLVER,
        dose_rules={"lxp:1:dosing-adult:0": _rule()},
    )
    codes = _codes(issues)
    assert "catalog_in_guideline" in codes
    assert "checklist_in_guideline" in codes
    catalog_paths = {i["path"] for i in issues if i["code"] == "catalog_in_guideline"}
    assert "problems[0].guidelineEvidence[1]" in catalog_paths
    assert "problems[0].guidelineEvidence[3]" in catalog_paths
    # The real guideline citation is untouched.
    assert "problems[0].guidelineEvidence[0]" not in {i["path"] for i in issues}


def test_unknown_or_missing_med_screen_cannot_be_summarized_as_safe():
    unknown = _option(
        interactionUnknowns=["drug:warfarin|drug:ceftriaxone"],
        notes="No significant interactions; safe to use.",
    )
    assert "unsafe_interaction_summary" in _codes(_verify_option(unknown))

    missing_meds = _option(
        interactionScreenStatus="blocked_missing_medications",
        summary="No drug interactions found.",
    )
    assert "unsafe_interaction_summary" in _codes(_verify_option(missing_meds))

    honest = _option(
        interactionUnknowns=["drug:warfarin|drug:ceftriaxone"],
        notes="No interaction record for this pair; not found is not evidence of safety.",
        safetyReasons=[
            {
                "type": "interaction_unknown",
                "status": "warning",
                "detail": "No interaction record for drug:warfarin + drug:ceftriaxone; not found is not evidence of safety.",
            }
        ],
    )
    assert _verify_option(honest) == []

    # A claim of safety with no unknown/incomplete screen is not flagged.
    clean = _option(notes="No significant interactions.")
    assert _verify_option(clean) == []

    plan = _plan()
    plan["problems"][0]["drugOptions"] = [unknown]
    plan["problems"][0]["safetySummary"] = ["No interactions; safe to combine."]
    plan["globalWarnings"] = ["Interaction database checked: no drug interactions."]
    issues = plan_verifier.verify_plan(
        plan,
        canonical_ids=CANONICAL,
        resolver=RESOLVER,
        dose_rules={"lxp:1:dosing-adult:0": _rule()},
    )
    paths = {i["path"] for i in issues if i["code"] == "unsafe_interaction_summary"}
    assert "problems[0].drugOptions[0]" in paths
    assert "problems[0].safetySummary" in paths
    assert "globalWarnings" in paths


def test_gfr_unit_basis_is_not_collapsed():
    rule = _rule(
        renalBands=[
            {"minGfr": 30, "maxGfr": 50, "gfrUnit": "mL/min", "dose": "1 g every 12 hours"},
        ],
        source={
            "source": "lexicomp",
            "sourceDocId": 1,
            "quote": (
                "Ceftriaxone 2 g intravenously once daily is recommended for adult bacterial "
                "sepsis therapy. For CrCl 30 to 50 mL/min: 1 g every 12 hours. Maximum dose 4 g/day."
            ),
        },
    )
    rules = {"lxp:1:dosing-adult:0": rule}
    crcl = _option(
        dose={
            "amount": 1,
            "unit": "g",
            "route": "intravenous",
            "frequency": "every 12 hours",
            "bandText": "1 g every 12 hours",
        },
        gfr={"value": 40, "basis": "crcl"},
    )
    assert _verify_option(crcl, dose_rules=rules) == []
    egfr = _option(
        dose={
            "amount": 1,
            "unit": "g",
            "route": "intravenous",
            "frequency": "every 12 hours",
            "bandText": "1 g every 12 hours",
        },
        gfr={"value": 40, "basis": "egfr"},
    )
    assert "gfr_unit_mismatch" in _codes(_verify_option(egfr, dose_rules=rules))

    # Collapsed/non-canonical unit strings are rejected outright.
    collapsed = _rule(renalBands=[{"minGfr": 30, "gfrUnit": "mL/min/1.73m2", "dose": "1 g"}])
    assert "rule_gfr_unit" in _codes(plan_verifier.verify_dose_rule(collapsed))
    # A band unit of mL/min/1.73 m² never satisfies an eGFR basis of crcl.
    egfr_band = _rule(
        renalBands=[{"minGfr": 30, "gfrUnit": "mL/min/1.73 m²", "dose": "1 g"}],
        source={"quote": "Ceftriaxone 2 g intravenously once daily. eGFR 30 mL/min/1.73 m²: 1 g."},
    )
    crcl_on_egfr_band = _option(
        dose={"amount": 1, "unit": "g", "route": "intravenous", "frequency": "once daily"},
        gfr={"value": 40, "basis": "crcl"},
    )
    assert "gfr_unit_mismatch" in _codes(
        _verify_option(crcl_on_egfr_band, dose_rules={"lxp:1:dosing-adult:0": egfr_band})
    )
