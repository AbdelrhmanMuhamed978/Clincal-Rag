from app.rag import facts

CASE = (
    "a 86 years old female patient admitted to the ER, hypotensive blood pressure 80/50, "
    "feverish 38.5 degree, dyspnea, cough, desaturated on room air ER vitals: temperature: 38.5, "
    "blood pressure: 80/50, spo2: 85 %, HR: 110, RR: 30 past medication history: on concor 2.5 mg, "
    "Targ 80, aspirin 75 mg once daily, plavix 75 mg once daily CT chest: consolidation right lower "
    "lobe pneumonia. labs: Hb: 9.5, TLC: 22,000, platelet: 25,000, srcr: 2.5, k: 3, mg: 1.6, albumin: 2.5"
)


def test_facts_extract_and_derive():
    result = facts.analyze_facts(CASE)
    values = result["values"]
    derived = result["derived"]
    assert values["sbp"] == 80.0
    assert values["dbp"] == 50.0
    assert values["platelets"] == 25.0
    assert values["wbc"] == 22.0
    assert derived["map"] == 60.0
    assert derived["qsofa"] == 2


def test_facts_flags_and_drugs():
    result = facts.analyze_facts(CASE)
    ids = {flag["id"] for flag in result["flags"]}
    assert {"hypotension", "fever", "hypoxemia", "thrombocytopenia_severe", "aki_possible"} <= ids
    generics = {med["generic"] for med in result["meds"]}
    assert {"bisoprolol", "aspirin", "clopidogrel", "valsartan"} <= generics
    assert result["med_flags"][0]["id"] == "acei_arb_hypotension"


def test_rules_can_be_passed_from_database_shape():
    rule = {
        "id": "test_rule",
        "title": "Test rule",
        "drug_classes": ["antiplatelet"],
        "applies_when": {"any": [{"field": "platelets", "op": "<", "value": 50}]},
        "level": "individual_review",
        "message": "Review antiplatelet therapy",
        "caveat": "test",
        "sources": [],
        "link_terms": "aspirin|clopidogrel",
    }
    result = facts.analyze_facts(CASE, [rule])
    assert [flag["id"] for flag in result["med_flags"]] == ["test_rule"]


def test_dosing_facts_extraction_and_reconciliation():
    case = (
        "68 year old man, weight 70 kg, height 175 cm, eGFR 35 mL/min/1.73m2, CKD stage 3b. "
        "Allergic to penicillin. On warfarin 5 mg once daily and amoxicillin 500 mg three times daily. "
        "Cirrhosis child-pugh B."
    )
    result = facts.analyze_facts(case)
    values = result["values"]
    assert values["weight_kg"] == 70.0 and values["height_cm"] == 175.0
    assert values["egfr"] == 35.0 and values["ckd_stage"] == "3b"
    assert result["derived"]["bmi"] == 22.9
    assert result["allergies"]["documented"] is True
    assert result["allergies"]["list"][0]["drugClass"] == "penicillin"
    assert "cephalosporin" in result["allergies"]["crossReactiveClasses"]
    assert result["hepatic"]["childPugh"] == "B" and result["hepatic"]["impairment"] == "moderate"
    meds = {m["generic"]: m for m in result["active_medications"]}
    assert meds["warfarin"]["doseText"] == "5 mg once daily"
    assert "amoxicillin" in meds
    assert "penicillin" not in meds  # allergy statement is not an active medication
    assert any("cross-reactive with active medication amoxicillin" in w for w in result["warnings"])
    assert result["missing"] == []
    assert {"ckd_stage", "egfr_reduced", "hepatic_impairment"} <= {f["id"] for f in result["flags"]}


def test_negative_hepatic_nkda_and_pregnancy_and_missing_fields():
    case = (
        "65 year old woman, no hepatic impairment, NKDA, not pregnant, weight 60 kg, "
        "creatinine 0.9, on aspirin 81 mg daily."
    )
    result = facts.analyze_facts(case)
    assert result["hepatic"]["documented"] is True
    assert result["hepatic"]["impairment"] == "none"
    assert result["allergies"]["documented"] is True and result["allergies"]["list"] == []
    assert result["pregnancy"]["status"] == "not_pregnant"
    assert [m["field"] for m in result["missing"]] == []
    assert "aspirin" in {m["generic"] for m in result["active_medications"]}
    assert "hepatic_impairment" not in {f["id"] for f in result["flags"]}

    sparse = facts.analyze_facts("32 year old woman with cough.")
    fields = {m["field"] for m in sparse["missing"]}
    assert {
        "weight",
        "renal_function",
        "allergy_history",
        "pregnancy_status",
        "hepatic_status",
        "active_medications",
    } <= fields


def test_reconcile_missing_warnings_and_snapshot():
    from app.rag import case_snapshot

    assert facts.reconcile_missing(
        ["creatinine", "weight", "potassium"], {"creatinine", "weight_kg"}
    ) == ["potassium"]
    assert facts.reconcile_warnings(
        ["creatinine not recorded", "anaemia noted"], {"creatinine"}
    ) == ["anaemia noted"]
    snap = case_snapshot.CaseSnapshot.model_validate(
        {
            "patients": [
                {
                    "label": "P",
                    "labs": {"creatinine": 1.2, "eGFR": 55},
                    "weightKg": 70,
                    "missing": ["creatinine", "weight", "opening pressure"],
                }
            ],
            "missing": ["creatinine", "CSF glucose"],
            "warnings": [
                "creatinine not recorded; renal dosing uncertain",
                "multiple patients possible",
            ],
        }
    )
    reconciled = case_snapshot.reconcile_snapshot(snap)
    assert reconciled.patients[0].missing == ["opening pressure"]
    assert reconciled.missing == ["CSF glucose"]
    assert reconciled.warnings == ["multiple patients possible"]


def test_creatinine_alone_does_not_imply_aki_and_egfr_stage_conflict_warns():
    result = facts.analyze_facts("70 year old man with creatinine 1.1, weight 80 kg.")
    # No AKI flag from an isolated creatinine below 1.5.
    assert "aki_possible" not in {f["id"] for f in result["flags"]}
    # Creatinine without eGFR: explicit warning that renal bands need eGFR.
    assert any("eGFR/CKD stage is not" in w for w in result["warnings"])
    conflict = facts.analyze_facts("70 year old man with eGFR 70 and CKD stage 5, weight 80 kg.")
    assert any("conflicts with eGFR" in w for w in conflict["warnings"])
    assert conflict["values"]["egfr"] == 70.0
