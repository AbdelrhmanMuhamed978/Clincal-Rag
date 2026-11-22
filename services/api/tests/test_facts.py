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
