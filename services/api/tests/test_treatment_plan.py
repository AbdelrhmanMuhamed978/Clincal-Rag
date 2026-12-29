"""DB-free tests for the deterministic treatment-plan orchestrator (Phase 3)."""
from __future__ import annotations

import pytest

from app.rag import drug_knowledge, treatment_plan
from tests.test_tenant_scoping import _FakeCollection, _FakeDB, _matches

CEF_QUOTE = (
    "Ceftriaxone 2 g intravenously once daily is recommended for community-acquired "
    "pneumonia. Maximum dose 4 g/day."
)
VANCO_QUOTE = (
    "Vancomycin 15 mg/kg intravenously every 12 hours is recommended for MRSA infection. "
    "Maximum 2000 mg per dose."
)
CEF = {
    "drugId": "drug:ceftriaxone",
    "canonicalName": "ceftriaxone",
    "normalizedName": "ceftriaxone",
    "synonyms": ["Rocephin"],
    "synonymsNormalized": ["rocephin"],
}
VANCO = {
    "drugId": "drug:vancomycin",
    "canonicalName": "vancomycin",
    "normalizedName": "vancomycin",
    "synonyms": [],
    "synonymsNormalized": [],
}
WARFARIN = {
    "drugId": "drug:warfarin",
    "canonicalName": "warfarin",
    "normalizedName": "warfarin",
    "synonyms": [],
    "synonymsNormalized": [],
}
ASPIRIN = {
    "drugId": "drug:aspirin",
    "canonicalName": "aspirin",
    "normalizedName": "aspirin",
    "synonyms": [],
    "synonymsNormalized": [],
}


class _InteractionsCollection(_FakeCollection):
    def _filtered(self, filt):
        if "$or" in filt:
            return [
                doc
                for doc in self.docs
                if any(_matches(doc, clause) for clause in filt["$or"])
            ]
        return super()._filtered(filt)


class _DrugDB(_FakeDB):
    def __init__(self, **collections):
        super().__init__(**collections)
        self._collections["drug_interactions"] = _InteractionsCollection(
            collections.get("drug_interactions", [])
        )


def _db(
    *,
    rules=None,
    interactions=None,
    disease_plans=None,
    sections=None,
    products=None,
):
    return _DrugDB(
        drug_entities=[CEF, VANCO, WARFARIN, ASPIRIN],
        drug_dose_rules=rules or [],
        drug_interactions=interactions or [],
        drug_section_chunks=sections or [],
        drug_products=products or [],
        disease_plans=disease_plans or [],
        drug_ingest_manifest=[
            {
                "_id": "manifest",
                "lxpVersion": {"sourceVersion": "lxp:1:1"},
                "snapshotDate": "2026-12-12",
            }
        ],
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
        "source": {"source": "lexicomp", "sourceDocId": 1, "quote": CEF_QUOTE},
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
        "renalBands": [],
        "source": {"source": "lexicomp", "sourceDocId": 9, "quote": VANCO_QUOTE},
        "review": {"status": "pharmacist_approved", "reviewer": "pharm-1"},
    }
    rule.update(overrides)
    return rule


def _facts(**overrides):
    base = {
        "values": {"age": 68, "sex": "M", "weight_kg": 70, "egfr": 80},
        "derived": {},
        "allergies": {
            "documented": True,
            "raw": "no known drug allergies",
            "list": [],
            "crossReactiveClasses": [],
        },
        "pregnancy": {
            "status": "not_pregnant",
            "pregnant": False,
            "lactating": False,
            "documented": True,
        },
        "hepatic": {
            "documented": True,
            "impairment": "none",
            "childPugh": None,
            "term": "no hepatic impairment",
        },
        "active_medications": [{"generic": "aspirin", "class": "antiplatelet"}],
        "missing": [],
        "warnings": [],
    }
    base.update(overrides)
    return base


def _problem(title="Community-acquired pneumonia", text=None, items=None, candidates=None):
    quote = text or "Ceftriaxone 2 g intravenously once daily is recommended."
    return {
        "title": title,
        "guidelineItems": items
        if items is not None
        else [
            {
                "recommendation": quote,
                "quote": quote,
                "citation": {"id": "C1", "label": "cap-guideline.pdf"},
            }
        ],
        "candidateDrugs": candidates or [],
    }


@pytest.fixture(autouse=True)
def _clear_resolver_cache():
    drug_knowledge.reset_resolver_cache()
    yield
    drug_knowledge.reset_resolver_cache()


async def _build(db, *, facts=None, problems=None, case_text="", plan_id="plan:test"):
    return await treatment_plan.build_treatment_plan(
        case_text=case_text,
        facts=facts if facts is not None else _facts(),
        problems=problems if problems is not None else [_problem()],
        drug_db=db,
        plan_id=plan_id,
    )


@pytest.mark.asyncio
async def test_plan_is_draft_and_verifier_passes_on_valid_case():
    db = _db(
        rules=[_cef_rule()],
        sections=[
            {
                "drugId": "drug:ceftriaxone",
                "sectionLabel": "Contraindications",
                "text": "Ceftriaxone is contraindicated in patients with known cephalosporin hypersensitivity.",
                "source": "lexicomp",
                "sourceDocId": 1,
            }
        ],
        products=[
            {
                "productId": "gbx:1",
                "canonicalDrugId": "drug:ceftriaxone",
                "name": "Ceftriaxone 1 g vial",
                "form": "injection",
                "ingredientAmounts": [{"amount": 1, "unit": "g"}],
                "price": 50,
                "currency": "EGP",
            }
        ],
    )
    plan = await _build(db)
    assert plan["planId"] == "plan:test"
    assert plan["status"] == "draft_requires_review"
    assert plan["reviewRequired"] is True
    assert plan["verification"] == {"passed": True, "issues": []}
    problem = plan["problems"][0]
    assert problem["guidelineStatus"] == "covered"
    assert problem["guidelineEvidence"][0]["citation"] == "C1"
    option = problem["drugOptions"][0]
    assert option["drugId"] == "drug:ceftriaxone"
    assert option["role"] == "first-line"
    assert option["dose"]["amount"] == 2
    assert option["dose"]["unit"] == "g"
    assert option["dose"]["route"] == "intravenous"
    assert option["dose"]["frequency"] == "once daily"
    assert option["doseRuleId"] == "lxp:1:dosing-adult:0"
    assert option["doseRuleReview"] == "pharmacist_approved"
    assert option["safetyStatus"] == "warning"
    assert option["interactions"] == []
    assert option["interactionUnknowns"]  # aspirin pair not found -> reported, never "safe"
    assert option["citations"][0] == "C1"
    assert "drug:ceftriaxone" in option["citations"]
    assert "lxp:1:dosing-adult:0" in option["citations"]
    assert option["productOptions"][0]["name"] == "Ceftriaxone 1 g vial"
    assert plan["provenance"]["lxpVersion"] == {"sourceVersion": "lxp:1:1"}
    assert plan["renderedText"].startswith("TREATMENT PLAN DRAFT")


@pytest.mark.asyncio
async def test_guideline_not_covered_does_not_fill_with_drugs():
    db = _db(rules=[_cef_rule()])
    plan = await _build(db, problems=[_problem(items=[])])
    problem = plan["problems"][0]
    assert problem["guidelineStatus"] == "not_covered"
    assert problem["guidelineEvidence"] == []
    assert problem["drugOptions"] == []
    assert any("not covered by verified guideline evidence" in warning for warning in plan["globalWarnings"])
    assert plan["verification"]["passed"] is True


@pytest.mark.asyncio
async def test_penicillin_allergy_blocks_cephalosporin():
    db = _db(rules=[_cef_rule()])
    facts = _facts(
        allergies={
            "documented": True,
            "raw": "allergy to penicillin",
            "list": [
                {
                    "raw": "penicillin",
                    "normalized": "penicillin",
                    "drugClass": "penicillin",
                    "classes": ["penicillin", "cephalosporin", "carbapenem", "lactam_other"],
                    "crossReactiveGenerics": ["penicillin", "ceftriaxone", "amoxicillin"],
                }
            ],
            "crossReactiveClasses": ["penicillin", "cephalosporin"],
        }
    )
    plan = await _build(db, facts=facts)
    option = plan["problems"][0]["drugOptions"][0]
    assert option["safetyStatus"] == "blocked"
    assert any(reason["type"] == "allergy" for reason in option["safetyReasons"])
    # Blocked options stay in the plan (never dropped) and remain verifiable.
    assert plan["verification"]["passed"] is True


@pytest.mark.asyncio
async def test_missing_weight_blocks_weight_based_rule():
    db = _db(rules=[_vanco_rule()])
    facts = _facts(values={"age": 68, "sex": "M", "egfr": 80})
    problem = _problem(
        title="MRSA infection",
        text="Vancomycin 15 mg/kg intravenously every 12 hours is recommended.",
    )
    plan = await _build(db, facts=facts, problems=[problem])
    option = plan["problems"][0]["drugOptions"][0]
    assert option["drugId"] == "drug:vancomycin"
    assert option["dose"] is None
    assert option["doseReason"]["status"] == "weight_required"
    assert option["safetyStatus"] == "blocked"
    assert any(reason["type"] == "weight_missing" for reason in option["safetyReasons"])
    assert plan["verification"]["passed"] is True


@pytest.mark.asyncio
async def test_missing_renal_function_blocks_banded_rule():
    banded = _vanco_rule(
        renalBands=[
            {
                "minGfr": 30,
                "maxGfr": 50,
                "gfrUnit": "mL/min/1.73 m²",
                "dose": "15 mg/kg every 24 hours",
            }
        ],
        source={
            "source": "lexicomp",
            "sourceDocId": 9,
            "quote": (
                "Vancomycin 15 mg/kg intravenously every 12 hours is recommended for MRSA infection. "
                "For eGFR 30 to 50 mL/min/1.73 m² give 15 mg/kg every 24 hours. Maximum 2000 mg per dose."
            ),
        },
    )
    db = _db(rules=[banded])
    facts = _facts(values={"age": 68, "sex": "M", "weight_kg": 70})
    problem = _problem(
        title="MRSA infection",
        text="Vancomycin 15 mg/kg intravenously every 12 hours is recommended.",
    )
    plan = await _build(db, facts=facts, problems=[problem])
    option = plan["problems"][0]["drugOptions"][0]
    assert option["dose"] is None
    assert option["doseReason"]["status"] == "renal_function_required"
    assert option["safetyStatus"] == "blocked"
    assert any(reason["type"] == "renal_function_missing" for reason in option["safetyReasons"])
    assert plan["verification"]["passed"] is True

    # With a documented eGFR in the band the dose is calculated deterministically.
    ok_facts = _facts(values={"age": 68, "sex": "M", "weight_kg": 70, "egfr": 40})
    plan_ok = await _build(db, facts=ok_facts, problems=[problem])
    option_ok = plan_ok["problems"][0]["drugOptions"][0]
    assert option_ok["dose"]["amount"] == 1050
    assert option_ok["dose"]["frequency"] == "every 24 hours"
    assert option_ok["safetyStatus"] != "blocked"
    assert plan_ok["verification"]["passed"] is True


@pytest.mark.asyncio
async def test_major_interaction_blocks_candidate():
    ddi = [
        {
            "interactionId": "ddi:1",
            "objectDrugId": "drug:warfarin",
            "precipitantDrugId": "drug:ceftriaxone",
            "severityLabel": "Major",
            "riskRaw": 3,
            "summary": "Ceftriaxone may increase warfarin effect and bleeding risk.",
            "management": "Avoid concomitant use; monitor INR if unavoidable.",
            "source": "ddi2102.db/monograph",
        }
    ]
    db = _db(rules=[_cef_rule()], interactions=ddi)
    facts = _facts(active_medications=[{"generic": "warfarin"}])
    plan = await _build(db, facts=facts)
    option = plan["problems"][0]["drugOptions"][0]
    assert option["safetyStatus"] == "blocked"
    assert any(reason["type"] == "interaction_major" for reason in option["safetyReasons"])
    assert option["interactions"][0]["with"] == "drug:warfarin"
    assert option["interactions"][0]["severity"] == "Major"
    assert option["interactions"][0]["source"] == "ddi2102.db/monograph"
    assert plan["verification"]["passed"] is True


@pytest.mark.asyncio
async def test_5mcc_checklist_is_labelled_and_never_guideline():
    db = _db(
        rules=[_cef_rule()],
        disease_plans=[
            {
                "conditionId": "5356331",
                "name": "Community-acquired pneumonia checklist",
                "icd10": ["J18"],
                "aliases": [],
                "use": "plan-checklist-only",
            }
        ],
    )
    plan = await _build(db)
    problem = plan["problems"][0]
    assert problem["guidelineEvidence"][0]["citation"] == "C1"
    assert len(problem["planChecklist"]) == 1
    item = problem["planChecklist"][0]
    assert item["source"] == "5MCC"
    assert item["use"] == "checklist-only"
    assert item["citation"].startswith("cco:")
    assert plan["verification"]["passed"] is True


@pytest.mark.asyncio
async def test_unreviewed_rule_is_not_used_for_dosing():
    db = _db(rules=[_cef_rule(review={"status": "unreviewed"})])
    plan = await _build(db)
    option = plan["problems"][0]["drugOptions"][0]
    assert option["dose"] is None
    assert option["doseRuleId"] is None
    assert option["doseReason"]["status"] == "no_approved_rule"
    assert option["safetyStatus"] == "warning"
    assert any(
        reason["type"] == "dose_rule_not_available" for reason in option["safetyReasons"]
    )
    assert plan["verification"]["passed"] is True


@pytest.mark.asyncio
async def test_alternative_candidate_is_marked_and_ranked_after_guideline():
    db = _db(rules=[_cef_rule()])
    problem = _problem(candidates=["warfarin", "notarealdrug"])
    plan = await _build(db, problems=[problem])
    options = plan["problems"][0]["drugOptions"]
    assert [option["drugId"] for option in options] == ["drug:ceftriaxone", "drug:warfarin"]
    assert options[0]["role"] == "first-line"
    assert options[1]["role"] == "alternative"
    assert any(
        reason["type"] == "not_guideline_recommended" for reason in options[1]["safetyReasons"]
    )
    assert plan["verification"]["passed"] is True


@pytest.mark.asyncio
async def test_render_plan_text_is_deterministic():
    db = _db(rules=[_cef_rule()])
    first = await _build(db, plan_id="plan:same")
    second = await _build(db, plan_id="plan:same")
    assert first["renderedText"] == second["renderedText"]
    assert "REQUIRES CLINICIAN/PHARMACIST REVIEW" in first["renderedText"]
    assert "Ceftriaxone" in first["renderedText"] or "ceftriaxone" in first["renderedText"]


@pytest.mark.asyncio
async def test_no_drug_db_generates_no_options_and_warns():
    plan = await treatment_plan.build_treatment_plan(
        case_text="",
        facts=_facts(),
        problems=[_problem()],
        drug_db=None,
        plan_id="plan:nodb",
    )
    assert plan["problems"][0]["drugOptions"] == []
    assert any("unavailable" in warning for warning in plan["globalWarnings"])
    assert plan["status"] == "draft_requires_review"
    assert plan["verification"]["passed"] is True


@pytest.mark.asyncio
async def test_renal_mention_without_parsed_bands_is_never_cleared():
    quote = (
        "Ceftriaxone 2 g intravenously once daily is recommended for community-acquired "
        "pneumonia; adjust dose in renal impairment. Maximum dose 4 g/day."
    )
    rule = _cef_rule(source={"source": "lexicomp", "sourceDocId": 1, "quote": quote})
    db = _db(rules=[rule])

    # No documented renal function: blocked and no dose emitted.
    no_renal = _facts(values={"age": 68, "sex": "M", "weight_kg": 70})
    plan = await _build(db, facts=no_renal)
    option = plan["problems"][0]["drugOptions"][0]
    assert option["dose"] is None
    assert option["doseReason"]["status"] == "renal_bands_unparsed"
    assert option["safetyStatus"] == "blocked"
    reason = next(r for r in option["safetyReasons"] if r["type"] == "renal_bands_unparsed")
    assert reason["status"] == "blocked"
    assert "must be confirmed" in reason["detail"].lower()
    assert "never" in reason["detail"].lower()
    assert plan["verification"]["passed"] is True

    # Documented renal function: dose allowed but the option stays warning, never cleared.
    with_renal = _facts(values={"age": 68, "sex": "M", "weight_kg": 70, "egfr": 80})
    plan2 = await _build(db, facts=with_renal)
    option2 = plan2["problems"][0]["drugOptions"][0]
    assert option2["dose"]["amount"] == 2
    assert option2["safetyStatus"] == "warning"
    reason2 = next(r for r in option2["safetyReasons"] if r["type"] == "renal_bands_unparsed")
    assert reason2["status"] == "warning"
    assert plan2["verification"]["passed"] is True
