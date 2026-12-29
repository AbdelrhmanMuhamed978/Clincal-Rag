"""DB-free tests for the deterministic drug plane (router + typed evidence)."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from app.rag import drug_plane
from app.rag import drugs as drug_vocab
from tests.test_drug_knowledge import _DB


def _db() -> _DB:
    return _DB(
        drug_entities=[
            {
                "drugId": "drug:warfarin",
                "canonicalName": "warfarin",
                "normalizedName": "warfarin",
                "synonyms": ["coumadin"],
                "identifiers": {},
            },
            {
                "drugId": "drug:amiodarone",
                "canonicalName": "amiodarone",
                "normalizedName": "amiodarone",
                "synonyms": [],
                "identifiers": {},
            },
        ],
        drug_monographs=[
            {"drugId": "drug:warfarin", "source": "lexicomp", "population": "adult", "sourceDocId": 1}
        ],
        drug_section_chunks=[
            {
                "drugId": "drug:warfarin",
                "source": "lexicomp",
                "sourceDocId": 1,
                "sectionLabel": "Dosing: Adult",
                "population": "adult",
                "evidenceClass": "drug_label",
                "reviewStatus": "unreviewed",
                "snapshotDate": "2026-12-29",
                "text": "Warfarin 5 mg orally once daily; adjust by INR.",
                "chunkIndex": 0,
            }
        ],
        drug_interactions=[],
        drug_dose_rules=[],
        drug_products=[
            {
                "productId": "gbx:1",
                "name": "Coumadin 5 mg",
                "canonicalDrugId": "drug:warfarin",
                "price": 30.0,
                "currency": "EGP",
                "snapshotDate": "2026-12-29",
            }
        ],
        disease_plans=[
            {"conditionId": "cco:9", "name": "Atrial fibrillation", "aliases": ["AF"], "icd10": ["I48"], "use": "plan-checklist-only"}
        ],
    )


def _settings(**overrides: Any) -> SimpleNamespace:
    base = dict(
        drug_kb_enabled=True,
        drug_kb_allow_external_llm=False,
        inference_mode="hybrid",
        hybrid_search_enabled=True,
        drug_section_vector_index_name="drug_sections_vector",
        drug_section_text_index_name="drug_sections_search",
        weighted_rrf_weight=0.6,
        weighted_rrf_k=20,
        embedding_profile="qwen3_embedding_0_6b",
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_build_subqueries_routes_and_calculators() -> None:
    resolver = drug_vocab.default_resolver()
    facts = {
        "values": {"age": 68.0, "sex": "M", "weight_kg": 70.0, "creatinine": 1.2},
        "active_medications": [{"generic": "warfarin"}],
    }
    subs = drug_plane.build_subqueries(
        "Atrial fibrillation anticoagulation",
        ["warfarin dosing in atrial fibrillation"],
        facts=facts,
        resolver=resolver,
    )
    routes = [s["route"] for s in subs]
    assert routes[0] == "guideline_rag"
    assert "drug_section_rag" in routes
    assert "drug_dosing" in routes
    assert "ddi_check" in routes
    assert "local_product" in routes
    assert "checklist" in routes
    assert "calculator" in routes
    assert all(route in drug_plane.ROUTE_TAGS for route in routes)
    dosing = next(s for s in subs if s["route"] == "drug_dosing")
    assert dosing["params"]["drugIds"] == ["drug:warfarin"]
    ddi = next(s for s in subs if s["route"] == "ddi_check")
    assert ddi["params"]["candidateIds"] == ["drug:warfarin"]
    assert ddi["params"]["activeMedIds"] == ["drug:warfarin"]
    calc = next(s for s in subs if s["route"] == "calculator")
    assert calc["params"]["calculator"] == "cockcroft_gault_crcl"

    # No drug names, no facts: only guideline + section + checklist routes.
    plain = drug_plane.build_subqueries("Septic shock", ["vasopressors in septic shock"], resolver=resolver)
    plain_routes = [s["route"] for s in plain]
    assert plain_routes == ["guideline_rag", "drug_section_rag", "checklist"]


def test_run_plan_disabled_returns_empty_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(drug_plane, "drug_kb_enabled", lambda: False)
    result = asyncio.run(drug_plane.run_plan(_db(), None, [{"title": "x", "queries": ["y"]}]))
    assert result["enabled"] is False
    assert result["drugSectionEvidence"] == []
    assert result["drugSafetyChecks"] == []
    assert result["drugContext"] is None


def test_run_plan_enabled_builds_typed_fields_and_gated_context(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(drug_plane, "drug_kb_enabled", lambda: True)
    monkeypatch.setattr(drug_plane, "get_settings", lambda: _settings())
    monkeypatch.setattr(drug_plane.drug_generation, "get_settings", lambda: _settings())
    db = _db()
    db.drug_section_chunks.aggregate_results = [
        [
            {
                "_id": "chunk-1",
                "drugId": "drug:warfarin",
                "canonicalName": "warfarin",
                "source": "lexicomp",
                "sourceDocId": 1,
                "sectionLabel": "Dosing: Adult",
                "population": "adult",
                "evidenceClass": "drug_label",
                "reviewStatus": "unreviewed",
                "snapshotDate": "2026-12-29",
                "text": "Warfarin 5 mg orally once daily; adjust by INR.",
                "rrfScore": 0.03,
            }
        ],
        [],
    ]
    facts = {
        "values": {"age": 68.0, "sex": "M", "weight_kg": 70.0, "creatinine": 1.2},
        "active_medications": [{"generic": "amiodarone"}],
    }
    result = asyncio.run(
        drug_plane.run_plan(
            db,
            None,
            [{"title": "Atrial fibrillation anticoagulation", "queries": ["warfarin dosing"]}],
            facts=facts,
        )
    )
    assert result["enabled"] is True
    assert result["drugSectionEvidence"], result["errors"]
    hit = result["drugSectionEvidence"][0]
    assert hit["drugId"] == "drug:warfarin"
    assert hit["evidenceClass"] == "drug_label"
    assert result["drugSafetyChecks"], "DDI screen must be present"
    screen = result["drugSafetyChecks"][0]
    assert screen["status"] == "ok"
    assert screen["unknownPairs"] == ["drug:amiodarone|drug:warfarin"]
    assert result["checklistItems"][0]["conditionId"] == "cco:9"
    assert result["calculatorResults"][0]["calculator"] == "cockcroft_gault_crcl"
    assert result["calculatorResults"][0]["status"] == "ok"
    assert result["localProducts"]
    context = result["drugContext"]
    assert context is not None
    assert context["proprietaryTextIncluded"] is False
    assert "Warfarin 5 mg orally once daily" not in context["promptText"]
    labels = {block["label"] for block in context["blocks"]}
    assert "[DRUG LABEL — UNREVIEWED/APPROVED]" in labels
    assert "[DDI SCREEN — DDI/LXP/UNKNOWN]" in labels
    assert "[5MCC CHECKLIST — NOT GUIDELINE]" in labels
    assert "unknown" in context["promptText"].lower()
    # Errors list is empty for the happy path.
    assert result["errors"] == []


def test_run_plan_unknown_route_is_reported_not_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(drug_plane, "drug_kb_enabled", lambda: True)
    monkeypatch.setattr(drug_plane, "get_settings", lambda: _settings())
    db = _db()
    result = asyncio.run(
        drug_plane.run_plan(
            db,
            None,
            [{"title": "x", "queries": []}],
            subqueries_by_problem=[[{"query": "q", "route": "calculator", "params": {"calculator": "nope", "inputs": {}}}]],
        )
    )
    assert result["calculatorResults"][0]["status"] == "invalid"


def test_run_subquery_unknown_route_returns_error() -> None:
    out = asyncio.run(drug_plane.run_subquery(_db(), None, {"query": "q", "route": "not_a_route"}))
    assert "unknown route" in out["error"]


def test_guideline_evidence_flattens_verified_items() -> None:
    problems = [
        {
            "title": "Septic shock",
            "items": [
                {
                    "recommendation": "Norepinephrine first-line",
                    "quote": "Norepinephrine is first-line",
                    "citation": {"id": "C1", "label": "SSC 2026 (FINAL)", "section": "Shock", "page": "3", "draft": False},
                }
            ],
        }
    ]
    evidence = drug_plane.guideline_evidence(problems)
    assert evidence == [
        {
            "problem": "Septic shock",
            "recommendation": "Norepinephrine first-line",
            "quote": "Norepinephrine is first-line",
            "citation": "C1",
            "label": "SSC 2026 (FINAL)",
            "section": "Shock",
            "page": "3",
            "draft": False,
        }
    ]


def test_preview_retrieval_routes_subqueries_without_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services import analysis as analysis_service

    class _FakeRetriever:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.calls: list[str] = []

        async def retrieve(self, query: str) -> dict[str, Any]:
            self.calls.append(query)
            return {
                "chunks": [
                    {
                        "chunk_id": "c1",
                        "document_id": "d1",
                        "society": "SSC",
                        "year": "2026",
                        "status": "final",
                        "section": "Shock",
                        "page": "3",
                        "strength": "strong",
                        "text": f"{query} answer",
                        "rerank_score": 0.04,
                        "table": False,
                        "unit_type": "rec",
                        "evidence_eligible": True,
                    }
                ],
                "gateZone": "uncalibrated",
                "gateStatus": "reranker_disabled_uncalibrated",
            }

    monkeypatch.setattr(analysis_service, "AtlasRetriever", _FakeRetriever)
    monkeypatch.setattr(analysis_service, "get_inference_service", lambda: None)
    monkeypatch.setattr(analysis_service.drug_plane, "drug_kb_enabled", lambda: True)
    monkeypatch.setattr(analysis_service.drug_plane, "get_settings", lambda: _settings())
    monkeypatch.setattr(analysis_service.drug_plane.drug_generation, "get_settings", lambda: _settings())
    db = _db()
    db.drug_section_chunks.aggregate_results = [[], []]
    result = asyncio.run(
        analysis_service.preview_retrieval(
            db,
            workspace_id="ws-1",
            problems=[
                {
                    "title": "Atrial fibrillation anticoagulation",
                    "queries": ["warfarin dosing"],
                    "subQueries": [
                        {"query": "warfarin dosing", "route": "guideline_rag", "params": {}},
                        {"query": "Atrial fibrillation anticoagulation", "route": "drug_section_rag", "params": {"drugIds": ["drug:warfarin"]}},
                        {"query": "Atrial fibrillation anticoagulation", "route": "checklist", "params": {}},
                    ],
                }
            ],
        )
    )
    assert result["retrieval"]["llmCalls"] == 0
    assert result["drugKbEnabled"] is True
    problem = result["problems"][0]
    assert [q["query"] for q in problem["queries"]] == ["warfarin dosing"]
    assert problem["queries"][0]["gateStatus"] == "reranker_disabled_uncalibrated"
    drug_plane_out = problem["drugPlane"]
    assert drug_plane_out["checklistItems"][0]["conditionId"] == "cco:9"
    assert "drugSectionEvidence" in drug_plane_out
    assert "drugSafetyChecks" in drug_plane_out
    assert "calculatorResults" in drug_plane_out

    # If the client keeps ONLY a drug route, no guideline retrieval is performed.
    db2 = _db()
    db2.drug_section_chunks.aggregate_results = [[], []]
    result2 = asyncio.run(
        analysis_service.preview_retrieval(
            db2,
            workspace_id="ws-1",
            problems=[
                {
                    "title": "Atrial fibrillation anticoagulation",
                    "queries": ["warfarin dosing"],
                    "subQueries": [
                        {"query": "Atrial fibrillation anticoagulation", "route": "checklist", "params": {}},
                    ],
                }
            ],
        )
    )
    assert result2["problems"][0]["queries"] == []
    assert result2["problems"][0]["drugPlane"]["checklistItems"]
