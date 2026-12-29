"""DB-free tests for the drug knowledge facade (DDI, dosing view, hybrid search)."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from app.rag import drug_knowledge


class _Cursor:
    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = docs

    async def to_list(self, length: int | None = None) -> list[dict[str, Any]]:
        if length is None:
            return list(self._docs)
        return list(self._docs[:length])


class _Coll:
    def __init__(self, docs: list[dict[str, Any]] | None = None) -> None:
        self.docs = [dict(d) for d in docs or []]
        self.pipelines: list[list[dict[str, Any]]] = []
        self.aggregate_results: list[list[dict[str, Any]]] = []

    @staticmethod
    def _match(doc: dict[str, Any], filt: dict[str, Any]) -> bool:
        for key, cond in (filt or {}).items():
            if key == "$or":
                if not any(_Coll._match(doc, sub) for sub in cond):
                    return False
                continue
            value = doc.get(key)
            if isinstance(cond, dict):
                if "$in" in cond:
                    if value not in cond["$in"]:
                        return False
                elif "$exists" in cond:
                    if bool(cond["$exists"]) != (key in doc):
                        return False
                elif "$ne" in cond:
                    if value == cond["$ne"]:
                        return False
                else:
                    return False
            elif value != cond:
                return False
        return True

    def find(self, filt: dict[str, Any] | None = None, *args: Any, **kwargs: Any) -> _Cursor:
        docs = [d for d in self.docs if self._match(d, filt or {})]
        sort = kwargs.get("sort")
        if sort:
            spec = [(sort, 1)] if isinstance(sort, str) else list(sort)
            for field, direction in reversed(spec):
                docs.sort(key=lambda d: d.get(field) or 0, reverse=int(direction) < 0)
        return _Cursor(docs)

    async def find_one(
        self, filt: dict[str, Any] | None = None, *args: Any, **kwargs: Any
    ) -> dict[str, Any] | None:
        docs = [d for d in self.docs if self._match(d, filt or {})]
        sort = kwargs.get("sort")
        if sort:
            spec = [(sort, 1)] if isinstance(sort, str) else list(sort)
            for field, direction in reversed(spec):
                docs.sort(key=lambda d: d.get(field) or 0, reverse=int(direction) < 0)
        return docs[0] if docs else None

    def aggregate(self, pipeline: list[dict[str, Any]]) -> _Cursor:
        self.pipelines.append(pipeline)
        results = self.aggregate_results.pop(0) if self.aggregate_results else []
        return _Cursor(results)


class _DB:
    def __init__(self, **collections: list[dict[str, Any]]) -> None:
        self._collections = {name: _Coll(docs) for name, docs in collections.items()}

    def __getattr__(self, name: str) -> _Coll:
        if name.startswith("_"):
            raise AttributeError(name)
        return self._collections.setdefault(name, _Coll())


def _entity(drug_id: str, name: str, synonyms: list[str] | None = None) -> dict[str, Any]:
    return {
        "drugId": drug_id,
        "canonicalName": name,
        "normalizedName": name.lower(),
        "synonyms": synonyms or [],
        "identifiers": {},
    }


def _interaction(obj: str, pre: str, *, severity: str = "Major", risk: int = 3) -> dict[str, Any]:
    return {
        "interactionId": f"ddi:{obj}:{pre}",
        "objectDrugId": obj,
        "precipitantDrugId": pre,
        "severityLabel": severity,
        "riskRaw": risk,
        "summary": "summary text",
        "management": "management text",
    }


def test_ddi_empty_active_medications_is_blocked_not_negative() -> None:
    db = _DB()
    result = asyncio.run(
        drug_knowledge.check_drug_interactions(db, ["drug:warfarin"], [])
    )
    assert result["status"] == "blocked_missing_medications"
    assert result["pairs"] == []
    assert any("blocked" in w.lower() for w in result["warnings"])


def test_ddi_found_pair_and_unknown_pair_never_safe() -> None:
    db = _DB(
        drug_entities=[
            _entity("drug:warfarin", "warfarin"),
            _entity("drug:clopidogrel", "clopidogrel"),
            _entity("drug:amiodarone", "amiodarone"),
        ],
        drug_interactions=[_interaction("drug:warfarin", "drug:clopidogrel", risk=3)],
        drug_section_chunks=[],
    )
    result = asyncio.run(
        drug_knowledge.check_drug_interactions(
            db,
            ["drug:warfarin"],
            ["drug:clopidogrel", "drug:amiodarone"],
        )
    )
    assert result["status"] == "ok"
    pairs = {p["pairKey"]: p for p in result["pairs"]}
    found = pairs["drug:clopidogrel|drug:warfarin"]
    assert found["status"] == "found_ddi"
    assert found["records"][0]["severityLabel"] == "Major"
    gap = pairs["drug:amiodarone|drug:warfarin"]
    assert gap["status"] == "unknown_not_found"
    assert gap["records"] == []
    assert gap["foundIn"] == []
    assert "drug:amiodarone|drug:warfarin" in result["unknownPairs"]
    assert any("NOT that the combination is safe" in w for w in result["warnings"])


def test_ddi_lxp_cross_check_only_matches_partner_mention() -> None:
    db = _DB(
        drug_entities=[
            _entity("drug:warfarin", "warfarin"),
            _entity("drug:simvastatin", "simvastatin"),
            _entity("drug:clarithromycin", "clarithromycin", synonyms=["klacid"]),
        ],
        drug_interactions=[],
        drug_section_chunks=[
            {
                "drugId": "drug:simvastatin",
                "source": "lexicomp",
                "sectionLabel": "Drug Interactions: Increased Effect/Toxicity",
                "text": "Clarithromycin may increase simvastatin exposure.",
                "population": "adult",
                "evidenceClass": "drug_label",
                "reviewStatus": "unreviewed",
            },
            {
                "drugId": "drug:warfarin",
                "source": "lexicomp",
                "sectionLabel": "Drug Interactions: Increased Effect/Toxicity",
                "text": "Aspirin may increase bleeding risk with warfarin.",
                "population": "adult",
                "evidenceClass": "drug_label",
                "reviewStatus": "unreviewed",
            },
        ],
    )
    result = asyncio.run(
        drug_knowledge.check_drug_interactions(
            db,
            ["drug:simvastatin"],
            ["drug:clarithromycin"],
        )
    )
    pair = result["pairs"][0]
    assert pair["status"] == "found_lxp_only"
    assert pair["foundIn"] == ["lxp"]
    assert len(pair["lxpEvidence"]) == 1
    assert "clarithromycin" in pair["lxpEvidence"][0]["text"].lower()

    # warfarin + clarithromycin: warfarin's LXP section mentions aspirin only -> unknown
    result2 = asyncio.run(
        drug_knowledge.check_drug_interactions(
            db, ["drug:warfarin"], ["drug:clarithromycin"]
        )
    )
    assert result2["pairs"][0]["status"] == "unknown_not_found"
    assert result2["pairs"][0]["lxpEvidence"] == []


def test_dosing_profile_unknown_renal_and_unreviewed_rules() -> None:
    db = _DB(
        drug_entities=[_entity("drug:amoxicillin", "amoxicillin")],
        drug_monographs=[
            {"drugId": "drug:amoxicillin", "source": "lexicomp", "population": "adult"}
        ],
        drug_section_chunks=[
            {
                "drugId": "drug:amoxicillin",
                "source": "lexicomp",
                "sectionLabel": "Dosing: Adult",
                "text": "500 mg every 8 hours",
                "population": "adult",
                "evidenceClass": "drug_label",
            },
            {
                "drugId": "drug:amoxicillin",
                "source": "lexicomp",
                "sectionLabel": "Contraindications",
                "text": "hypersensitivity to penicillins",
                "population": "adult",
                "evidenceClass": "drug_label",
            },
        ],
        drug_dose_rules=[
            {"drugId": "drug:amoxicillin", "ruleId": "r1", "route": "oral", "review": {"status": "unreviewed"}},
            {"drugId": "drug:amoxicillin", "ruleId": "r2", "route": "oral", "review": {"status": "pharmacist_approved"}},
            {"drugId": "drug:amoxicillin", "ruleId": "r3", "route": "intravenous", "review": {"status": "pharmacist_approved"}},
        ],
    )
    profile = asyncio.run(
        drug_knowledge.get_drug_profile_and_dosing(
            db, "drug:amoxicillin", population="adult", route="oral"
        )
    )
    assert profile["gfr"]["renal_function_unknown"] is True
    assert [r["ruleId"] for r in profile["approvedDoseRules"]] == ["r2"]
    assert len(profile["doseRules"]) == 3
    assert any("Unreviewed dose rules" in w for w in profile["warnings"])
    assert any("Renal function unknown" in w for w in profile["warnings"])
    labels = [s["sectionLabel"] for s in profile["dosingSections"]]
    assert labels == ["Dosing: Adult"]
    assert profile["safetySections"][0]["sectionLabel"] == "Contraindications"

    with_renal = asyncio.run(
        drug_knowledge.get_drug_profile_and_dosing(
            db, "drug:amoxicillin", gfr_ml_min=45, gfr_basis="eGFR"
        )
    )
    assert with_renal["gfr"]["renal_function_unknown"] is False


def test_search_drug_sections_applies_filters_to_both_vector_and_text(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = SimpleNamespace(
        drug_section_vector_index_name="drug_sections_vector",
        drug_section_text_index_name="drug_sections_search",
        hybrid_search_enabled=True,
        weighted_rrf_weight=0.6,
        weighted_rrf_k=20,
    )
    monkeypatch.setattr(drug_knowledge, "get_settings", lambda: settings)
    db = _DB()
    vector_hit = {"_id": "a", "text": "vector hit", "drugId": "drug:warfarin"}
    text_hit = {"_id": "b", "text": "text hit", "drugId": "drug:warfarin"}
    db.drug_section_chunks.aggregate_results = [[vector_hit], [text_hit]]
    result = asyncio.run(
        drug_knowledge.search_drug_sections(
            db,
            "warfarin bleeding",
            drug_ids=["drug:warfarin"],
            sources=["lexicomp"],
            section_labels=["Warnings/Precautions: Comprehensive"],
            query_vector=[0.1, 0.2],
            top_k=5,
        )
    )
    assert result["count"] == 2
    assert {r["_id"] for r in result["results"]} == {"a", "b"}
    vector_pipeline, text_pipeline = db.drug_section_chunks.pipelines
    vector_filter = vector_pipeline[0]["$vectorSearch"]["filter"]
    assert vector_filter["drugId"] == {"$in": ["drug:warfarin"]}
    assert vector_filter["source"] == {"$in": ["lexicomp"]}
    assert vector_filter["sectionLabel"] == {"$in": ["Warnings/Precautions: Comprehensive"]}
    text_filter = text_pipeline[0]["$search"]["compound"]["filter"]
    assert {"in": {"path": "drugId", "value": ["drug:warfarin"]}} in text_filter
    assert {"in": {"path": "source", "value": ["lexicomp"]}} in text_filter
    assert {"in": {"path": "sectionLabel", "value": ["Warnings/Precautions: Comprehensive"]}} in text_filter
    assert result["errors"] == []


def test_search_drug_sections_falls_back_to_text_when_vector_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = SimpleNamespace(
        drug_section_vector_index_name="drug_sections_vector",
        drug_section_text_index_name="drug_sections_search",
        hybrid_search_enabled=True,
        weighted_rrf_weight=0.6,
        weighted_rrf_k=20,
    )
    monkeypatch.setattr(drug_knowledge, "get_settings", lambda: settings)
    db = _DB()

    class _BoomColl(_Coll):
        def aggregate(self, pipeline: list[dict[str, Any]]) -> _Cursor:
            if "$vectorSearch" in pipeline[0]:
                raise RuntimeError("vector index missing")
            return super().aggregate(pipeline)

    db._collections["drug_section_chunks"] = _BoomColl([])
    db.drug_section_chunks.aggregate_results = [[{"_id": "b", "text": "text hit"}]]
    result = asyncio.run(
        drug_knowledge.search_drug_sections(db, "warfarin", query_vector=[0.1], top_k=3)
    )
    assert result["count"] == 1
    assert result["errors"] and "vector index missing" in result["errors"][0]


def test_local_products_and_checklist_contracts() -> None:
    db = _DB(
        drug_products=[
            {"productId": "gbx:1", "name": "Concor 5 mg", "canonicalDrugId": "drug:bisoprolol", "price": 30.0, "currency": "EGP"}
        ],
        disease_plans=[
            {"conditionId": "cco:1", "name": "Community-acquired pneumonia", "aliases": ["CAP"], "icd10": ["J18"], "use": "plan-checklist-only"},
            {"conditionId": "cco:2", "name": "Asthma", "aliases": [], "icd10": ["J45"], "use": "plan-checklist-only"},
        ],
    )
    products = asyncio.run(drug_knowledge.lookup_local_products(db, "drug:bisoprolol"))
    assert products["count"] == 1
    assert products["products"][0]["priceNote"] == "catalog snapshot, not a quote"
    assert any("never a dosing source" in w for w in products["warnings"])

    checklist = asyncio.run(drug_knowledge.get_disease_plan_checklist(db, "pneumonia"))
    assert checklist["count"] == 1
    assert checklist["plans"][0]["conditionId"] == "cco:1"
    assert checklist["use"] == "plan-checklist-only"
    assert any("not guideline evidence" in w for w in checklist["warnings"])
    assert asyncio.run(drug_knowledge.get_disease_plan_checklist(db, "J18"))["count"] == 1


def test_weighted_rrf_prefers_weighted_list() -> None:
    fused = drug_knowledge.weighted_rrf(
        [{"_id": "a"}, {"_id": "b"}],
        [{"_id": "b"}, {"_id": "c"}],
        weight=0.6,
        k=20,
    )
    assert [d["_id"] for d in fused][0] in {"a", "b"}
    scores = {d["_id"]: d["rrfScore"] for d in fused}
    assert scores["a"] > scores["c"]
    origins = {d["_id"]: d["origins"] for d in fused}
    assert origins["b"] == ["vector", "text"]
