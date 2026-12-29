"""Read/write access to the SEPARATE drug knowledge database (clinical_drugs).

Nothing in this module ever touches ``clinical_rag.chunks`` or its Atlas indexes.
All functions accept an explicit database handle so unit tests can pass the
in-memory fakes used by the rest of the suite (DB-free tests).
"""
from __future__ import annotations

import re
from typing import Any

from app.core.config import get_settings
from app.db.mongo import get_client

COLLECTIONS = (
    "drug_entities",
    "drug_products",
    "drug_monographs",
    "drug_section_chunks",
    "drug_dose_rules",
    "drug_interactions",
    "disease_plans",
    "drug_calculators_meta",
    "drug_ingest_manifest",
)


def get_drug_db() -> Any:
    """Return the drug database handle on the shared Mongo client."""
    return get_client()[get_settings().drug_db_name]


def normalize_name(name: str) -> str:
    return " ".join(str(name or "").strip().lower().split())


async def find_entity(db: Any, name: str) -> dict[str, Any] | None:
    normalized = normalize_name(name)
    entity = await db.drug_entities.find_one({"normalizedName": normalized})
    if entity:
        return entity
    return await db.drug_entities.find_one({"synonymsNormalized": normalized})


async def entities_by_ids(db: Any, drug_ids: list[str]) -> list[dict[str, Any]]:
    return await db.drug_entities.find({"drugId": {"$in": list(drug_ids)}}).to_list(
        length=max(1, len(drug_ids))
    )


async def all_entities(db: Any, limit: int = 20000) -> list[dict[str, Any]]:
    return await db.drug_entities.find({}).to_list(length=limit)


async def monographs_for(
    db: Any,
    drug_id: str,
    *,
    sources: list[str] | None = None,
) -> list[dict[str, Any]]:
    query: dict[str, Any] = {"drugId": drug_id}
    if sources:
        query["source"] = {"$in": list(sources)}
    return await db.drug_monographs.find(query).to_list(length=20)


async def sections_for(
    db: Any,
    drug_id: str,
    labels: list[str],
    *,
    sources: list[str] | None = None,
) -> list[dict[str, Any]]:
    query: dict[str, Any] = {"drugId": drug_id, "sectionLabel": {"$in": list(labels)}}
    if sources:
        query["source"] = {"$in": list(sources)}
    return await db.drug_section_chunks.find(query).to_list(length=200)


async def interactions_between(
    db: Any, drug_ids: list[str]
) -> list[dict[str, Any]]:
    """Symmetric pair query over canonical drug ids."""
    ids = list(dict.fromkeys(drug_ids))
    if len(ids) < 2:
        return []
    query = {
        "$or": [
            {"objectDrugId": {"$in": ids}, "precipitantDrugId": {"$in": ids}},
        ]
    }
    return await db.drug_interactions.find(query).to_list(length=500)


async def interactions_for(db: Any, drug_id: str) -> list[dict[str, Any]]:
    query = {"$or": [{"objectDrugId": drug_id}, {"precipitantDrugId": drug_id}]}
    return await db.drug_interactions.find(query).to_list(length=500)


async def products_for(db: Any, drug_id: str, limit: int = 50) -> list[dict[str, Any]]:
    return await db.drug_products.find({"canonicalDrugId": drug_id}).to_list(length=limit)


async def dose_rules_for(
    db: Any,
    drug_id: str,
    *,
    approved_only: bool = False,
) -> list[dict[str, Any]]:
    query: dict[str, Any] = {"drugId": drug_id}
    if approved_only:
        query["review.status"] = "pharmacist_approved"
    return await db.drug_dose_rules.find(query).to_list(length=200)


async def list_dose_rules(
    db: Any,
    *,
    drug_id: str | None = None,
    status: str | None = None,
    limit: int = 100,
    skip: int = 0,
) -> list[dict[str, Any]]:
    """Paginated dose-rule listing for the pharmacist review queue."""
    query: dict[str, Any] = {}
    if drug_id:
        query["drugId"] = drug_id
    if status:
        query["review.status"] = status
    cursor = (
        db.drug_dose_rules.find(query)
        .sort([("drugId", 1), ("ruleId", 1)])
        .skip(max(0, int(skip)))
        .limit(max(1, min(int(limit), 500)))
    )
    return await cursor.to_list(length=max(1, min(int(limit), 500)))


async def count_dose_rules(
    db: Any, *, drug_id: str | None = None, status: str | None = None
) -> int:
    query: dict[str, Any] = {}
    if drug_id:
        query["drugId"] = drug_id
    if status:
        query["review.status"] = status
    return await db.drug_dose_rules.count_documents(query)


async def dose_rule_by_id(db: Any, rule_id: str) -> dict[str, Any] | None:
    return await db.drug_dose_rules.find_one({"ruleId": rule_id})


async def review_dose_rule(
    db: Any,
    rule_id: str,
    *,
    expected_status: str,
    review: dict[str, Any],
    updated_at: Any = None,
) -> int:
    """Compare-and-set the review block; returns the modified count."""
    update: dict[str, Any] = {"$set": {"review": review}}
    if updated_at is not None:
        update["$set"]["updatedAt"] = updated_at
    result = await db.drug_dose_rules.update_one(
        {"ruleId": rule_id, "review.status": expected_status}, update
    )
    return int(getattr(result, "modified_count", 0) or 0)


async def disease_plans_matching(db: Any, query_text: str, limit: int = 5) -> list[dict[str, Any]]:
    """Deterministic substring match on condition names/ICD codes (no LLM)."""
    needle = normalize_name(query_text)
    if not needle:
        return []
    plans = await db.disease_plans.find({}).to_list(length=2000)
    needle_tokens = set(re.findall(r"[a-z]{3,}", needle))
    scored: list[tuple[int, dict[str, Any]]] = []
    for plan in plans:
        haystacks = [normalize_name(plan.get("name") or "")]
        haystacks += [normalize_name(alias) for alias in plan.get("aliases") or []]
        haystacks += [str(code).lower() for code in plan.get("icd10") or []]
        score = 0
        for hay in haystacks:
            if not hay:
                continue
            if hay == needle:
                score = max(score, 3)
            elif needle in hay or (len(hay) >= 4 and hay in needle):
                score = max(score, 2)
            else:
                hay_tokens = set(re.findall(r"[a-z]{3,}", hay)) - {
                    "the",
                    "and",
                    "with",
                    "for",
                    "of",
                }
                if hay_tokens and hay_tokens <= needle_tokens:
                    score = max(score, 2)
                elif all(token in hay for token in needle.split()):
                    score = max(score, 1)
        if score:
            scored.append((score, plan))
    scored.sort(key=lambda item: (-item[0], str(item[1].get("name") or "")))
    return [plan for _, plan in scored[:limit]]


async def calculators_inventory(db: Any, limit: int = 500) -> list[dict[str, Any]]:
    return await db.drug_calculators_meta.find({}).to_list(length=limit)


async def manifest(db: Any) -> dict[str, Any] | None:
    return await db.drug_ingest_manifest.find_one({"_id": "manifest"})


async def collection_counts(db: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for name in COLLECTIONS:
        try:
            counts[name] = await db[name].count_documents({})
        except Exception:
            counts[name] = 0
    return counts
