"""Unified read-only drug knowledge facade (dual-plane retrieval, drug plane).

Every function is read-only and operates on the separate drug database. No
function writes to ``clinical_rag`` and no function calls an external LLM.
"Not found" is always reported as ``unknown_not_found`` — never as "safe".
"""
from __future__ import annotations

import datetime as dt
from typing import Any

from app.core.config import get_settings
from app.core.logging import get_logger
from app.rag import drugs as drug_vocab
from app.repositories import drugs as repo

log = get_logger(__name__)


def _jsonable(value: Any) -> Any:
    """Recursively convert BSON values (ObjectId, datetime) to JSON-safe values."""
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (dt.datetime, dt.date)):
        return value.isoformat()
    return str(value)

ADULT_DOSING_LABELS = [
    "Dosing: Adult",
    "Dosing: Renal Impairment: Adult",
    "Dosing: Hepatic Impairment: Adult",
]
PEDIATRIC_DOSING_LABELS = ["Dosing: Pediatric", "Dosing: Neonatal"]
SAFETY_LABELS = [
    "Contraindications",
    "ALERT: US Boxed Warning",
    "Warnings/Precautions: Comprehensive",
    "Monitoring Parameters",
    "Pregnancy Considerations",
    "Breast-Feeding Considerations",
    "Adverse Reactions",
]
LXP_INTERACTION_LABELS = [
    "Drug Interactions: Avoid Concomitant Use",
    "Drug Interactions: Increased Effect/Toxicity",
    "Drug Interactions: Decreased Effect",
]
DDI_SNAPSHOT_WARNING = (
    "Interaction snapshot is incomplete: unknown_not_found means no pair was found "
    "in the DDI table or in the LXP interaction sections of either drug, NOT that the "
    "combination is safe. Pairs missing from the DDI table (e.g. warfarin-amiodarone, "
    "warfarin-fluconazole, warfarin-ketoconazole) can still appear as found_lxp_only; "
    "e.g. warfarin-amoxicillin and apixaban-ketoconazole remain unknown_not_found."
)

_resolvers: dict[int, drug_vocab.EntityResolver] = {}


async def _resolver_for_db(db: Any | None) -> drug_vocab.EntityResolver:
    if db is None:
        return drug_vocab.default_resolver()
    key = id(db)
    if key not in _resolvers:
        entities = await repo.all_entities(db)
        if entities:
            _resolvers[key] = drug_vocab.EntityResolver(entities)
        else:
            _resolvers[key] = drug_vocab.default_resolver()
    return _resolvers[key]


def reset_resolver_cache() -> None:
    _resolvers.clear()


async def resolver_for_db(db: Any | None) -> drug_vocab.EntityResolver:
    """Public accessor for the cached entity resolver (static fallback if empty)."""
    return await _resolver_for_db(db)


async def resolve_drug_entities(raw_names: list[str], *, db: Any | None = None) -> dict[str, Any]:
    resolver = await _resolver_for_db(db)
    result = resolver.resolve_many(raw_names)
    result["source_class"] = "drug_entity_resolution"
    result["drugKbEnabled"] = bool(get_settings().drug_kb_enabled and db is not None)
    return result


def _section_view(chunk: dict[str, Any]) -> dict[str, Any]:
    return {
        "drugId": chunk.get("drugId"),
        "source": chunk.get("source"),
        "sourceDocId": chunk.get("sourceDocId"),
        "sectionLabel": chunk.get("sectionLabel"),
        "population": chunk.get("population"),
        "evidenceClass": chunk.get("evidenceClass"),
        "reviewStatus": chunk.get("reviewStatus", "unreviewed"),
        "text": chunk.get("text"),
        "charStart": chunk.get("charStart"),
        "charEnd": chunk.get("charEnd"),
        "snapshotDate": chunk.get("snapshotDate"),
    }


async def get_drug_profile_and_dosing(
    db: Any,
    drug_id: str,
    *,
    population: str | None = None,
    indication: str | None = None,
    route: str | None = None,
    gfr_ml_min: float | None = None,
    gfr_basis: str | None = None,
    on_dialysis: bool = False,
) -> dict[str, Any]:
    """Monograph + dosing view. Dose rules stay unreviewed until a pharmacist approves."""
    entities = await repo.entities_by_ids(db, [drug_id])
    entity = entities[0] if entities else None
    monographs = await repo.monographs_for(db, drug_id)
    labels = list(ADULT_DOSING_LABELS)
    if population and population.lower().startswith(("ped", "neo")):
        labels = PEDIATRIC_DOSING_LABELS + labels
    dosing_chunks = await repo.sections_for(db, drug_id, labels)
    safety_chunks = await repo.sections_for(db, drug_id, SAFETY_LABELS)
    rules = await repo.dose_rules_for(db, drug_id)
    approved_rules = [
        rule for rule in rules if (rule.get("review") or {}).get("status") == "pharmacist_approved"
    ]
    if route:
        route_lower = route.lower()
        approved_rules = [
            rule
            for rule in approved_rules
            if route_lower in str(rule.get("route") or "").lower()
        ]
    renal_unknown = gfr_ml_min is None
    return {
        "drugId": drug_id,
        "canonicalName": (entity or {}).get("canonicalName"),
        "identifiers": (entity or {}).get("identifiers") or {},
        "sources": sorted({str(m.get("source")) for m in monographs}),
        "populations": sorted({str(m.get("population")) for m in monographs}),
        "indication": indication,
        "route": route,
        "gfr": {
            "value": gfr_ml_min,
            "basis": gfr_basis,
            "unit": "mL/min",
            "onDialysis": bool(on_dialysis),
            # An isolated creatinine is never converted into an AKI diagnosis.
            "renal_function_unknown": renal_unknown,
        },
        "dosingSections": [_section_view(chunk) for chunk in dosing_chunks],
        "safetySections": [_section_view(chunk) for chunk in safety_chunks],
        "doseRules": _jsonable(rules),
        "approvedDoseRules": _jsonable(approved_rules),
        "reviewStatus": "pharmacist_approved" if approved_rules else "unreviewed",
        "warnings": [
            "Unreviewed dose rules are reference only; no calculated dose is emitted.",
            *(
                ["Renal function unknown: all renal bands returned, no band auto-selected."]
                if renal_unknown
                else []
            ),
        ],
        "source_class": "drug_label",
    }


def _pair_key(a: str, b: str) -> str:
    return "|".join(sorted([a, b]))


async def check_drug_interactions(
    db: Any,
    candidate_ids: list[str],
    active_med_ids: list[str],
) -> dict[str, Any]:
    """DDI pair table PLUS LXP interaction-section cross-check (symmetric)."""
    candidates = list(dict.fromkeys(candidate_ids or []))
    active = list(dict.fromkeys(active_med_ids or []))
    if not active:
        return {
            "status": "blocked_missing_medications",
            "pairs": [],
            "warnings": [
                "Active medication list is empty: interaction screening is blocked, not negative.",
                DDI_SNAPSHOT_WARNING,
            ],
            "source_class": "ddi_screen",
        }
    all_ids = list(dict.fromkeys(candidates + active))
    records = await repo.interactions_between(db, all_ids)
    pairs: dict[str, dict[str, Any]] = {}
    candidate_set = set(candidates)
    active_set = set(active)
    for candidate in candidates:
        for med in active:
            if candidate == med:
                continue
            key = _pair_key(candidate, med)
            pairs[key] = {
                "pairKey": key,
                "candidateDrugId": candidate,
                "activeDrugId": med,
                "status": "unknown_not_found",
                "foundIn": [],
                "records": [],
                "lxpEvidence": [],
            }
    for record in records:
        obj = str(record.get("objectDrugId"))
        pre = str(record.get("precipitantDrugId"))
        involved = {obj, pre}
        if not (involved & candidate_set) or not (involved & active_set):
            continue
        pair = pairs.get(_pair_key(obj, pre))
        if pair is None:
            continue
        pair["records"].append(_jsonable(record))
        if "ddi" not in pair["foundIn"]:
            pair["foundIn"].append("ddi")
    lxp_labels = LXP_INTERACTION_LABELS
    entities = await repo.entities_by_ids(db, all_ids)
    names_by_id: dict[str, list[str]] = {}
    for entity in entities:
        names = [str(entity.get("canonicalName") or "")]
        names += [str(s) for s in entity.get("synonyms") or []]
        names_by_id[str(entity.get("drugId"))] = [
            name.strip().lower() for name in names if name and name.strip()
        ]
    lxp_cache: dict[str, list[dict[str, Any]]] = {}

    async def lxp_chunks(drug_id: str) -> list[dict[str, Any]]:
        if drug_id not in lxp_cache:
            lxp_cache[drug_id] = await repo.sections_for(
                db, drug_id, lxp_labels, sources=["lexicomp"]
            )
        return lxp_cache[drug_id]

    for pair in pairs.values():
        candidate = pair["candidateDrugId"]
        active = pair["activeDrugId"]
        for owner, partner in ((candidate, active), (active, candidate)):
            partner_names = names_by_id.get(partner) or []
            for chunk in await lxp_chunks(owner):
                text = str(chunk.get("text") or "").lower()
                if partner_names and any(name in text for name in partner_names):
                    pair["lxpEvidence"].append(_section_view(chunk))
        if pair["lxpEvidence"] and "lxp" not in pair["foundIn"]:
            pair["foundIn"].append("lxp")
        if pair["records"] and pair["lxpEvidence"]:
            pair["status"] = "found_ddi_and_lxp"
        elif pair["records"]:
            pair["status"] = "found_ddi"
        elif pair["lxpEvidence"]:
            pair["status"] = "found_lxp_only"
        else:
            pair["status"] = "unknown_not_found"
    ordered = [pairs[key] for key in sorted(pairs)]
    unknown = [pair["pairKey"] for pair in ordered if pair["status"] == "unknown_not_found"]
    return {
        "status": "ok",
        "pairs": ordered,
        "unknownPairs": unknown,
        "warnings": [DDI_SNAPSHOT_WARNING] if unknown else [],
        "source_class": "ddi_screen",
    }


def weighted_rrf(
    vector_hits: list[dict[str, Any]],
    text_hits: list[dict[str, Any]],
    *,
    weight: float = 0.6,
    k: int = 20,
) -> list[dict[str, Any]]:
    """Fuse two ranked lists with weighted reciprocal rank fusion."""
    scores: dict[str, float] = {}
    docs: dict[str, dict[str, Any]] = {}

    def add(hits: list[dict[str, Any]], list_weight: float, origin: str) -> None:
        for rank, hit in enumerate(hits, start=1):
            key = str(hit.get("_id") or hit.get("chunkId") or hit.get("id"))
            if not key or key == "None":
                continue
            doc = docs.setdefault(key, dict(hit))
            scores[key] = scores.get(key, 0.0) + list_weight / (k + rank)
            origins = doc.setdefault("origins", [])
            if origin not in origins:
                origins.append(origin)

    add(vector_hits, weight, "vector")
    add(text_hits, 1.0 - weight, "text")
    ordered = sorted(scores, key=lambda key: (-scores[key], key))
    fused: list[dict[str, Any]] = []
    for key in ordered:
        doc = dict(docs[key])
        doc["rrfScore"] = round(scores[key], 8)
        fused.append(doc)
    return fused


def _text_filter_clauses(filters: dict[str, Any]) -> list[dict[str, Any]]:
    """Atlas Search filter clauses for the same filters used by vectorSearch."""
    clauses: list[dict[str, Any]] = []
    for key, value in filters.items():
        if isinstance(value, dict) and "$in" in value:
            clauses.append({"in": {"path": key, "value": list(value["$in"])}})
        elif not isinstance(value, dict):
            clauses.append({"equals": {"path": key, "value": value}})
    return clauses


def _drug_filters(
    drug_ids: list[str] | None,
    sources: list[str] | None,
    section_labels: list[str] | None,
    population: str | None,
) -> dict[str, Any]:
    filters: dict[str, Any] = {}
    if drug_ids:
        filters["drugId"] = {"$in": list(drug_ids)}
    if sources:
        filters["source"] = {"$in": list(sources)}
    if section_labels:
        filters["sectionLabel"] = {"$in": list(section_labels)}
    if population:
        filters["population"] = population
    return filters


async def _run_aggregate(
    collection: Any, pipeline: list[dict[str, Any]], length: int
) -> list[dict[str, Any]]:
    """Run an aggregation on either an async PyMongo collection or a test fake."""
    cursor = collection.aggregate(pipeline)
    if hasattr(cursor, "__await__"):
        cursor = await cursor
    return await cursor.to_list(length=length)


async def search_drug_sections(
    db: Any,
    query: str,
    *,
    drug_ids: list[str] | None = None,
    sources: list[str] | None = None,
    section_labels: list[str] | None = None,
    population: str | None = None,
    top_k: int = 10,
    query_vector: list[float] | None = None,
    weight: float | None = None,
    rrf_k: int | None = None,
    inference: Any = None,
) -> dict[str, Any]:
    """Hybrid vector + BM25 weighted RRF over clinical_drugs.drug_section_chunks."""
    settings = get_settings()
    filters = _drug_filters(drug_ids, sources, section_labels, population)
    limit = max(1, min(int(top_k or 10), 50))
    vector_hits: list[dict[str, Any]] = []
    text_hits: list[dict[str, Any]] = []
    errors: list[str] = []
    if query_vector is None and inference is not None:
        try:
            vectors = await inference.embed(
                [query],
                mode="query",
                embedder_id=getattr(settings, "embedding_profile", None),
            )
            query_vector = vectors[0] if vectors else None
        except Exception as exc:  # noqa: BLE001 - text-only fallback
            errors.append(f"embed: {exc}")
    if query_vector:
        pipeline: list[dict[str, Any]] = [
            {
                "$vectorSearch": {
                    "index": settings.drug_section_vector_index_name,
                    "path": "embedding",
                    "queryVector": query_vector,
                    "numCandidates": max(50, limit * 10),
                    "limit": max(limit, 20),
                    **({"filter": filters} if filters else {}),
                }
            },
            {"$addFields": {"vectorScore": {"$meta": "vectorSearchScore"}}},
        ]
        try:
            vector_hits = await _run_aggregate(
                db.drug_section_chunks, pipeline, max(limit, 20)
            )
        except Exception as exc:
            errors.append(f"vector: {exc}")
    if settings.hybrid_search_enabled:
        text_filters = _text_filter_clauses(filters)
        text_pipeline: list[dict[str, Any]] = [
            {
                "$search": {
                    "index": settings.drug_section_text_index_name,
                    "compound": {
                        "must": [{"text": {"query": query, "path": "text"}}],
                        **({"filter": text_filters} if text_filters else {}),
                    },
                }
            },
            {"$addFields": {"textScore": {"$meta": "searchScore"}}},
            {"$limit": max(limit, 20)},
        ]
        try:
            text_hits = await _run_aggregate(
                db.drug_section_chunks, text_pipeline, max(limit, 20)
            )
        except Exception as exc:
            errors.append(f"text: {exc}")
    fused = _jsonable(
        weighted_rrf(
            vector_hits,
            text_hits,
            weight=weight if weight is not None else settings.weighted_rrf_weight,
            k=rrf_k if rrf_k is not None else settings.weighted_rrf_k,
        )[:limit]
    )
    return {
        "query": query,
        "count": len(fused),
        "results": fused,
        "errors": errors,
        "source_class": "drug_section",
        "note": "Drug-label / 5MCC evidence is NOT guideline evidence; evidenceClass is preserved.",
    }


async def lookup_local_products(db: Any, drug_id: str) -> dict[str, Any]:
    products = await repo.products_for(db, drug_id)
    for product in products:
        product["priceNote"] = "catalog snapshot, not a quote"
    return {
        "drugId": drug_id,
        "count": len(products),
        "products": _jsonable(products),
        "source_class": "local_product",
        "warnings": [
            "Egypt-market catalog snapshot: availability/form/price only; never a dosing source.",
            "catalog snapshot, not a quote",
        ],
    }


async def get_disease_plan_checklist(db: Any, condition_query: str) -> dict[str, Any]:
    plans = await repo.disease_plans_matching(db, condition_query)
    return {
        "query": condition_query,
        "count": len(plans),
        "plans": _jsonable(plans),
        "source_class": "checklist",
        "use": "plan-checklist-only",
        "warnings": ["5MCC checklist content is not guideline evidence and is never cited as such."],
    }
