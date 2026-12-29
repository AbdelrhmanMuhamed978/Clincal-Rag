"""Deterministic drug-plane retrieval: hybrid query router + typed evidence.

Zero LLM calls: every step is deterministic (entity resolution, Atlas
vector/BM25 search, DDI pair table, 5MCC lookup, calculators). Only active
when ``DRUG_KB_ENABLED=true``; when disabled every entry point returns empty
structures so the guideline-only path is byte-identical to before.
"""
from __future__ import annotations

import re
from typing import Any

from app.core.config import get_settings
from app.core.logging import get_logger
from app.rag import calculators, drug_generation, drug_knowledge
from app.rag import drugs as drug_vocab
from app.repositories import drugs as drug_repo

log = get_logger(__name__)


def resolve_drug_db(db: Any | None = None) -> Any:
    """Return the SEPARATE drug database handle.

    Callers often hold the guideline database handle; drug knowledge must never
    query ``clinical_rag`` collections. In-memory test fakes are returned
    unchanged.
    """
    from pymongo.asynchronous.database import AsyncDatabase

    settings = get_settings()
    drug_db_name = str(getattr(settings, "drug_db_name", "clinical_drugs") or "clinical_drugs")
    if isinstance(db, AsyncDatabase):
        if db.name == drug_db_name:
            return db
        return drug_repo.get_drug_db()
    if db is not None:
        return db  # DB-free test fake
    return drug_repo.get_drug_db()

ROUTE_TAGS = (
    "guideline_rag",
    "drug_section_rag",
    "drug_dosing",
    "ddi_check",
    "local_product",
    "checklist",
    "calculator",
)
DRUG_ROUTE_TAGS = frozenset(ROUTE_TAGS) - {"guideline_rag"}

EMPTY_FIELDS: dict[str, Any] = {
    "enabled": False,
    "guidelineEvidence": [],
    "drugSectionEvidence": [],
    "drugSafetyChecks": [],
    "checklistItems": [],
    "calculatorResults": [],
    "localProducts": [],
    "drugContext": None,
    "subQueries": [],
    "errors": [],
}

_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9/-]{3,}")


def drug_kb_enabled() -> bool:
    return bool(getattr(get_settings(), "drug_kb_enabled", False))


def guideline_evidence(problems: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Flatten verified guideline items (same contract as runs.result problems)."""
    evidence: list[dict[str, Any]] = []
    for problem in problems or []:
        for item in problem.get("items") or []:
            citation = item.get("citation") or {}
            evidence.append(
                {
                    "problem": problem.get("title") or "",
                    "recommendation": item.get("recommendation") or "",
                    "quote": item.get("quote") or "",
                    "citation": citation.get("id"),
                    "label": citation.get("label"),
                    "section": citation.get("section"),
                    "page": citation.get("page"),
                    "draft": bool(citation.get("draft")),
                }
            )
    return evidence


def _mentions(text: str, resolver: Any) -> list[dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for match in _TOKEN.finditer(text or ""):
        token = match.group(0)
        resolved = resolver.resolve(token)
        ids: list[str] = []
        if resolved.get("status") == "resolved" and resolved.get("drugId"):
            ids = [str(resolved["drugId"])]
        elif resolved.get("status") == "combo":
            ids = [str(value) for value in resolved.get("drugIds") or []]
        for drug_id in ids:
            found.setdefault(
                drug_id,
                {
                    "input": token,
                    "drugId": drug_id,
                    "canonicalName": resolved.get("canonicalName") or token,
                },
            )
    return list(found.values())


def _active_med_ids(facts: dict[str, Any] | None, resolver: Any) -> list[str]:
    ids: list[str] = []
    for med in (facts or {}).get("active_medications") or []:
        generic = str(med.get("generic") or "").strip()
        if not generic:
            continue
        resolved = resolver.resolve(generic)
        if resolved.get("status") == "resolved" and resolved.get("drugId"):
            ids.append(str(resolved["drugId"]))
    return list(dict.fromkeys(ids))


def _calculator_subqueries(facts: dict[str, Any] | None) -> list[dict[str, Any]]:
    values = (facts or {}).get("values") or {}
    out: list[dict[str, Any]] = []
    if all(key in values for key in ("age", "sex", "weight_kg", "creatinine")):
        out.append(
            {
                "query": "Cockcroft-Gault CrCl",
                "route": "calculator",
                "params": {
                    "calculator": "cockcroft_gault_crcl",
                    "inputs": {
                        "age_years": values["age"],
                        "sex": values["sex"],
                        "weight_kg": values["weight_kg"],
                        "scr_mg_dl": values["creatinine"],
                    },
                },
            }
        )
    if all(key in values for key in ("weight_kg", "height_cm")):
        out.append(
            {
                "query": "Body surface area (Mosteller)",
                "route": "calculator",
                "params": {
                    "calculator": "bsa_mosteller",
                    "inputs": {
                        "weight_kg": values["weight_kg"],
                        "height_cm": values["height_cm"],
                    },
                },
            }
        )
    if all(key in values for key in ("height_cm", "sex")):
        out.append(
            {
                "query": "Ideal body weight",
                "route": "calculator",
                "params": {
                    "calculator": "ideal_body_weight_kg",
                    "inputs": {
                        "height_cm": values["height_cm"],
                        "sex": values["sex"],
                    },
                },
            }
        )
    return out


def build_subqueries(
    title: str,
    queries: list[str],
    *,
    facts: dict[str, Any] | None = None,
    resolver: Any = None,
    include_guideline: bool = True,
) -> list[dict[str, Any]]:
    """Deterministic sub-queries for one problem, each tagged with a route.

    The tags are editable: a client may drop or re-tag any entry before calling
    ``POST /analyze/retrieve``. No LLM is called here.
    """
    resolver = resolver or drug_vocab.default_resolver()
    subqueries: list[dict[str, Any]] = []
    if include_guideline:
        for query in queries:
            subqueries.append({"query": str(query), "route": "guideline_rag", "params": {}})
    text = " ".join([str(title or ""), *[str(q) for q in queries or []]])
    mentions = _mentions(text, resolver)
    drug_ids = [item["drugId"] for item in mentions]
    primary_query = str(title or (queries[0] if queries else "")).strip()

    subqueries.append(
        {
            "query": primary_query,
            "route": "drug_section_rag",
            "params": {"drugIds": drug_ids} if drug_ids else {},
        }
    )
    if drug_ids:
        subqueries.append(
            {
                "query": primary_query,
                "route": "drug_dosing",
                "params": {
                    "drugIds": drug_ids,
                    "population": (facts or {}).get("population"),
                },
            }
        )
        active_ids = _active_med_ids(facts, resolver)
        subqueries.append(
            {
                "query": primary_query,
                "route": "ddi_check",
                "params": {"candidateIds": drug_ids, "activeMedIds": active_ids},
            }
        )
        subqueries.append(
            {
                "query": primary_query,
                "route": "local_product",
                "params": {"drugIds": drug_ids},
            }
        )
    if primary_query:
        subqueries.append(
            {"query": primary_query, "route": "checklist", "params": {}}
        )
    subqueries.extend(_calculator_subqueries(facts))
    return subqueries


def _merge_ddi(screens: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not screens:
        return None
    pairs: list[dict[str, Any]] = []
    warnings: list[str] = []
    statuses: list[str] = []
    for screen in screens:
        statuses.append(str(screen.get("status")))
        pairs.extend(screen.get("pairs") or [])
        for warning in screen.get("warnings") or []:
            if warning not in warnings:
                warnings.append(warning)
    return {
        "status": "blocked_missing_medications"
        if "blocked_missing_medications" in statuses
        else "ok",
        "pairs": pairs,
        "unknownPairs": [p.get("pairKey") for p in pairs if p.get("status") == "unknown_not_found"],
        "warnings": warnings,
    }


async def _query_vector(inference: Any, query: str) -> list[float] | None:
    if inference is None:
        return None
    settings = get_settings()
    try:
        vectors = await inference.embed(
            [query],
            mode="query",
            embedder_id=getattr(settings, "embedding_profile", None),
        )
    except Exception as exc:  # noqa: BLE001 - text-only fallback
        log.warning("drug_section_query_embed_failed", error=str(exc))
        return None
    return vectors[0] if vectors else None


async def run_subquery(
    db: Any,
    inference: Any,
    subquery: dict[str, Any],
    *,
    top_k: int = 6,
) -> dict[str, Any]:
    """Execute one tagged sub-query deterministically."""
    route = str(subquery.get("route") or "guideline_rag")
    query = str(subquery.get("query") or "")
    params = dict(subquery.get("params") or {})
    if route == "drug_section_rag":
        vector = await _query_vector(inference, query)
        result = await drug_knowledge.search_drug_sections(
            db,
            query,
            drug_ids=params.get("drugIds") or None,
            sources=params.get("sources") or None,
            section_labels=params.get("sectionLabels") or None,
            population=params.get("population"),
            top_k=top_k,
            query_vector=vector,
        )
        return {"route": route, "query": query, **result}
    if route == "drug_dosing":
        profiles = []
        for drug_id in params.get("drugIds") or []:
            profiles.append(
                await drug_knowledge.get_drug_profile_and_dosing(
                    db,
                    str(drug_id),
                    population=params.get("population"),
                    route=params.get("route"),
                    gfr_ml_min=params.get("gfr_ml_min"),
                    gfr_basis=params.get("gfr_basis"),
                )
            )
        return {"route": route, "query": query, "profiles": profiles}
    if route == "ddi_check":
        screen = await drug_knowledge.check_drug_interactions(
            db,
            [str(value) for value in params.get("candidateIds") or []],
            [str(value) for value in params.get("activeMedIds") or []],
        )
        return {"route": route, "query": query, **screen}
    if route == "local_product":
        products = []
        for drug_id in params.get("drugIds") or []:
            products.append(await drug_knowledge.lookup_local_products(db, str(drug_id)))
        return {"route": route, "query": query, "products": products}
    if route == "checklist":
        checklist = await drug_knowledge.get_disease_plan_checklist(db, query)
        return {"route": route, "query": query, **checklist}
    if route == "calculator":
        result = calculators.compute(
            str(params.get("calculator") or ""), **dict(params.get("inputs") or {})
        )
        return {"route": route, "query": query, "calculator": result}
    return {"route": route, "query": query, "error": f"unknown route: {route}"}


def _section_hit(hit: dict[str, Any], route: str, query: str) -> dict[str, Any]:
    return {
        "route": route,
        "query": query,
        "drugId": hit.get("drugId"),
        "canonicalName": hit.get("canonicalName"),
        "source": hit.get("source"),
        "sourceDocId": hit.get("sourceDocId"),
        "sectionLabel": hit.get("sectionLabel"),
        "population": hit.get("population"),
        "evidenceClass": hit.get("evidenceClass"),
        "reviewStatus": hit.get("reviewStatus", "unreviewed"),
        "snapshotDate": hit.get("snapshotDate"),
        "text": hit.get("text"),
        "rrfScore": hit.get("rrfScore"),
        "charStart": hit.get("charStart"),
        "charEnd": hit.get("charEnd"),
    }


async def run_plan(
    db: Any,
    inference: Any,
    problems: list[dict[str, Any]],
    *,
    facts: dict[str, Any] | None = None,
    subqueries_by_problem: list[list[dict[str, Any]]] | None = None,
    top_k: int = 6,
) -> dict[str, Any]:
    """Run the drug plane for every problem; returns typed evidence fields."""
    if not drug_kb_enabled():
        return dict(EMPTY_FIELDS)
    db = resolve_drug_db(db)
    resolver = await drug_knowledge.resolver_for_db(db)
    out: dict[str, Any] = {
        **EMPTY_FIELDS,
        "enabled": True,
        "guidelineEvidence": guideline_evidence(problems),
    }
    section_hits: list[dict[str, Any]] = []
    ddi_screens: list[dict[str, Any]] = []
    checklists: list[dict[str, Any]] = []
    calc_results: list[dict[str, Any]] = []
    products: list[dict[str, Any]] = []
    executed: list[dict[str, Any]] = []

    for index, problem in enumerate(problems or []):
        title = str(problem.get("title") or "")
        queries = [str(q) for q in problem.get("queries") or []]
        if subqueries_by_problem is not None and index < len(subqueries_by_problem):
            subqueries = list(subqueries_by_problem[index] or [])
        else:
            subqueries = build_subqueries(
                title, queries, facts=facts, resolver=resolver, include_guideline=False
            )
        for subquery in subqueries:
            route = str(subquery.get("route") or "")
            if route not in DRUG_ROUTE_TAGS:
                continue
            try:
                result = await run_subquery(db, inference, subquery, top_k=top_k)
            except Exception as exc:  # noqa: BLE001 - drug plane must never break a run
                log.warning("drug_plane_subquery_failed", route=route, error=str(exc))
                out["errors"].append({"problem": title, "route": route, "error": str(exc)})
                continue
            executed.append({"problem": title, "route": route, "query": subquery.get("query")})
            if route == "drug_section_rag":
                for hit in result.get("results") or []:
                    section_hits.append(_section_hit(hit, route, str(subquery.get("query") or "")))
            elif route == "drug_dosing":
                for profile in result.get("profiles") or []:
                    for section in (profile.get("dosingSections") or []) + (
                        profile.get("safetySections") or []
                    ):
                        section_hits.append(
                            _section_hit(
                                {
                                    **section,
                                    "drugId": profile.get("drugId"),
                                    "canonicalName": profile.get("canonicalName"),
                                },
                                route,
                                str(subquery.get("query") or ""),
                            )
                        )
            elif route == "ddi_check":
                ddi_screens.append(
                    {
                        "problem": title,
                        "status": result.get("status"),
                        "pairs": result.get("pairs") or [],
                        "unknownPairs": result.get("unknownPairs") or [],
                        "warnings": result.get("warnings") or [],
                    }
                )
            elif route == "local_product":
                for bundle in result.get("products") or []:
                    products.append(bundle)
            elif route == "checklist":
                for plan in result.get("plans") or []:
                    checklists.append(
                        {
                            "conditionId": plan.get("conditionId"),
                            "name": plan.get("name"),
                            "icd10": plan.get("icd10") or [],
                            "use": plan.get("use") or "plan-checklist-only",
                        }
                    )
            elif route == "calculator":
                calc_results.append(result.get("calculator") or {})

    out["drugSectionEvidence"] = section_hits
    out["drugSafetyChecks"] = ddi_screens
    out["checklistItems"] = checklists
    out["calculatorResults"] = calc_results
    out["localProducts"] = products
    out["subQueries"] = executed

    has_drug_evidence = bool(section_hits or ddi_screens or checklists or calc_results or products)
    if has_drug_evidence:
        merged_ddi = _merge_ddi(ddi_screens)
        checklists_bundle = (
            {"count": len(checklists), "plans": checklists} if checklists else None
        )
        products_bundle = None
        if products:
            flat_products = [p for bundle in products for p in (bundle.get("products") or [])]
            products_bundle = {"count": len(flat_products), "products": flat_products}
        out["drugContext"] = drug_generation.build_drug_context(
            guideline_items=out["guidelineEvidence"],
            drug_sections=section_hits[:40],
            ddi_screen=merged_ddi,
            products=products_bundle,
            checklists=checklists_bundle,
            calculators=calc_results,
            for_external_llm=True,
        )
    return out
