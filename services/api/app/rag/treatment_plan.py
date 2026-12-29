"""Deterministic 12-step treatment-plan orchestrator (Phase 3).

No LLM is called here. The structured plan is the source of truth and is
always ``draft_requires_review``. Steps (docs/drug-database-integration-plan.md
§9.2):

1. extract patient facts (``facts.analyze_facts``);
2. take verified guideline evidence per problem (never filled from drug data);
3. attach 5MCC checklist structure labelled checklist-only;
4. resolve candidate drugs to canonical entity ids;
5. fetch approved dose rules, safety sections, products and interactions;
6. run hard safety gates (allergy, pregnancy/lactation, renal, weight,
   hepatic, max dose, major interaction, missing medication list);
7. calculate doses deterministically via ``dose_rules``;
8. rank candidates (guideline first, non-blocked first);
9. compose the structured plan;
10. verify with ``plan_verifier`` and record the issues;
11. render deterministic text (no LLM narration);
12. caller stores the plan and emits an audit event (API route).
"""
from __future__ import annotations

import datetime as dt
import re
import uuid
from typing import Any

from app.core.config import get_settings
from app.rag import dose_rules, drug_knowledge, drug_plane, plan_verifier
from app.rag import drugs as drug_vocab
from app.rag import facts as facts_mod
from app.repositories import drugs as drug_repo

PLAN_VERSION = "1"
_MISSING_MED_LIST_WARNING = (
    "Active medication list is missing: interaction screening is blocked, not negative."
)
_CONTRA_WORDS = r"(?:contraindicat\w*|avoid\w*|do not\s+(?:use|administer|co-?administer)|should not be used)"
_MAJOR_SEVERITIES = {"major", "contraindicated", "severe", "high"}
_SENTENCE_SPLIT = re.compile(r"(?<=[.;!?])\s+|\n+")


def _now_iso() -> str:
    return dt.datetime.now(dt.UTC).isoformat()


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_SPLIT.split(str(text or "")) if part.strip()]


def _truncate(text: str, limit: int = 320) -> str:
    cleaned = " ".join(str(text or "").split())
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 1].rstrip() + "…"


def _citation_parts(citation: Any) -> tuple[str | None, str | None]:
    """Return (citation_id, source_document_label) from a str or dict citation."""
    if isinstance(citation, dict):
        label = citation.get("label") or citation.get("sourceDocument") or citation.get("section")
        return (
            str(citation["id"]) if citation.get("id") is not None else None,
            str(label) if label else None,
        )
    if citation is None:
        return None, None
    return str(citation), None


def _guideline_evidence(problem: dict[str, Any]) -> list[dict[str, Any]]:
    """Verified guideline items only; unverified items are never included."""
    items = problem.get("guidelineItems")
    if items is None:
        items = problem.get("items") or []
    evidence: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        text = str(item.get("recommendation") or item.get("text") or item.get("quote") or "").strip()
        if not text:
            continue
        citation_id, label = _citation_parts(item.get("citation"))
        label = label or (
            str(item.get("sourceDocument")) if item.get("sourceDocument") else None
        )
        evidence.append(
            {
                "text": text,
                "quote": str(item.get("quote") or "").strip() or text,
                "citation": citation_id,
                "label": label,
                "section": item.get("section"),
                "page": item.get("page"),
                "draft": bool(item.get("draft")),
            }
        )
    return evidence


def _age_group(values: dict[str, Any]) -> str:
    age = values.get("age")
    if age is None:
        return "adult"
    try:
        value = float(age)
    except (TypeError, ValueError):
        return "adult"
    if value < 1 / 12:
        return "neonatal"
    if value < 18:
        return "pediatric"
    if value >= 65:
        return "geriatric"
    return "adult"


def _gfr(values: dict[str, Any], derived: dict[str, Any]) -> tuple[float | None, str | None]:
    if values.get("egfr") is not None:
        return float(values["egfr"]), "egfr"
    if derived.get("crcl_ml_min") is not None:
        return float(derived["crcl_ml_min"]), "crcl"
    return None, None


def _active_med_ids(facts: dict[str, Any], resolver: Any) -> list[str]:
    ids: list[str] = []
    for med in facts.get("active_medications") or []:
        generic = str(med.get("generic") or "").strip()
        if not generic:
            continue
        resolved = resolver.resolve(generic)
        if resolved.get("status") == "resolved" and resolved.get("drugId"):
            ids.append(str(resolved["drugId"]))
        ids.extend(str(value) for value in resolved.get("drugIds") or [])
    return list(dict.fromkeys(ids))


def _candidate_mentions(
    problem: dict[str, Any],
    evidence: list[dict[str, Any]],
    resolver: Any,
    max_candidates: int,
) -> list[dict[str, Any]]:
    """Guideline-mentioned drugs (first-line) plus explicit alternatives."""
    text = " ".join(
        [str(problem.get("title") or "")]
        + [entry["text"] for entry in evidence]
        + [entry["quote"] for entry in evidence]
    )
    candidates: dict[str, dict[str, Any]] = {}
    for mention in drug_plane._mentions(text, resolver):
        drug_id = str(mention.get("drugId") or "")
        if not drug_id:
            continue
        candidates.setdefault(
            drug_id,
            {
                "drugId": drug_id,
                "canonicalName": mention.get("canonicalName"),
                "role": "first-line",
                "input": mention.get("input"),
            },
        )
    for raw in problem.get("candidateDrugs") or []:
        if isinstance(raw, dict):
            raw_id = str(raw.get("drugId") or "").strip()
            raw_name = str(raw.get("name") or raw.get("displayName") or "").strip()
            role = str(raw.get("role") or "alternative")
        else:
            raw_id = ""
            raw_name = str(raw or "").strip()
            role = "alternative"
        resolved_id = raw_id
        canonical_name = raw.get("canonicalName") if isinstance(raw, dict) else None
        if not resolved_id and raw_name:
            resolved = resolver.resolve(raw_name)
            if resolved.get("status") == "resolved" and resolved.get("drugId"):
                resolved_id = str(resolved["drugId"])
                canonical_name = resolved.get("canonicalName")
        if not resolved_id or resolved_id in candidates:
            continue
        candidates[resolved_id] = {
            "drugId": resolved_id,
            "canonicalName": canonical_name or raw_name or resolved_id,
            "role": role,
            "input": raw_name or resolved_id,
        }
    ordered = list(candidates.values())
    return ordered[: max(1, max_candidates)]


def _allergy_gate(
    entity: dict[str, Any] | None,
    canonical_name: str,
    drug_id: str,
    allergies: dict[str, Any],
) -> dict[str, Any] | None:
    if not allergies.get("documented"):
        return None
    names = {
        str(canonical_name or "").lower(),
        str((entity or {}).get("normalizedName") or "").lower(),
        drug_id.replace("drug:", "").replace("_", " ").lower(),
    }
    for synonym in (entity or {}).get("synonyms") or []:
        names.add(str(synonym).lower())
    for synonym in (entity or {}).get("synonymsNormalized") or []:
        names.add(str(synonym).lower())
    names.discard("")
    for item in allergies.get("list") or []:
        terms = {str(item.get("normalized") or "").lower()}
        terms.update(str(value).lower() for value in item.get("crossReactiveGenerics") or [])
        for term in terms:
            if not term:
                continue
            for name in names:
                if term == name or term in name.split() or (
                    len(term) >= 4 and term in name
                ) or (len(name) >= 4 and name in term):
                    return {
                        "type": "allergy",
                        "status": "blocked",
                        "source": "drug_monographs+facts",
                        "detail": (
                            f"Documented allergy “{item.get('raw')}” matches or is "
                            f"cross-reactive with {canonical_name}."
                        ),
                    }
    return None


def _section_text(sections: list[dict[str, Any]], labels: set[str]) -> str:
    parts = [
        str(section.get("text") or "")
        for section in sections
        if str(section.get("sectionLabel") or "") in labels
    ]
    return "\n".join(part for part in parts if part)


def _pregnancy_gate(
    sections: list[dict[str, Any]], pregnancy: dict[str, Any]
) -> dict[str, Any] | None:
    status = str(pregnancy.get("status") or "unknown")
    if status not in {"pregnant", "lactating"}:
        return None
    term = "pregnan\\w*" if status == "pregnant" else r"(?:lactat\w*|breast[- ]?feeding|nursing)"
    text = _section_text(
        sections,
        {
            "Pregnancy Considerations",
            "Breast-Feeding Considerations",
            "Contraindications",
            "ALERT: US Boxed Warning",
        },
    )
    for sentence in _sentences(text):
        if re.search(
            rf"{_CONTRA_WORDS}[^.]{{0,140}}\b{term}\b|\b{term}\b[^.]{{0,140}}{_CONTRA_WORDS}",
            sentence,
            re.I,
        ):
            return {
                "type": status,
                "status": "blocked",
                "source": "drug_monographs",
                "detail": f"Label states contraindication/avoidance for {status}: {_truncate(sentence, 200)}",
            }
    for sentence in _sentences(text):
        if re.search(rf"\b{term}\b", sentence, re.I):
            return {
                "type": status,
                "status": "warning",
                "source": "drug_monographs",
                "detail": f"Label has {status}-related precautions: {_truncate(sentence, 200)}",
            }
    return None


def _hepatic_gate(
    sections: list[dict[str, Any]], hepatic: dict[str, Any]
) -> dict[str, Any] | None:
    impairment = hepatic.get("impairment")
    if impairment in (None, "none"):
        return None
    text = _section_text(
        sections,
        {
            "Contraindications",
            "Dosing: Hepatic Impairment: Adult",
            "Warnings/Precautions: Comprehensive",
        },
    )
    for sentence in _sentences(text):
        if re.search(r"hepatic|hepat\w*|liver|child[- ]pugh", sentence, re.I) and re.search(
            _CONTRA_WORDS, sentence, re.I
        ):
            return {
                "type": "hepatic",
                "status": "blocked",
                "source": "drug_monographs",
                "detail": f"Hepatic impairment documented and label states: {_truncate(sentence, 200)}",
            }
    return {
        "type": "hepatic",
        "status": "warning",
        "source": "facts",
        "detail": f"Hepatic impairment documented ({impairment}); review hepatic dosing.",
    }


def _interaction_bundle(
    screen: dict[str, Any],
    drug_id: str,
    active_ids: list[str],
) -> dict[str, Any]:
    """Verified interactions, unknown pairs, verifier inputs and gate reasons."""
    interactions: list[dict[str, Any]] = []
    unknown: list[str] = []
    gate_reasons: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    lxp_records: list[dict[str, Any]] = []
    for pair in screen.get("pairs") or []:
        partner = str(pair.get("activeDrugId") or "")
        if not partner or partner == drug_id:
            continue
        pair_records = list(pair.get("records") or [])
        lxp_evidence = list(pair.get("lxpEvidence") or [])
        records.extend(pair_records)
        lxp_records.extend(lxp_evidence)
        if not pair_records and not lxp_evidence:
            unknown.append(str(pair.get("pairKey") or partner))
            gate_reasons.append(
                {
                    "type": "interaction_unknown",
                    "status": "warning",
                    "source": "ddi_screen",
                    "detail": (
                        f"No interaction record for {drug_id} + {partner}; not found is "
                        "not evidence of safety."
                    ),
                }
            )
            continue
        major = False
        for record in pair_records:
            severity = str(record.get("severityLabel") or "")
            management = str(record.get("management") or "")
            summary = str(record.get("summary") or "")
            interactions.append(
                {
                    "with": partner,
                    "severity": severity or "unknown",
                    "summary": _truncate(summary, 240),
                    "management": _truncate(management, 240) or None,
                    "source": str(record.get("source") or "ddi2102.db/monograph"),
                }
            )
            if severity.lower() in _MAJOR_SEVERITIES or re.search(
                _CONTRA_WORDS, f"{management} {summary}", re.I
            ):
                major = True
        for section in lxp_evidence:
            if pair_records:
                continue  # DDI rows already describe the pair
            interactions.append(
                {
                    "with": partner,
                    "severity": "unknown",
                    "summary": _truncate(str(section.get("text") or ""), 240),
                    "management": None,
                    "source": "lxp",
                }
            )
        if major:
            gate_reasons.append(
                {
                    "type": "interaction_major",
                    "status": "blocked",
                    "source": "drug_interactions",
                    "detail": f"Major/avoid interaction with {partner}.",
                }
            )
        else:
            gate_reasons.append(
                {
                    "type": "interaction",
                    "status": "warning",
                    "source": "drug_interactions" if pair_records else "lxp",
                    "detail": f"Interaction with {partner} requires review.",
                }
            )
    if str(screen.get("status")) == "blocked_missing_medications" or not active_ids:
        gate_reasons.append(
            {
                "type": "interaction_screen_incomplete",
                "status": "warning",
                "source": "ddi_screen",
                "detail": _MISSING_MED_LIST_WARNING,
            }
        )
    return {
        "interactions": interactions,
        "unknownPairs": unknown,
        "gateReasons": gate_reasons,
        "records": records,
        "lxpRecords": lxp_records,
        "screenStatus": str(screen.get("status") or ""),
    }


def _product_options(products: list[dict[str, Any]], limit: int = 5) -> list[dict[str, Any]]:
    options: list[dict[str, Any]] = []
    for product in products[:limit]:
        options.append(
            {
                "name": product.get("name"),
                "form": product.get("form"),
                "strength": " + ".join(
                    f"{item.get('amount')} {item.get('unit')}".strip()
                    for item in product.get("ingredientAmounts") or []
                )
                or None,
                "price": product.get("price"),
                "currency": product.get("currency") or "EGP",
                "snapshot": product.get("snapshotDate") or "catalog snapshot",
            }
        )
    return options


async def _build_option(
    *,
    candidate: dict[str, Any],
    title: str,
    guideline_citations: list[str],
    evidence_text: str,
    facts: dict[str, Any],
    drug_db: Any,
    resolver: Any,
    age_group: str,
    gfr_ml_min: float | None,
    gfr_basis: str | None,
    active_ids: list[str],
) -> dict[str, Any]:
    drug_id = str(candidate["drugId"])
    entities = await drug_repo.entities_by_ids(drug_db, [drug_id])
    entity = entities[0] if entities else None
    canonical_name = str(
        (entity or {}).get("canonicalName") or candidate.get("canonicalName") or drug_id
    )
    role = str(candidate.get("role") or "first-line")
    citations: list[str] = []
    if role == "first-line":
        citations.extend(guideline_citations)
    citations.append(drug_id)

    safety_sections = await drug_repo.sections_for(drug_db, drug_id, drug_knowledge.SAFETY_LABELS)
    rules = await drug_repo.dose_rules_for(drug_db, drug_id)
    products = await drug_repo.products_for(drug_db, drug_id)

    values = facts.get("values") or {}
    weight = values.get("weight_kg")
    selection = dose_rules.select_rule(
        rules,
        drug_id=drug_id,
        age_group=age_group,
        route=None,
        indication=title,
        gfr_ml_min=gfr_ml_min,
        gfr_basis=gfr_basis,
    )
    selected_rule = selection.get("rule")
    calc = dose_rules.calculate_dose(
        selected_rule,
        weight_kg=weight,
        gfr_ml_min=gfr_ml_min,
        gfr_basis=gfr_basis,
    )

    reasons: list[dict[str, Any]] = []
    allergy_reason = _allergy_gate(entity, canonical_name, drug_id, facts.get("allergies") or {})
    if allergy_reason:
        reasons.append(allergy_reason)
    pregnancy_reason = _pregnancy_gate(safety_sections, facts.get("pregnancy") or {})
    if pregnancy_reason:
        reasons.append(pregnancy_reason)
    hepatic_reason = _hepatic_gate(safety_sections, facts.get("hepatic") or {})
    if hepatic_reason:
        reasons.append(hepatic_reason)

    calc_status = str(calc.get("status") or "")
    if calc_status == "renal_function_required" or selection.get("status") == "renal_function_required":
        reasons.append(
            {
                "type": "renal_function_missing",
                "status": "blocked",
                "source": "dose_rules",
                "detail": "Renal function (eGFR/CrCl) is required before a dose can be selected.",
            }
        )
    elif calc_status == "no_matching_renal_band" or selection.get("status") == "no_matching_renal_band":
        reasons.append(
            {
                "type": "renal_band_missing",
                "status": "blocked",
                "source": "dose_rules",
                "detail": "Renal function does not fall into any band of the approved rules.",
            }
        )
    if calc_status == "weight_required":
        reasons.append(
            {
                "type": "weight_missing",
                "status": "blocked",
                "source": "dose_rules",
                "detail": "Weight-based rule requires a documented weight (kg).",
            }
        )
    if calc_status == "max_dose_exceeded":
        reasons.append(
            {
                "type": "max_dose_exceeded",
                "status": "blocked",
                "source": "dose_rules",
                "detail": "; ".join(calc.get("reasons") or []),
            }
        )
    if selected_rule is None:
        dose_reason_text = str(
            selection.get("reason") or "No approved dose rule matched."
        )
        dose_status = str(selection.get("status") or calc_status)
    else:
        dose_reason_text = "; ".join(
            calc.get("reasons") or [selection.get("reason") or "No approved dose rule matched."]
        )
        dose_status = calc_status
    dose_rule_unavailable = calc_status in {
        "no_approved_rule",
        "no_matching_rule",
        "rule_incomplete",
        "rule_quote_missing",
        "rule_quote_mismatch",
        "band_dose_unparsed",
        "range_dose_requires_selection",
        "unapproved_rule",
    } and not (
        selected_rule is None
        and selection.get("status") in {"renal_function_required", "no_matching_renal_band"}
    )
    if dose_rule_unavailable:
        reasons.append(
            {
                "type": "dose_rule_not_available",
                "status": "warning",
                "source": "drug_dose_rules",
                "detail": dose_reason_text,
            }
        )

    if active_ids:
        screen = await drug_knowledge.check_drug_interactions(drug_db, [drug_id], active_ids)
    else:
        screen = {"status": "blocked_missing_medications", "pairs": [], "unknownPairs": []}
    bundle = _interaction_bundle(screen, drug_id, active_ids)
    reasons.extend(bundle["gateReasons"])

    if role != "first-line":
        reasons.append(
            {
                "type": "not_guideline_recommended",
                "status": "warning",
                "source": "treatment_plan",
                "detail": "Candidate is not named in the verified guideline evidence (alternative).",
            }
        )
    for warning in selection.get("warnings") or []:
        if warning == dose_rules.RENAL_UNPARSED_WARNING:
            reasons.append(
                {
                    "type": "renal_bands_unparsed",
                    # Without documented renal function this can never be cleared.
                    "status": "blocked" if gfr_ml_min is None else "warning",
                    "source": "dose_rules",
                    "detail": (
                        warning
                        if gfr_ml_min is not None
                        else f"{warning} Renal function is not documented."
                    ),
                }
            )
            continue
        reasons.append(
            {
                "type": "dose_rule_warning",
                "status": "warning",
                "source": "dose_rules",
                "detail": warning,
            }
        )

    blocked = [reason for reason in reasons if reason.get("status") == "blocked"]
    warnings = [reason for reason in reasons if reason.get("status") == "warning"]
    safety_status = "blocked" if blocked else ("warning" if warnings else "cleared")

    rule_id = selected_rule.get("ruleId") if selected_rule else None
    rule_review = ((selected_rule or {}).get("review") or {}).get("status")
    if rule_id:
        citations.append(str(rule_id))
    dose = calc.get("dose")
    dose_reason = None
    if dose_rules.renal_bands_unparsed(selected_rule) and gfr_ml_min is None:
        # Renal dosing is mentioned in the quote but no band was parsed: without a
        # documented renal function no dose may be emitted (never "no adjustment").
        dose = None
        dose_reason = {
            "status": "renal_bands_unparsed",
            "reason": f"{dose_rules.RENAL_UNPARSED_WARNING} Renal function is not documented.",
        }
    elif dose is None:
        dose_reason = {"status": dose_status, "reason": dose_reason_text}

    monitoring = [
        _truncate(str(section.get("text") or ""), 400)
        for section in safety_sections
        if str(section.get("sectionLabel") or "") == "Monitoring Parameters"
    ]

    return {
        "drugId": drug_id,
        "displayName": canonical_name,
        "role": role,
        "indication": title,
        "dose": dose,
        "doseReason": dose_reason,
        "doseRuleId": rule_id,
        "doseRuleReview": rule_review,
        "safetyStatus": safety_status,
        "safetyReasons": reasons,
        "interactions": bundle["interactions"],
        "interactionUnknowns": bundle["unknownPairs"],
        "interactionScreenStatus": bundle["screenStatus"],
        "gfr": (
            {"value": gfr_ml_min, "basis": gfr_basis}
            if gfr_ml_min is not None
            else None
        ),
        "monitoring": monitoring[:3],
        "productOptions": _product_options(products),
        "citations": list(dict.fromkeys(citations)),
        # Internal fields consumed by the orchestrator, stripped before output.
        "_rule": selected_rule,
        "_records": bundle["records"],
        "_lxpRecords": bundle["lxpRecords"],
        "_mentioned": bool(
            evidence_text
            and canonical_name
            and canonical_name.lower() in evidence_text.lower()
        ),
    }


def _rank_key(option: dict[str, Any]) -> tuple[Any, ...]:
    blocked_count = sum(
        1 for reason in option.get("safetyReasons") or [] if reason.get("status") == "blocked"
    )
    warning_count = sum(
        1 for reason in option.get("safetyReasons") or [] if reason.get("status") == "warning"
    )
    return (
        0 if option.get("role") == "first-line" else 1,
        0 if option.get("safetyStatus") != "blocked" else 1,
        blocked_count,
        warning_count,
        0 if option.get("dose") is not None else 1,
        -len(option.get("productOptions") or []),
        str(option.get("displayName") or "").lower(),
    )


def render_plan_text(plan: dict[str, Any]) -> str:
    """Deterministic plain-text rendering of the structured plan (no LLM)."""
    snapshot = plan.get("caseSnapshot") or {}
    lines = [
        "TREATMENT PLAN DRAFT — REQUIRES CLINICIAN/PHARMACIST REVIEW",
        f"Plan: {plan.get('planId')}",
        "Case: "
        + "; ".join(
            f"{key}={value}"
            for key, value in (
                ("age", snapshot.get("age")),
                ("sex", snapshot.get("sex")),
                ("weightKg", snapshot.get("weightKg")),
                ("eGFR", snapshot.get("eGFR")),
                ("crCl", snapshot.get("crClMlMin")),
            )
            if value is not None
        ),
    ]
    for index, problem in enumerate(plan.get("problems") or [], start=1):
        lines.append("")
        lines.append(f"{index}. {problem.get('title')} (guideline: {problem.get('guidelineStatus')})")
        for evidence in problem.get("guidelineEvidence") or []:
            citation = f"[{evidence.get('citation')}] " if evidence.get("citation") else ""
            lines.append(f"   Guideline: {citation}{_truncate(evidence.get('text') or '', 240)}")
        for item in problem.get("planChecklist") or []:
            lines.append(f"   Checklist (5MCC — not guideline): {_truncate(item.get('text') or '', 200)}")
        for option in problem.get("drugOptions") or []:
            lines.append(
                f"   - {option.get('displayName')} ({option.get('role')}) — safety: {option.get('safetyStatus')}"
            )
            if option.get("dose"):
                lines.append(
                    f"     Dose: {option['dose'].get('text')} (rule {option.get('doseRuleId')}, "
                    f"review {option.get('doseRuleReview')})"
                )
            else:
                reason = option.get("doseReason") or {}
                lines.append(f"     Dose: not available — {reason.get('status')}: {reason.get('reason')}")
            for reason in option.get("safetyReasons") or []:
                lines.append(f"     Safety gate [{reason.get('status')}] {reason.get('type')}: {reason.get('detail')}")
            for interaction in option.get("interactions") or []:
                lines.append(
                    f"     Interaction with {interaction.get('with')}: {interaction.get('severity')} "
                    f"({interaction.get('source')})"
                )
            if option.get("interactionUnknowns"):
                lines.append(
                    "     Unknown interaction pairs (not found is not safe): "
                    + ", ".join(option["interactionUnknowns"])
                )
        if problem.get("missingData"):
            lines.append("   Missing data: " + ", ".join(problem["missingData"]))
    lines.append("")
    lines.append("Global warnings:")
    lines.extend(f"- {warning}" for warning in plan.get("globalWarnings") or [])
    return "\n".join(lines)


async def build_treatment_plan(
    *,
    case_text: str = "",
    facts: dict[str, Any] | None = None,
    problems: list[dict[str, Any]] | None = None,
    drug_db: Any | None = None,
    plan_id: str | None = None,
    max_candidates: int | None = None,
    rule_review_required: bool | None = None,
) -> dict[str, Any]:
    """Build the deterministic structured plan. Caller persists + audits it."""
    settings = get_settings()
    max_candidates = int(
        max_candidates
        if max_candidates is not None
        else getattr(settings, "drug_plan_max_candidates", 10)
    )
    review_required = (
        bool(getattr(settings, "drug_rule_review_required", True))
        if rule_review_required is None
        else bool(rule_review_required)
    )
    # Step 1 — patient facts.
    fact_data = dict(facts) if facts else facts_mod.analyze_facts(case_text)
    values = fact_data.get("values") or {}
    derived = fact_data.get("derived") or {}
    allergies = fact_data.get("allergies") or {}
    active_meds = fact_data.get("active_medications") or []
    missing_fields = [
        str(entry.get("field") if isinstance(entry, dict) else entry)
        for entry in fact_data.get("missing") or []
    ]
    case_snapshot = {
        "age": values.get("age"),
        "sex": values.get("sex"),
        "weightKg": values.get("weight_kg"),
        "heightCm": values.get("height_cm"),
        "eGFR": values.get("egfr"),
        "crClMlMin": derived.get("crcl_ml_min"),
        "creatinine": values.get("creatinine"),
        "ckdStage": values.get("ckd_stage"),
        "allergies": [str(item.get("raw")) for item in allergies.get("list") or []],
        "allergyClasses": allergies.get("crossReactiveClasses") or [],
        "medications": [str(med.get("generic")) for med in active_meds if med.get("generic")],
        "pregnancy": (fact_data.get("pregnancy") or {}).get("status"),
        "hepatic": (fact_data.get("hepatic") or {}).get("impairment"),
        "setting": values.get("setting"),
    }
    age_group = _age_group(values)
    gfr_ml_min, gfr_basis = _gfr(values, derived)

    resolver = (
        await drug_knowledge.resolver_for_db(drug_db)
        if drug_db is not None
        else drug_vocab.default_resolver()
    )
    canonical_ids = set(resolver.canonical_ids)
    active_ids = _active_med_ids(fact_data, resolver)

    problems_out: list[dict[str, Any]] = []
    verification_dose_rules: dict[str, dict[str, Any]] = {}
    verification_interactions: list[dict[str, Any]] = []
    verification_lxp: list[dict[str, Any]] = []
    names_by_id: dict[str, list[str]] = {}
    global_warnings = [
        "Drug reference snapshots are unreviewed/partially reviewed and are not a prescription.",
        "Interaction database is incomplete; absence of a pair is not evidence of safety.",
        "Plan is a deterministic draft and requires clinician/pharmacist review before any use.",
    ]
    if not review_required:
        global_warnings.append(
            "DRUG_RULE_REVIEW_REQUIRED is false: unreviewed dose rules are eligible in this deployment."
        )
    if drug_db is None:
        global_warnings.append(
            "Drug knowledge database is unavailable: no drug options were generated."
        )

    for problem in problems or []:
        if not isinstance(problem, dict):
            continue
        title = str(problem.get("title") or "").strip() or "Unnamed problem"
        # Step 2 — verified guideline evidence only.
        evidence = _guideline_evidence(problem)
        guideline_status = "covered" if evidence else "not_covered"
        guideline_citations = [
            entry["citation"] for entry in evidence if entry.get("citation")
        ]
        evidence_text = " ".join(
            [entry["text"] for entry in evidence] + [entry["quote"] for entry in evidence]
        )
        # Step 3 — 5MCC checklist (structure only, never guideline evidence).
        plan_checklist: list[dict[str, Any]] = []
        if drug_db is not None:
            checklist = await drug_knowledge.get_disease_plan_checklist(drug_db, title)
            for checklist_plan in checklist.get("plans") or []:
                plan_checklist.append(
                    {
                        "text": str(checklist_plan.get("name") or ""),
                        "source": "5MCC",
                        "use": "checklist-only",
                        "conditionId": checklist_plan.get("conditionId"),
                        "citation": f"cco:{checklist_plan.get('conditionId')}",
                    }
                )
        # Steps 4–8 — candidates, facts, gates, doses, ranking.
        options: list[dict[str, Any]] = []
        if guideline_status == "covered" and drug_db is not None:
            candidates = _candidate_mentions(problem, evidence, resolver, max_candidates)
            for candidate in candidates:
                option = await _build_option(
                    candidate=candidate,
                    title=title,
                    guideline_citations=guideline_citations,
                    evidence_text=evidence_text,
                    facts=fact_data,
                    drug_db=drug_db,
                    resolver=resolver,
                    age_group=age_group,
                    gfr_ml_min=gfr_ml_min,
                    gfr_basis=gfr_basis,
                    active_ids=active_ids,
                )
                rule = option.pop("_rule", None)
                records = option.pop("_records", [])
                lxp_records = option.pop("_lxpRecords", [])
                option.pop("_mentioned", None)
                if rule and rule.get("ruleId"):
                    verification_dose_rules[str(rule["ruleId"])] = rule
                verification_interactions.extend(records)
                verification_lxp.extend(lxp_records)
                option_entities = await drug_repo.entities_by_ids(drug_db, [option["drugId"]])
                for entity in option_entities:
                    entity_id = str(entity.get("drugId") or "")
                    if entity_id:
                        names = [str(entity.get("canonicalName") or "")]
                        names.extend(str(value) for value in entity.get("synonyms") or [])
                        names_by_id[entity_id] = [
                            name.strip().lower() for name in names if name and name.strip()
                        ]
                options.append(option)
            options.sort(key=_rank_key)
        elif guideline_status != "covered":
            global_warnings.append(
                f"Problem “{title}” is not covered by verified guideline evidence; "
                "drug data was not used to fill the gap."
            )
        missing_data = list(missing_fields)
        if options and not any(option.get("dose") for option in options):
            missing_data.append("dose_rule_not_available")
        blocked_n = sum(1 for option in options if option.get("safetyStatus") == "blocked")
        warning_n = sum(1 for option in options if option.get("safetyStatus") == "warning")
        cleared_n = sum(1 for option in options if option.get("safetyStatus") == "cleared")
        problems_out.append(
            {
                "title": title,
                "guidelineStatus": guideline_status,
                "guidelineEvidence": evidence,
                "planChecklist": plan_checklist,
                "drugOptions": options,
                "safetySummary": [
                    "No drug option is cleared until clinician review.",
                    f"Options: {len(options)} (blocked {blocked_n}, warning {warning_n}, no gate fired {cleared_n}).",
                ],
                "missingData": list(dict.fromkeys(missing_data)),
            }
        )

    # Names for active medications (for LXP interaction cross-check).
    if drug_db is not None and active_ids:
        for entity in await drug_repo.entities_by_ids(drug_db, active_ids):
            entity_id = str(entity.get("drugId") or "")
            if entity_id and entity_id not in names_by_id:
                names = [str(entity.get("canonicalName") or "")]
                names.extend(str(value) for value in entity.get("synonyms") or [])
                names_by_id[entity_id] = [
                    name.strip().lower() for name in names if name and name.strip()
                ]

    # Step 9 — compose the structured plan.
    manifest = await drug_repo.manifest(drug_db) if drug_db is not None else None
    plan: dict[str, Any] = {
        "planId": plan_id or f"plan:{uuid.uuid4().hex[:16]}",
        "status": "draft_requires_review",
        "caseSnapshot": case_snapshot,
        "problems": problems_out,
        "globalWarnings": global_warnings,
        "reviewRequired": True,
        "review": {"status": "pending_clinician_review", "reviewer": None, "reviewedAt": None},
        "provenance": {
            "planVersion": PLAN_VERSION,
            "drugDb": getattr(settings, "drug_db_name", "clinical_drugs"),
            "lxpVersion": (manifest or {}).get("lxpVersion"),
            "snapshotDate": (manifest or {}).get("snapshotDate"),
            "ingestedAt": (manifest or {}).get("ingestedAt"),
            "ruleReviewRequired": review_required,
        },
    }

    # Step 10 — deterministic plan verifier.
    issues = plan_verifier.verify_plan(
        plan,
        canonical_ids=canonical_ids,
        resolver=resolver,
        dose_rules=verification_dose_rules,
        interactions=verification_interactions,
        lxp_interactions=verification_lxp,
        names_by_id=names_by_id,
        rule_review_required=review_required,
    )
    plan["verification"] = {"passed": not issues, "issues": issues}
    if issues:
        plan["globalWarnings"].append(
            f"Plan verifier reported {len(issues)} issue(s); the plan stays draft_requires_review."
        )

    # Step 11 — deterministic rendering (no LLM narration).
    plan["renderedText"] = render_plan_text(plan)
    return plan
