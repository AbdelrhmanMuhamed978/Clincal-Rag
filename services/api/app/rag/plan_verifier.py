"""Deterministic drug/plan atom verifier (Phase 2).

Separate from the guideline verifier (``pipeline.verify_item``): it checks a
structured treatment plan (schema in docs/drug-database-integration-plan.md §10)
or a single drug option against:

- canonical drug entities (``drug_entities`` / ``EntityResolver``),
- approved dose rules and their exact ``source.quote`` (via ``units.number_issues``),
- interaction records (``drug_interactions``) or LXP interaction evidence,
- the 5MCC/guideline separation rule (checklists are never guideline evidence),
- safety gates: a blocked gate may never be dropped or reported as cleared.

The verifier is pure and DB-free: callers inject the canonical id set,
dose-rule map and interaction records, so it runs in unit tests and can be
reused by the Phase 3 treatment-plan orchestrator.
"""
from __future__ import annotations

import re
from typing import Any

from app.rag import dose_rules as dose_rule_lib
from app.rag import units as unit_lib

SAFETY_STATUSES = {"cleared", "warning", "blocked"}
PLAN_STATUSES = {"draft_requires_review"}
CHECKLIST_SOURCES = {"5mcc", "checklist", "plan-checklist-only"}
GUIDELINE_FIELD_LABELS = {"guideline", "guideline_verified", "guideline verified"}
CATALOG_LABELS = {"gbx", "product", "local_product", "local product", "drug_product"}
INTERACTION_INCOMPLETE_TYPES = {"interaction_unknown", "interaction_screen_incomplete"}
_INTERACTION_INCOMPLETE_LOOKAHEAD = (
    r"(?!\s*(?:record|records|pair|pairs|data|entry|entries|reported|available))"
)
# Phrases that claim safety; "not evidence of safety" / "not safe" never match.
_UNSAFE_SAFE_CLAIM = re.compile(
    r"\b(?:is|are|appears?|seems?|considered?|deemed?|shown)\s+(?:to\s+be\s+)?safe\b"
    r"|\bsafe\s+to\s+(?:use|combine|co-?administer|give)\b"
    r"|\bno\s+(?:significant|clinically significant|relevant|known|potential|major|important)?"
    r"\s*(?:drug[- ]drug\s+|drug\s+)?interactions?\b"
    + _INTERACTION_INCOMPLETE_LOOKAHEAD
    + r"|\bno\s+interaction\s+(?:risk|concern|issue)\b",
    re.I,
)


def _gfr_basis_kind(basis: Any) -> str | None:
    """Normalise a GFR basis label to 'egfr' (mL/min/1.73 m²) or 'crcl' (mL/min)."""
    text = str(basis or "").strip().lower()
    if not text:
        return None
    if "1.73" in text or "egfr" in text or "ckd-epi" in text or "ckd_epi" in text:
        return "egfr"
    if "crcl" in text or "cockcroft" in text or "creatinine clearance" in text:
        return "crcl"
    if text in {"ml/min", "ml/min."}:
        return "crcl"
    return None


def _band_family(band: dict[str, Any]) -> str | None:
    unit = str(band.get("gfrUnit") or "").strip()
    if unit == "mL/min/1.73 m²":
        return "egfr"
    if unit == "mL/min":
        return "crcl"
    return None


def _option_screen_incomplete(option: dict[str, Any]) -> bool:
    if [value for value in option.get("interactionUnknowns") or [] if str(value).strip()]:
        return True
    if str(option.get("interactionScreenStatus") or "") == "blocked_missing_medications":
        return True
    for reason in option.get("safetyReasons") or []:
        if isinstance(reason, dict) and str(reason.get("type") or "") in INTERACTION_INCOMPLETE_TYPES:
            return True
    return False


def _option_claim_text(option: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("summary", "notes", "note", "rationale", "safetySummary", "interactionSummary"):
        value = option.get(key)
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, (list, tuple)):
            parts.extend(str(item) for item in value)
    for reason in option.get("safetyReasons") or []:
        if isinstance(reason, dict):
            parts.append(str(reason.get("detail") or ""))
            parts.append(str(reason.get("message") or ""))
    return " \n".join(part for part in parts if part)


def _issue(path: str, code: str, message: str) -> dict[str, str]:
    return {"path": path, "code": code, "message": message}


def _dose_text(dose: dict[str, Any]) -> str:
    parts = [
        str(dose.get("amount") or "").strip(),
        str(dose.get("unit") or "").strip(),
        str(dose.get("route") or "").strip(),
        str(dose.get("frequency") or "").strip(),
        str(dose.get("duration") or "").strip(),
    ]
    return " ".join(part for part in parts if part)


def _number_set(text: str) -> set[str]:
    import re

    return set(re.findall(r"\d+(?:\.\d+)?", text or ""))


def _unit_consistent(amount: Any, unit: str, quote: str) -> list[str]:
    """Every dose number must exist in the quote with a compatible unit."""
    return unit_lib.number_issues(f"{amount} {unit}".strip(), quote)


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def verify_dose_rule(rule: dict[str, Any]) -> list[dict[str, str]]:
    """Structural + numeric-provenance checks on one drug_dose_rules row."""
    issues: list[dict[str, str]] = []
    rule_id = str(rule.get("ruleId") or "<rule>")
    path = f"doseRule[{rule_id}]"
    source = rule.get("source") or {}
    quote = str(source.get("quote") or "")
    if not quote.strip():
        issues.append(_issue(path, "rule_quote_missing", "dose rule has no source.quote"))
        return issues
    review = rule.get("review") or {}
    if review.get("status") not in {"unreviewed", "pharmacist_approved", "rejected"}:
        issues.append(_issue(path, "rule_review_status", "dose rule has an invalid review.status"))
    population = rule.get("population") or {}
    if population.get("ageGroup") not in {"adult", "pediatric", "neonatal", "geriatric"}:
        issues.append(_issue(path, "rule_population", "dose rule has no valid population.ageGroup"))
    dose = rule.get("dose") or {}
    amount = dose.get("amount")
    unit = str(dose.get("unit") or "")
    if amount is None or not unit:
        issues.append(_issue(path, "rule_dose_missing", "dose rule has no dose amount/unit"))
    else:
        dose_text = _dose_text(
            {
                "amount": amount,
                "unit": unit,
                "frequency": rule.get("frequency"),
                "duration": rule.get("duration"),
            }
        )
        for problem in unit_lib.number_issues(dose_text, quote):
            issues.append(_issue(path, "rule_number_mismatch", problem))
        for problem in _unit_consistent(amount, unit, quote):
            if problem not in unit_lib.number_issues(dose_text, quote):
                issues.append(_issue(path, "rule_unit_mismatch", problem))
    quote_numbers = _number_set(quote)
    for field_name, value in (
        ("frequency", rule.get("frequency")),
        ("duration", rule.get("duration")),
        ("maxDose", (rule.get("maxDose") or {}).get("amount") if rule.get("maxDose") else None),
    ):
        if value and not _number_set(str(value)) <= quote_numbers:
            issues.append(
                _issue(path, "rule_number_mismatch", f"{field_name} number not in source.quote")
            )
    for band in rule.get("renalBands") or []:
        if band.get("gfrUnit") not in {"mL/min", "mL/min/1.73 m²"}:
            issues.append(
                _issue(path, "rule_gfr_unit", "renal band must state mL/min or mL/min/1.73 m²")
            )
        for value in (band.get("minGfr"), band.get("maxGfr")):
            if value is not None and str(value) not in quote_numbers:
                issues.append(
                    _issue(path, "rule_number_mismatch", "renal band threshold not in source.quote")
                )
        band_dose = str(band.get("dose") or "")
        if band_dose and not _number_set(band_dose) <= quote_numbers:
            issues.append(
                _issue(path, "rule_number_mismatch", "renal band dose number not in source.quote")
            )
    return issues


def _canonical_id(
    value: str | None,
    *,
    canonical_ids: set[str] | None,
    resolver: Any,
) -> str | None:
    """Resolve a drug id / display name to a canonical id (None when unknown)."""
    if not value:
        return None
    text = str(value).strip()
    if canonical_ids is not None and text in canonical_ids:
        return text
    if resolver is not None:
        result = resolver.resolve(text)
        if result.get("status") == "resolved" and result.get("drugId"):
            drug_id = str(result["drugId"])
            if canonical_ids is None or drug_id in canonical_ids:
                return drug_id
    return None


def _interaction_records_for(
    records: list[dict[str, Any]] | None,
    left: str,
    right: str,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    pair = {left, right}
    for record in records or []:
        involved = {str(record.get("objectDrugId") or ""), str(record.get("precipitantDrugId") or "")}
        if involved == pair:
            out.append(record)
    return out


def _lxp_supports(
    lxp_records: list[dict[str, Any]] | None,
    left: str,
    right: str,
    names: dict[str, list[str]],
) -> bool:
    """True when an LXP interaction section of one drug names the other."""
    for record in lxp_records or []:
        owner = str(record.get("drugId") or "")
        text = str(record.get("text") or "").lower()
        if not owner or not text:
            continue
        if owner == left:
            partner_names = names.get(right) or []
        elif owner == right:
            partner_names = names.get(left) or []
        else:
            continue
        if any(name and name in text for name in partner_names):
            return True
    return False


def verify_drug_option(
    option: dict[str, Any],
    *,
    path: str = "drugOption",
    canonical_ids: set[str] | None = None,
    resolver: Any = None,
    dose_rules: dict[str, dict[str, Any]] | None = None,
    interactions: list[dict[str, Any]] | None = None,
    lxp_interactions: list[dict[str, Any]] | None = None,
    names_by_id: dict[str, list[str]] | None = None,
    rule_review_required: bool = True,
    require_citations: bool = True,
) -> list[dict[str, str]]:
    """Verify one drug option row (canonical id, dose, interactions, safety)."""
    issues: list[dict[str, str]] = []
    dose_rules = dose_rules or {}
    names_by_id = names_by_id or {}

    drug_id = str(option.get("drugId") or "").strip()
    canonical = _canonical_id(drug_id, canonical_ids=canonical_ids, resolver=resolver)
    if not canonical:
        issues.append(
            _issue(path, "unknown_drug_entity", f"drug id “{drug_id or '?'}” is not a canonical entity")
        )
    display = str(option.get("displayName") or option.get("canonicalName") or "").strip()
    if display and resolver is not None:
        resolved = resolver.resolve(display)
        if resolved.get("status") != "resolved":
            issues.append(
                _issue(path, "unknown_drug_entity", f"display name “{display}” does not resolve to a canonical entity")
            )
        elif drug_id and resolved.get("drugId") != drug_id:
            issues.append(
                _issue(path, "drug_entity_mismatch", f"display name resolves to “{resolved.get('drugId')}”, not “{drug_id}”")
            )

    citations = [str(value) for value in option.get("citations") or [] if str(value).strip()]
    if require_citations and not citations:
        issues.append(_issue(path, "uncited_drug_row", "drug option has no citations"))
    if any(citation.lower().startswith("cco:") for citation in citations):
        issues.append(
            _issue(path, "checklist_citation_in_drug_row", "5MCC checklist citation used in a drug option")
        )
    if any(citation.lower().startswith("gbx:") for citation in citations):
        issues.append(
            _issue(
                path,
                "catalog_citation_in_drug_row",
                "GBX product-catalog citation used as a dosing citation in a drug option",
            )
        )

    # --- dose: approved rule + numeric provenance ---------------------------
    dose = option.get("dose")
    rule_id = str(option.get("doseRuleId") or "").strip()
    rule = dose_rules.get(rule_id) if rule_id else None
    if dose:
        if not rule_id:
            issues.append(_issue(path, "dose_without_rule", "dose has no doseRuleId"))
        elif rule is None:
            issues.append(_issue(path, "dose_rule_missing", f"dose rule “{rule_id}” not found"))
        else:
            review = (rule.get("review") or {}).get("status")
            if rule_review_required and review != "pharmacist_approved":
                issues.append(
                    _issue(path, "dose_rule_unapproved", f"dose rule “{rule_id}” is {review or 'unknown'}, not pharmacist_approved")
                )
            declared_review = option.get("doseRuleReview")
            if declared_review is not None and declared_review != review:
                issues.append(
                    _issue(path, "dose_rule_review_mismatch", "doseRuleReview does not match the rule record")
                )
            quote = str((rule.get("source") or {}).get("quote") or "")
            dose_text = _dose_text(dose)
            rule_dose = rule.get("dose") or {}
            expected_dose: dict[str, Any] = dict(rule_dose)
            band_text = str(dose.get("bandText") or "")
            if band_text:
                parsed_band = dose_rule_lib.parse_band_dose(band_text)
                if parsed_band:
                    expected_dose = {
                        "amount": parsed_band["amount"],
                        "unit": parsed_band["unit"],
                        "perKg": bool(parsed_band.get("perKg")),
                        "frequency": parsed_band.get("frequency"),
                        "duration": parsed_band.get("duration"),
                    }
            weight_based = bool(expected_dose.get("perKg")) or (
                not band_text and bool((rule.get("population") or {}).get("weightBased"))
            )
            expected_amount = _to_float(expected_dose.get("amount"))
            expected_unit = str(expected_dose.get("unit") or "").lower()
            computed = _to_float(dose.get("amount"))
            if weight_based:
                # Per-kg dose: the per-kg amount must be in the quote; the
                # computed total must equal that amount × documented weight.
                for problem in dose_rule_lib.dose_number_issues(
                    expected_dose.get("amount"),
                    str(expected_dose.get("unit") or ""),
                    quote,
                    per_kg=True,
                ):
                    issues.append(_issue(path, "dose_quote_mismatch", problem))
                weight = _to_float(dose.get("weightKg"))
                if (
                    weight is None
                    or weight <= 0
                    or expected_amount is None
                    or computed is None
                    or abs(computed - expected_amount * weight) > 1e-3
                ):
                    issues.append(
                        _issue(
                            path,
                            "dose_calculation_mismatch",
                            "weight-based dose must equal rule amount × documented weightKg",
                        )
                    )
            else:
                for problem in unit_lib.number_issues(dose_text, quote):
                    issues.append(_issue(path, "dose_quote_mismatch", problem))
            if dose.get("amount") is not None and expected_dose.get("amount") is not None:
                same_unit = str(dose.get("unit") or "").lower() == expected_unit
                if weight_based:
                    weight = _to_float(dose.get("weightKg"))
                    matches_rule = (
                        same_unit
                        and expected_amount is not None
                        and weight is not None
                        and computed is not None
                        and abs(computed - expected_amount * weight) <= 1e-3
                    )
                else:
                    matches_rule = same_unit and str(dose.get("amount")) == str(
                        expected_dose.get("amount")
                    )
                if not matches_rule:
                    # A renal band may carry a different dose for the same rule.
                    band_texts = " ".join(
                        str(b.get("dose") or "") for b in rule.get("renalBands") or []
                    )
                    if (
                        f"{dose.get('amount')} {dose.get('unit') or ''}".strip().lower()
                        not in band_texts.lower()
                    ):
                        issues.append(
                            _issue(path, "dose_rule_mismatch", "dose amount/unit does not match the selected rule")
                        )
            if dose.get("route") and rule.get("route"):
                if str(dose["route"]).strip().lower() != str(rule["route"]).strip().lower():
                    issues.append(_issue(path, "route_mismatch", "route does not match the selected rule"))
            expected_frequency = expected_dose.get("frequency") or rule.get("frequency")
            if dose.get("frequency") and expected_frequency:
                if (
                    str(dose["frequency"]).strip().lower()
                    != str(expected_frequency).strip().lower()
                ):
                    issues.append(
                        _issue(path, "frequency_mismatch", "frequency does not match the selected rule")
                    )
            expected_duration = expected_dose.get("duration") or rule.get("duration")
            if dose.get("duration") and expected_duration:
                if (
                    str(dose["duration"]).strip().lower()
                    != str(expected_duration).strip().lower()
                ):
                    issues.append(
                        _issue(path, "duration_mismatch", "duration does not match the selected rule")
                    )
            max_dose = rule.get("maxDose") or {}
            if max_dose.get("amount") and dose.get("amount") is not None:
                try:
                    if (
                        str(dose.get("unit") or "").lower() == str(max_dose.get("unit") or "").lower()
                        and float(dose["amount"]) > float(str(max_dose["amount"]).split("-")[0])
                    ):
                        issues.append(_issue(path, "max_dose_exceeded", "dose exceeds the rule maxDose"))
                except (TypeError, ValueError):
                    pass

    # --- interactions --------------------------------------------------------
    for index, interaction in enumerate(option.get("interactions") or []):
        ipath = f"{path}.interactions[{index}]"
        if not isinstance(interaction, dict):
            continue
        partner_raw = str(interaction.get("with") or interaction.get("drugId") or "").strip()
        partner = _canonical_id(partner_raw, canonical_ids=canonical_ids, resolver=resolver)
        if not partner:
            issues.append(
                _issue(ipath, "unknown_drug_entity", f"interaction partner “{partner_raw or '?'}” is not a canonical entity")
            )
            continue
        records = _interaction_records_for(interactions, drug_id, partner)
        if not records and not _lxp_supports(lxp_interactions, drug_id, partner, names_by_id):
            issues.append(
                _issue(ipath, "interaction_not_found", f"interaction {drug_id} + {partner} not found in drug_interactions or LXP")
            )
            continue
        severity = interaction.get("severity")
        if records and severity and str(severity).lower() not in {
            str(record.get("severityLabel") or "").lower() for record in records
        }:
            issues.append(
                _issue(ipath, "interaction_severity_mismatch", "interaction severity does not match the record")
            )
        if interaction.get("source") and str(interaction["source"]).lower().startswith("ddi") and not records:
            issues.append(
                _issue(ipath, "interaction_source_mismatch", "interaction claims a DDI source but no DDI record exists")
            )

    # --- GFR basis vs renal-band unit family --------------------------------
    gfr = option.get("gfr")
    if rule is not None and isinstance(gfr, dict):
        basis = _gfr_basis_kind(gfr.get("basis") or gfr.get("unit"))
        bands = [band for band in rule.get("renalBands") or [] if isinstance(band, dict)]
        if basis and bands:
            families = {_band_family(band) for band in bands}
            if basis not in families:
                present = sorted(family for family in families if family) or ["unknown"]
                issues.append(
                    _issue(
                        path,
                        "gfr_unit_mismatch",
                        f"renal bands use {present} but the plan documents {basis}",
                    )
                )

    # --- safety gates --------------------------------------------------------
    status = str(option.get("safetyStatus") or "").strip().lower()
    reasons = [reason for reason in option.get("safetyReasons") or [] if isinstance(reason, dict)]
    blocked = [reason for reason in reasons if str(reason.get("status") or "").lower() == "blocked"]
    if status not in SAFETY_STATUSES:
        issues.append(_issue(path, "invalid_safety_status", f"invalid safetyStatus “{status or '?'}”"))
    if blocked and status != "blocked":
        issues.append(
            _issue(path, "blocked_gate_dropped", "a blocked safety gate is present but safetyStatus is not blocked")
        )
    if status == "blocked" and not blocked:
        issues.append(
            _issue(path, "blocked_without_reason", "safetyStatus is blocked without a blocked safety reason")
        )

    # --- unknown / missing-medication screen must never be summarized as safe
    if _option_screen_incomplete(option):
        claim = _UNSAFE_SAFE_CLAIM.search(_option_claim_text(option))
        if claim:
            issues.append(
                _issue(
                    path,
                    "unsafe_interaction_summary",
                    "interaction screen is incomplete/unknown but text claims safety: "
                    f"“{claim.group(0)}”",
                )
            )
    return issues


def verify_plan(
    plan: dict[str, Any],
    *,
    canonical_ids: set[str] | None = None,
    resolver: Any = None,
    dose_rules: dict[str, dict[str, Any]] | None = None,
    interactions: list[dict[str, Any]] | None = None,
    lxp_interactions: list[dict[str, Any]] | None = None,
    names_by_id: dict[str, list[str]] | None = None,
    rule_review_required: bool = True,
) -> list[dict[str, str]]:
    """Verify a full structured treatment plan (draft) — returns all issues."""
    issues: list[dict[str, str]] = []
    status = str(plan.get("status") or "")
    if status not in PLAN_STATUSES:
        issues.append(
            _issue("status", "plan_not_draft", f"plan status must be draft_requires_review, got “{status or '?'}”")
        )
    any_incomplete_screen = False
    for p_index, problem in enumerate(plan.get("problems") or []):
        ppath = f"problems[{p_index}]"
        for e_index, evidence in enumerate(problem.get("guidelineEvidence") or []):
            epath = f"{ppath}.guidelineEvidence[{e_index}]"
            if not isinstance(evidence, dict):
                continue
            label = str(evidence.get("label") or evidence.get("source") or "").strip().lower()
            citation = str(evidence.get("citation") or "").strip().lower()
            if (
                label in CHECKLIST_SOURCES
                or label in {"5mcc checklist", "5mcc checklist — not guideline"}
                or citation.startswith("cco:")
                or "5mcc" in label
            ):
                issues.append(
                    _issue(epath, "checklist_in_guideline", "5MCC checklist item cited as guideline evidence")
                )
            if (
                label in CATALOG_LABELS
                or "gbx" in label
                or "local product" in label
                or citation.startswith(("gbx:", "drug:"))
            ):
                issues.append(
                    _issue(
                        epath,
                        "catalog_in_guideline",
                        "GBX product catalog or drug-entity id cited as guideline evidence",
                    )
                )
        problem_incomplete = False
        for o_index, option in enumerate(problem.get("drugOptions") or []):
            opath = f"{ppath}.drugOptions[{o_index}]"
            if not isinstance(option, dict):
                continue
            if _option_screen_incomplete(option):
                problem_incomplete = True
                any_incomplete_screen = True
            issues.extend(
                verify_drug_option(
                    option,
                    path=opath,
                    canonical_ids=canonical_ids,
                    resolver=resolver,
                    dose_rules=dose_rules,
                    interactions=interactions,
                    lxp_interactions=lxp_interactions,
                    names_by_id=names_by_id,
                    rule_review_required=rule_review_required,
                )
            )
        if problem_incomplete:
            summary = problem.get("safetySummary")
            summary_text = (
                " \n".join(str(item) for item in summary)
                if isinstance(summary, (list, tuple))
                else str(summary or "")
            )
            claim = _UNSAFE_SAFE_CLAIM.search(summary_text)
            if claim:
                issues.append(
                    _issue(
                        f"{ppath}.safetySummary",
                        "unsafe_interaction_summary",
                        "interaction screen is incomplete/unknown but the problem summary claims safety: "
                        f"“{claim.group(0)}”",
                    )
                )
        for c_index, item in enumerate(problem.get("planChecklist") or []):
            cpath = f"{ppath}.planChecklist[{c_index}]"
            if not isinstance(item, dict):
                continue
            source = str(item.get("source") or "").strip().lower()
            use = str(item.get("use") or "").strip().lower()
            if source not in CHECKLIST_SOURCES or use not in {"checklist-only", "plan-checklist-only"}:
                issues.append(
                    _issue(cpath, "checklist_unlabelled", "5MCC item must be labelled source=5MCC and use=checklist-only")
                )
    if any_incomplete_screen:
        global_text = " \n".join(str(item) for item in plan.get("globalWarnings") or [])
        claim = _UNSAFE_SAFE_CLAIM.search(global_text)
        if claim:
            issues.append(
                _issue(
                    "globalWarnings",
                    "unsafe_interaction_summary",
                    "interaction screen is incomplete/unknown but global warnings claim safety: "
                    f"“{claim.group(0)}”",
                )
            )
    return issues
