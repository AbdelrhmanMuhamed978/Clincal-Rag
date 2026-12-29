"""Deterministic dose-rule selection and dose calculation (Phase 3).

Pure module: no database access, no LLM. Only ``pharmacist_approved`` rules
are eligible. A missing weight or renal function never produces a guessed
dose: the result is a ``status`` with ``dose: None`` and an explicit reason.
"""
from __future__ import annotations

import re
from typing import Any

from app.rag import units as unit_lib

APPROVED_STATUS = "pharmacist_approved"
AGE_GROUPS = {"adult", "pediatric", "neonatal", "geriatric"}

RENAL_MENTION_RE = re.compile(
    r"\b(?:renal|crcl|creatinine clearance|egfr|gfr|kidney|dialysis)\b", re.I
)
RENAL_UNPARSED_WARNING = (
    "Source quote mentions renal dosing/dialysis but no renal band was parsed; renal "
    "function must be confirmed before dosing — an unparsed band must never be read "
    "as 'no renal adjustment required'."
)


def renal_bands_unparsed(rule: dict[str, Any] | None) -> bool:
    """True when the rule quote mentions renal dosing but carries no parsed band."""
    if not rule:
        return False
    if rule.get("renalBands"):
        return False
    quote = str((rule.get("source") or {}).get("quote") or "")
    return bool(RENAL_MENTION_RE.search(quote))

_ROUTE_ALIASES = {
    "po": "oral",
    "p.o.": "oral",
    "by mouth": "oral",
    "orally": "oral",
    "oral": "oral",
    "iv": "intravenous",
    "i.v.": "intravenous",
    "intravenous": "intravenous",
    "im": "intramuscular",
    "i.m.": "intramuscular",
    "intramuscular": "intramuscular",
    "sc": "subcutaneous",
    "s.c.": "subcutaneous",
    "subcut": "subcutaneous",
    "subcutaneous": "subcutaneous",
    "inhaled": "inhaled",
    "inhalation": "inhaled",
    "nebulized": "inhaled",
    "topical": "topical",
    "transdermal": "topical",
    "rectal": "rectal",
    "pr": "rectal",
    "p.r.": "rectal",
    "ophthalmic": "ophthalmic",
}

_AGE_ALIASES = {
    "adult": "adult",
    "adults": "adult",
    "pediatric": "pediatric",
    "paediatric": "pediatric",
    "child": "pediatric",
    "children": "pediatric",
    "neonatal": "neonatal",
    "neonate": "neonatal",
    "neonates": "neonatal",
    "geriatric": "geriatric",
    "elderly": "geriatric",
    "older adult": "geriatric",
}

_INDICATION_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "without",
    "of",
    "in",
    "to",
    "or",
    "a",
    "an",
    "patients",
    "patient",
    "treatment",
    "therapy",
    "dose",
    "dosing",
    "adult",
    "adults",
    "pediatric",
}

_BAND_DOSE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(mg|mcg|µg|g|units?|iu|meq|mmol|ml)\b", re.I
)
_BAND_FREQ_RE = re.compile(
    r"(every\s+\d+(?:\s*(?:-|to)\s*\d+)?\s*(?:hours?|hrs?|h)\b|"
    r"once\s+(?:daily|a\s+day|per\s+day)|twice\s+daily|"
    r"three\s+times\s+daily|four\s+times\s+daily|"
    r"daily|every\s+other\s+day|q\d+\s*h\b|"
    r"q\.?d\.?|b\.?i\.?d\.?|t\.?i\.?d\.?|q\.?i\.?d\.?)",
    re.I,
)
_BAND_DURATION_RE = re.compile(
    r"for\s+\d+(?:\s*(?:-|to)\s*\d+)?\s*(?:days?|weeks?|months?)\b", re.I
)


def normalize_route(route: str | None) -> str | None:
    if not route:
        return None
    text = " ".join(str(route).strip().lower().split())
    return _ROUTE_ALIASES.get(text, text) if text else None


def normalize_age_group(age_group: str | None) -> str | None:
    if not age_group:
        return None
    text = " ".join(str(age_group).strip().lower().split())
    return _AGE_ALIASES.get(text, text) if text else None


def normalize_gfr_basis(basis: str | None) -> str | None:
    """Map a GFR basis label to the matching band unit family."""
    if not basis:
        return None
    text = str(basis).strip().lower()
    if any(token in text for token in ("egfr", "ckd-epi", "ckd_epi", "mdrd", "1.73")):
        return "egfr"
    if any(token in text for token in ("crcl", "cockcroft", "creatinine clearance")):
        return "crcl"
    return None


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z]{3,}", str(text or "").lower())
        if token not in _INDICATION_STOPWORDS
    }


def _indication_kind(rule_indication: str | None, requested: str | None) -> str:
    """match / generic / unknown / mismatch for a rule's indication."""
    if not rule_indication:
        return "generic"
    if not requested:
        return "unknown"
    rule_text = " ".join(str(rule_indication).lower().split())
    wanted = " ".join(str(requested).lower().split())
    if rule_text in wanted or wanted in rule_text:
        return "match"
    if _tokens(rule_text) & _tokens(wanted):
        return "match"
    return "mismatch"


def _age_matches(requested: str | None, rule_age: str | None) -> bool:
    rule_value = normalize_age_group(rule_age) or "adult"
    wanted = normalize_age_group(requested) or "adult"
    if wanted in {"adult", "geriatric"}:
        return rule_value in {"adult", "geriatric"}
    return rule_value == wanted


def _band_family(band: dict[str, Any]) -> str | None:
    unit = str(band.get("gfrUnit") or "").lower()
    if "1.73" in unit:
        return "egfr"
    if "ml/min" in unit:
        return "crcl"
    return None


def band_for(
    rule: dict[str, Any],
    gfr_ml_min: float | None,
    gfr_basis: str | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Select the renal band for a rule; returns (band, problem)."""
    bands = rule.get("renalBands") or []
    if not bands:
        return None, None
    if gfr_ml_min is None:
        return None, "renal_function_required"
    try:
        value = float(gfr_ml_min)
    except (TypeError, ValueError):
        return None, "renal_function_required"
    basis = normalize_gfr_basis(gfr_basis)
    for band in bands:
        family = _band_family(band)
        if basis and family and basis != family:
            continue
        minimum = band.get("minGfr")
        maximum = band.get("maxGfr")
        if minimum is not None and value < float(minimum):
            continue
        # Upper bound is exclusive so adjacent bands (30-50, 50-80) never overlap.
        if maximum is not None and value >= float(maximum):
            continue
        return band, None
    return None, "no_matching_renal_band"


def select_rule(
    rules: list[dict[str, Any]] | None,
    *,
    drug_id: str | None = None,
    age_group: str | None = None,
    route: str | None = None,
    indication: str | None = None,
    gfr_ml_min: float | None = None,
    gfr_basis: str | None = None,
) -> dict[str, Any]:
    """Select the best matching APPROVED dose rule deterministically."""
    all_rules = list(rules or [])
    if drug_id:
        all_rules = [rule for rule in all_rules if str(rule.get("drugId")) == str(drug_id)]
    approved = [
        rule
        for rule in all_rules
        if (rule.get("review") or {}).get("status") == APPROVED_STATUS
    ]
    unapproved_count = len(all_rules) - len(approved)
    if not approved:
        return {
            "status": "no_approved_rule",
            "rule": None,
            "band": None,
            "score": 0,
            "reason": "No pharmacist_approved dose rule exists for this drug.",
            "unapprovedCandidates": unapproved_count,
            "warnings": [],
        }

    wanted_route = normalize_route(route)
    wanted_age = normalize_age_group(age_group)
    scored: list[tuple[int, str, dict[str, Any], dict[str, Any] | None]] = []
    saw_renal_required = False
    saw_no_band = False
    saw_indication_mismatch = False
    for rule in approved:
        if not _age_matches(wanted_age, (rule.get("population") or {}).get("ageGroup")):
            continue
        rule_route = normalize_route(rule.get("route"))
        if wanted_route and rule_route and rule_route != wanted_route:
            continue
        kind = _indication_kind(rule.get("indication"), indication)
        if kind == "mismatch":
            saw_indication_mismatch = True
            continue
        band, problem = band_for(rule, gfr_ml_min, gfr_basis)
        if problem == "renal_function_required":
            saw_renal_required = True
            continue
        if problem == "no_matching_renal_band":
            saw_no_band = True
            continue
        score = 0
        score += {"match": 3, "generic": 1, "unknown": 0}[kind]
        if wanted_route and rule_route == wanted_route:
            score += 2
        elif wanted_route and not rule_route:
            score += 1
        if band is not None:
            score += 2
        scored.append((score, str(rule.get("ruleId") or ""), rule, band))

    if not scored:
        if saw_renal_required:
            status = "renal_function_required"
            reason = "A renal-banded rule exists but renal function (eGFR/CrCl) is missing."
        elif saw_no_band:
            status = "no_matching_renal_band"
            reason = "Renal function does not fall into any renal band of the approved rules."
        elif saw_indication_mismatch:
            status = "no_matching_rule"
            reason = "Approved rules exist but none matches the requested indication."
        else:
            status = "no_matching_rule"
            reason = "No approved rule matches population, route, indication and renal band."
        return {
            "status": status,
            "rule": None,
            "band": None,
            "score": 0,
            "reason": reason,
            "unapprovedCandidates": unapproved_count,
            "warnings": [],
        }

    scored.sort(key=lambda item: (-item[0], item[1]))
    score, _rule_id, best, band = scored[0]
    warnings: list[str] = []
    if band is not None and normalize_gfr_basis(gfr_basis) is None:
        warnings.append("GFR basis not stated: band selected by value only; confirm CrCl vs eGFR units.")
    if indication and _indication_kind(best.get("indication"), indication) == "unknown":
        warnings.append("Rule indication could not be matched to the requested indication.")
    if not indication and best.get("indication"):
        warnings.append("Rule is indication-specific but no indication was supplied; confirm it applies.")
    if wanted_route and not normalize_route(best.get("route")):
        warnings.append("Selected rule does not state a route; confirm the route.")
    renal_unparsed = renal_bands_unparsed(best)
    if renal_unparsed:
        warnings.append(RENAL_UNPARSED_WARNING)
    return {
        "status": "selected",
        "rule": best,
        "band": band,
        "score": score,
        "reason": None,
        "unapprovedCandidates": unapproved_count,
        "renalBandsUnparsed": renal_unparsed,
        "warnings": warnings,
    }


def _parse_max_amount(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    first = re.split(r"\s*(?:-|to)\s*", text)[0]
    try:
        return float(first)
    except ValueError:
        return None


def parse_band_dose(text: str) -> dict[str, Any] | None:
    """Parse a renal-band dose sentence deterministically; None when unclear."""
    if not text:
        return None
    if re.search(r"\d+(?:\.\d+)?\s*(?:-|to)\s*\d+(?:\.\d+)?", text):
        return None  # range dose: a single amount must be selected by a reviewer
    dose_match = _BAND_DOSE_RE.search(text)
    if not dose_match:
        return None
    tail = text[dose_match.end() : dose_match.end() + 8].lower()
    context = text[max(0, dose_match.start() - 16) : dose_match.end() + 8].lower()
    per_kg = tail.lstrip().startswith("/kg") or bool(re.search(r"per\s*kg|/\s*kg\b", context))
    freq_match = _BAND_FREQ_RE.search(text)
    dur_match = _BAND_DURATION_RE.search(text)
    return {
        "amount": float(dose_match.group(1)),
        "unit": dose_match.group(2).lower(),
        "perKg": per_kg,
        "frequency": freq_match.group(0).strip() if freq_match else None,
        "duration": dur_match.group(0).strip() if dur_match else None,
    }


def _format_amount(amount: Any) -> str:
    try:
        value = float(amount)
    except (TypeError, ValueError):
        return str(amount)
    if value.is_integer():
        return str(int(value))
    return f"{value:.3f}".rstrip("0").rstrip(".")


def dose_text(dose: dict[str, Any] | None) -> str:
    if not dose:
        return ""
    parts = [
        _format_amount(dose.get("amount")),
        str(dose.get("unit") or ""),
        str(dose.get("route") or ""),
        str(dose.get("frequency") or ""),
        str(dose.get("duration") or ""),
    ]
    return " ".join(part for part in parts if part)


def dose_number_issues(
    amount: Any, unit: str, quote: str, *, per_kg: bool = False
) -> list[str]:
    """Numeric + unit provenance for a rule amount (handles ``mg/kg`` forms)."""
    text = f"{_format_amount(amount)} {unit}".strip()
    if not per_kg:
        return unit_lib.number_issues(text, quote)
    slash = unit_lib.number_issues(f"{text}/kg", quote)
    if not slash:
        return []
    # Quotes may spell it "15 mg per kg"; accept only when that marker exists.
    marker = re.search(
        rf"(?<![\d.]){re.escape(_format_amount(amount))}\s*{re.escape(unit)}\s*(?:/|per)\s*kg\b",
        str(quote or ""),
        re.I,
    )
    if marker and not unit_lib.number_issues(text, quote):
        return []
    return slash


def calculate_dose(
    rule: dict[str, Any] | None,
    *,
    weight_kg: float | None = None,
    gfr_ml_min: float | None = None,
    gfr_basis: str | None = None,
) -> dict[str, Any]:
    """Compute a dose from one approved rule; never guesses missing inputs."""
    if not rule:
        return {
            "status": "no_approved_rule",
            "dose": None,
            "ruleId": None,
            "reviewStatus": None,
            "reasons": ["No dose rule selected."],
            "warnings": [],
        }
    rule_id = rule.get("ruleId")
    review_status = (rule.get("review") or {}).get("status")
    renal_unparsed = renal_bands_unparsed(rule)
    base: dict[str, Any] = {
        "ruleId": rule_id,
        "reviewStatus": review_status,
        "dose": None,
        "reasons": [],
        "warnings": [RENAL_UNPARSED_WARNING] if renal_unparsed else [],
        "renalBandsUnparsed": renal_unparsed,
    }
    if review_status != APPROVED_STATUS:
        return {
            **base,
            "status": "unapproved_rule",
            "reasons": [f"Dose rule is {review_status or 'unknown'}, not pharmacist_approved."],
        }

    dose = rule.get("dose") or {}
    amount = dose.get("amount")
    unit = str(dose.get("unit") or "").lower()
    quote = str((rule.get("source") or {}).get("quote") or "")
    if amount is None or not unit:
        return {**base, "status": "rule_incomplete", "reasons": ["Rule has no dose amount/unit."]}
    try:
        rule_amount = float(amount)
    except (TypeError, ValueError):
        return {**base, "status": "rule_incomplete", "reasons": ["Rule dose amount is not numeric."]}
    if not quote.strip():
        return {**base, "status": "rule_quote_missing", "reasons": ["Rule has no source.quote."]}
    amount_text = str(dose.get("amountText") or "")
    if re.search(r"\d+(?:\.\d+)?\s*(?:-|to)\s*\d+(?:\.\d+)?", amount_text):
        return {
            **base,
            "status": "range_dose_requires_selection",
            "reasons": [
                f"Rule dose is a range ({amount_text} {unit}); a single amount must be selected by a reviewer."
            ],
        }
    population = rule.get("population") or {}
    base_per_kg = bool(dose.get("perKg")) or bool(population.get("weightBased"))
    quote_issues = dose_number_issues(rule_amount, unit, quote, per_kg=base_per_kg)
    if quote_issues:
        return {
            **base,
            "status": "rule_quote_mismatch",
            "reasons": list(quote_issues),
        }

    frequency = rule.get("frequency")
    duration = rule.get("duration")
    route = rule.get("route")
    band_text = None
    band_per_kg = False
    band, problem = band_for(rule, gfr_ml_min, gfr_basis)
    if problem:
        reason = {
            "renal_function_required": "Renal function (eGFR/CrCl) is required for this rule's renal band.",
            "no_matching_renal_band": "Renal function does not fall into any band of this rule.",
        }[problem]
        return {**base, "status": problem, "reasons": [reason]}
    if band is not None:
        band_text = str(band.get("dose") or "")
        parsed = parse_band_dose(band_text)
        if parsed is None:
            return {
                **base,
                "status": "band_dose_unparsed",
                "reasons": ["Renal band dose text could not be parsed deterministically."],
                "bandText": band_text,
            }
        band_issues = dose_number_issues(
            parsed["amount"],
            parsed["unit"],
            quote,
            per_kg=bool(parsed.get("perKg")),
        )
        if band_issues:
            return {
                **base,
                "status": "rule_quote_mismatch",
                "reasons": list(band_issues),
                "bandText": band_text,
            }
        rule_amount = float(parsed["amount"])
        unit = str(parsed["unit"])
        band_per_kg = bool(parsed.get("perKg"))
        frequency = parsed.get("frequency") or frequency
        duration = parsed.get("duration") or duration

    if band is not None:
        per_kg = band_per_kg
    else:
        per_kg = base_per_kg
    computed_amount = rule_amount
    weight_value: float | None = None
    warnings: list[str] = list(base["warnings"])
    if per_kg:
        if weight_kg is None:
            return {
                **base,
                "status": "weight_required",
                "reasons": ["Weight-based rule requires a documented weight (kg)."],
            }
        try:
            weight_value = float(weight_kg)
        except (TypeError, ValueError):
            weight_value = 0.0
        if weight_value <= 0:
            return {
                **base,
                "status": "weight_required",
                "reasons": ["Documented weight is missing or not a positive number."],
            }
        computed_amount = round(rule_amount * weight_value, 3)
        basis = str(population.get("weightBasis") or "").lower()
        if basis in {"ideal", "adjusted"}:
            warnings.append(
                f"Rule is dosed per {basis} body weight; the supplied weight must be the {basis} weight."
            )

    max_dose = rule.get("maxDose") or {}
    if max_dose and max_dose.get("amount") is not None:
        max_amount = _parse_max_amount(max_dose.get("amount"))
        max_unit = str(max_dose.get("unit") or "").lower()
        if max_amount is not None and max_unit and max_unit != unit:
            warnings.append(
                f"maxDose unit ({max_unit}) differs from dose unit ({unit}); maximum not compared."
            )
        elif max_amount is not None and computed_amount > max_amount + 1e-9:
            return {
                **base,
                "status": "max_dose_exceeded",
                "reasons": [
                    f"Calculated dose {_format_amount(computed_amount)} {unit} exceeds "
                    f"maxDose {max_dose.get('amount')} {max_unit}."
                ],
                "calculatedAmount": computed_amount,
                "maxDose": {"amount": max_dose.get("amount"), "unit": max_unit},
                "warnings": warnings,
            }

    out_dose = {
        "amount": int(computed_amount) if float(computed_amount).is_integer() else computed_amount,
        "unit": unit,
        "route": route,
        "frequency": frequency,
        "duration": duration,
        "perKg": per_kg,
        "ruleAmount": rule_amount,
        "weightKg": weight_value,
        "bandText": band_text,
    }
    out_dose["text"] = dose_text(out_dose)
    return {
        **base,
        "status": "calculated",
        "dose": out_dose,
        "maxDose": (
            {"amount": max_dose.get("amount"), "unit": str(max_dose.get("unit") or "")}
            if max_dose
            else None
        ),
        "warnings": warnings,
    }
