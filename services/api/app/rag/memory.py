"""Pinned conversation memory.

Structured facts extracted from the conversation are authoritative. A rolling
summary is supplementary and may be incomplete; it never overrides a pin.
This module is deterministic and does not call the LLM.
"""
from __future__ import annotations

import re
from typing import Any

from app.rag import facts as F

CATEGORY_ORDER = ["demographics", "conditions", "allergies", "medications", "labs", "decisions"]
CATEGORY_LABELS = {
    "demographics": "Demographics",
    "conditions": "Conditions",
    "allergies": "Allergies",
    "medications": "Medications",
    "labs": "Labs",
    "decisions": "Key decisions",
}
SCALAR_KEYS = {"age", "sex", "pregnant", "weight"}
LAB_PATTERNS = {
    "hb": (r"\b(?:hb|hgb|hemoglobin|haemoglobin)\s*[:=]?\s*(\d+(?:\.\d+)?)", "Haemoglobin", "g/dL"),
    "wbc": (r"\b(?:tlc|wbc|wcc)\s*[:=]?\s*([\d,]+(?:\.\d+)?)", "WBC", "×10³/µL"),
    "platelets": (r"\b(?:plt|platelets?)\s*[:=]?\s*([\d,]+(?:\.\d+)?)", "Platelets", "×10³/µL"),
    "creatinine": (r"\b(?:srcr|s\.?\s?cr|creatinine)\s*[:=]?\s*(\d+(?:\.\d+)?)", "Creatinine", "mg/dL"),
    "potassium": (r"\b(?:k|potassium)\s*[:=]\s*(\d+(?:\.\d+)?)", "Potassium", "mmol/L"),
    "magnesium": (r"\b(?:mg|magnesium)\s*[:=]\s*(\d+(?:\.\d+)?)", "Magnesium", "mg/dL"),
    "calcium": (r"\b(?:ca|calcium)\s*[:=]\s*(\d+(?:\.\d+)?)", "Calcium", "mg/dL"),
    "albumin": (r"\balbumin\s*[:=]?\s*(\d+(?:\.\d+)?)", "Albumin", "g/dL"),
    "alt": (r"\balt\s*[:=]?\s*(\d+)", "ALT", "U/L"),
    "ast": (r"\bast\s*[:=]?\s*(\d+)", "AST", "U/L"),
    "bilirubin": (r"\b(?:t\.?\s?bil(?:irubin)?|total bilirubin)\s*[:=]?\s*(\d+(?:\.\d+)?)", "Bilirubin", "mg/dL"),
    "sodium": (r"\b(?:na|sodium)\s*[:=]\s*(\d+(?:\.\d+)?)", "Sodium", "mmol/L"),
    "bicarbonate": (r"\b(?:hco3|bicarbonate|bicarb)\s*[:=]\s*(\d+(?:\.\d+)?)", "Bicarbonate", "mmol/L"),
    "chloride": (r"\b(?:cl|chloride)\s*[:=]\s*(\d+(?:\.\d+)?)", "Chloride", "mmol/L"),
    "glucose": (r"\b(?:glucose|rbs|fbs)\s*[:=]\s*(\d+(?:\.\d+)?)", "Glucose", "mg/dL"),
    "lactate": (r"\blactate\s*[:=]\s*(\d+(?:\.\d+)?)", "Lactate", "mmol/L"),
    "inr": (r"\binr\s*[:=]\s*(\d+(?:\.\d+)?)", "INR", ""),
    "cd4": (r"\bcd4\s*[:=]?\s*(\d+(?:\.\d+)?)", "CD4", "cells/µL"),
    "phosphate": (r"\b(?:phosphate|po4)\s*[:=]\s*(\d+(?:\.\d+)?)", "Phosphate", "mg/dL"),
    "bun": (r"\b(?:bun|urea)\s*[:=]\s*(\d+(?:\.\d+)?)", "BUN", "mg/dL"),
}
CONDITION_PATTERNS = [
    re.compile(r"\bhistory of\s+([^.;\n]{3,90})", re.I),
    re.compile(r"\bknown\s+(?:case of\s+)?([^.;\n]{3,90})", re.I),
    re.compile(r"\bdiagnosed with\s+([^.;\n]{3,90})", re.I),
    re.compile(r"\bdiagnosis(?:\s+is|\s+of)?\s*[:\-]?\s*([^.;\n]{3,90})", re.I),
    re.compile(r"\bpast medical history\s*[:\-]\s*([^.;\n]{3,120})", re.I),
    re.compile(r"\bactive problems?\s*[:\-]\s*([^.;\n]{3,120})", re.I),
]
MED_WITH_DOSE = re.compile(
    r"\b([A-Z][a-z][A-Za-z0-9\-]{2,})\s+"
    r"(\d+(?:\.\d+)?\s*(?:mg|mcg|µg|g|units?|iu))\b"
    r"(?:\s+(?:(?:once|twice|three times)\s+(?:daily|a day)|od|bd|bid|tds|tid|qid|"
    r"daily|every\s+\d+\s+hours?|q\d+h))?",
    re.I,
)
DECISION_PATTERNS = [
    re.compile(
        r"\b(?:we (?:decided|chose|agreed|started|will start)|decided to|chose to|"
        r"started on|switched to|continue(?:d)? on|plan(?: is|:))\s+([^.\n]{3,180})",
        re.I,
    ),
]


def _fact(
    *,
    key: str,
    category: str,
    label: str,
    display: str,
    value: Any = None,
    confidence: str = "explicit",
    pinned_by: str = "auto",
    source_message_id: str | None = None,
) -> dict[str, Any]:
    return {
        "key": key,
        "category": category,
        "label": label,
        "value": value if value is not None else display,
        "display": display,
        "confidence": confidence,
        "pinnedBy": pinned_by,
        "sourceMessageId": source_message_id,
        "status": "active",
    }


def _clean(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip(" \t.;,")


def _split_conditions(value: str) -> list[str]:
    parts = re.split(r",|\band\b|;", value)
    return [_clean(part) for part in parts if 3 <= len(_clean(part)) <= 90]


def extract_facts(text: str, *, source_message_id: str | None = None) -> list[dict[str, Any]]:
    """Extract only facts the message states explicitly."""
    text = str(text or "")
    out: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(fact: dict[str, Any]) -> None:
        key = str(fact.get("key") or "").lower()
        if not key or key in seen:
            return
        seen.add(key)
        out.append(fact)

    age = re.search(r"\b(?:age\s*[:=]?\s*)?(\d{1,3})\s*(?:-?\s*y(?:ears?)?(?:\s*old)?|y/o|yo)\b", text, re.I)
    if age:
        add(
            _fact(
                key="age",
                category="demographics",
                label="Age",
                display=f"{int(age.group(1))} years",
                value=int(age.group(1)),
                source_message_id=source_message_id,
            )
        )
    sex = re.search(r"\b(female|woman|male|man)\b", text, re.I)
    if sex:
        value = "Female" if sex.group(1).lower() in {"female", "woman"} else "Male"
        add(
            _fact(
                key="sex",
                category="demographics",
                label="Sex",
                display=value,
                value=value,
                source_message_id=source_message_id,
            )
        )
    pregnancy = re.search(r"\b(pregnant|pregnancy|postpartum)\b", text, re.I)
    if pregnancy:
        value = "Postpartum" if pregnancy.group(1).lower() == "postpartum" else "Pregnant"
        add(
            _fact(
                key="pregnant",
                category="demographics",
                label="Pregnancy",
                display=value,
                value=value,
                source_message_id=source_message_id,
            )
        )
    weight = re.search(r"\b(\d{2,3}(?:\.\d+)?)\s*kg\b", text, re.I)
    if weight:
        add(
            _fact(
                key="weight",
                category="demographics",
                label="Weight",
                display=f"{weight.group(1)} kg",
                value=float(weight.group(1)),
                source_message_id=source_message_id,
            )
        )

    allergy = re.search(r"\ballerg(?:y|ies)\s*(?:to|:)?\s*([^.;\n]+)", text, re.I)
    if allergy:
        value = _clean(allergy.group(1))
        if value:
            add(
                _fact(
                    key=f"allergy:{value.lower()}",
                    category="allergies",
                    label="Allergy",
                    display=value,
                    source_message_id=source_message_id,
                )
            )
    if re.search(r"\b(?:nkda|no known (?:drug )?allergies|no allergies)\b", text, re.I):
        add(
            _fact(
                key="allergy:none",
                category="allergies",
                label="Allergies",
                display="No known allergies",
                source_message_id=source_message_id,
            )
        )

    for pattern in CONDITION_PATTERNS:
        for match in pattern.finditer(text):
            for condition in _split_conditions(match.group(1)):
                if len(condition.split()) > 12:
                    continue
                add(
                    _fact(
                        key=f"condition:{condition.lower()}",
                        category="conditions",
                        label="Condition",
                        display=condition,
                        source_message_id=source_message_id,
                    )
                )

    for med in F.find_meds(text):
        display = str(med.get("generic") or med.get("input") or "")
        if not display:
            continue
        add(
            _fact(
                key=f"medication:{display.lower()}",
                category="medications",
                label="Medication",
                display=display,
                confidence=med.get("confidence") or "exact",
                source_message_id=source_message_id,
            )
        )
    for match in MED_WITH_DOSE.finditer(text):
        name = _clean(match.group(1))
        dose = _clean(match.group(2))
        display = f"{name} {dose}"
        add(
            _fact(
                key=f"medication:{name.lower()}",
                category="medications",
                label="Medication",
                display=display,
                source_message_id=source_message_id,
            )
        )

    for key, (lab_pattern, label, unit) in LAB_PATTERNS.items():
        lab_match = re.search(lab_pattern, text, re.I)
        if not lab_match:
            continue
        raw = lab_match.group(1).replace(",", "")
        try:
            number = float(raw)
        except ValueError:
            continue
        if key in {"wbc", "platelets"} and number >= 1000:
            number = number / 1000
        display = f"{label} {number:g}" + (f" {unit}" if unit else "")
        add(
            _fact(
                key=f"lab:{key}",
                category="labs",
                label=label,
                display=display,
                value=number,
                source_message_id=source_message_id,
            )
        )

    for pattern in DECISION_PATTERNS:
        for match in pattern.finditer(text):
            value = _clean(match.group(1))
            if not value:
                continue
            add(
                _fact(
                    key=f"decision:{value.lower()[:100]}",
                    category="decisions",
                    label="Decision",
                    display=value,
                    source_message_id=source_message_id,
                )
            )
    return out


def merge_facts(
    existing: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
    *,
    timestamp: Any,
) -> list[dict[str, Any]]:
    """Merge facts without dropping conflicts.

    Scalar values supersede older active values, which remain stored with
    status=superseded. User-pinned facts are never overwritten automatically.
    """
    facts = [dict(fact) for fact in existing if isinstance(fact, dict)]
    active: dict[str, dict[str, Any]] = {
        str(fact.get("key")): fact
        for fact in facts
        if fact.get("status", "active") == "active"
    }
    for fact in incoming:
        if not isinstance(fact, dict) or not fact.get("key"):
            continue
        fact = dict(fact)
        fact.setdefault("status", "active")
        fact["updatedAt"] = timestamp
        key = str(fact["key"])
        current = active.get(key)
        if current and current.get("pinnedBy") == "user" and fact.get("pinnedBy") != "user":
            continue
        scalar = fact.get("category") in {"demographics", "labs"} or key in SCALAR_KEYS
        if current and not scalar:
            continue
        if current and scalar:
            if str(current.get("display") or "").lower() == str(fact.get("display") or "").lower():
                current["updatedAt"] = timestamp
                current["sourceMessageId"] = fact.get("sourceMessageId")
                continue
            current["status"] = "superseded"
            current["supersededAt"] = timestamp
        facts.append(fact)
        active[key] = fact
    # Keep the history bounded but never lose the current active facts.
    superseded = [fact for fact in facts if fact.get("status") == "superseded"]
    current_facts = [fact for fact in facts if fact.get("status") != "superseded"]
    if len(superseded) > 80:
        superseded = superseded[-80:]
    return current_facts + superseded


def active_facts(facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = [fact for fact in facts if isinstance(fact, dict) and fact.get("status", "active") == "active"]
    order = {category: index for index, category in enumerate(CATEGORY_ORDER)}
    return sorted(
        items,
        key=lambda fact: (
            order.get(str(fact.get("category")), 99),
            str(fact.get("label") or ""),
        ),
    )


def memory_context(facts: list[dict[str, Any]], *, max_chars: int = 2600) -> str:
    active = active_facts(facts)
    if not active:
        return ""
    grouped: dict[str, list[str]] = {}
    for fact in active:
        category = str(fact.get("category") or "other")
        display = _clean(fact.get("display") or "")
        if not display:
            continue
        grouped.setdefault(category, []).append(display)
    lines = ["Pinned case memory (authoritative; latest active values):"]
    for category in CATEGORY_ORDER:
        values = grouped.get(category)
        if not values:
            continue
        lines.append(f"- {CATEGORY_LABELS[category]}: " + "; ".join(values))
    text = "\n".join(lines)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 20].rsplit(";", 1)[0] + "\n- (truncated)"


def conflicts(facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return active values that replaced an earlier different value."""
    out: list[dict[str, Any]] = []
    for fact in facts:
        if fact.get("status") != "active":
            continue
        key = str(fact.get("key") or "")
        previous = [
            item
            for item in facts
            if str(item.get("key") or "") == key
            and item.get("status") == "superseded"
            and str(item.get("display") or "").lower()
            != str(fact.get("display") or "").lower()
        ]
        if previous:
            out.append(
                {
                    "key": key,
                    "current": fact.get("display"),
                    "earlier": [item.get("display") for item in previous[-5:]],
                }
            )
    return out
