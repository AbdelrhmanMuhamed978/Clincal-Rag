"""Drug-aware generation context builder (evidence classes kept separate).

This builder never changes the guideline-only composer contract: when no drug
evidence exists it returns the guideline context untouched. When
``DRUG_KB_ALLOW_EXTERNAL_LLM=false`` or ``INFERENCE_MODE=on_prem`` proprietary
monograph/5MCC text is never sent to an external provider — a deterministic
structured summary is produced instead.
"""
from __future__ import annotations

from typing import Any

from app.core.config import get_settings

BLOCK_LABELS = {
    "guideline": "[GUIDELINE VERIFIED]",
    "drug_label": "[DRUG LABEL — UNREVIEWED/APPROVED]",
    "ddi": "[DDI SCREEN — DDI/LXP/UNKNOWN]",
    "local_product": "[LOCAL PRODUCT (EG) — AVAILABILITY ONLY]",
    "checklist": "[5MCC CHECKLIST — NOT GUIDELINE]",
    "calculator": "[CALCULATOR — DETERMINISTIC]",
}

CITATION_RULES = (
    "Cite exact IDs for every fact (C1, lxp:<doc>, ddi:<pair>, cco:<condition>). "
    "Never invent doses, units or frequencies. 'unknown / not found != safe'. "
    "Unreviewed dose rules are reference only."
)


def external_drug_text_allowed(settings: Any | None = None) -> bool:
    """License/PHI egress gate for proprietary drug text."""
    settings = settings or get_settings()
    if str(getattr(settings, "inference_mode", "hybrid")) == "on_prem":
        return False
    return bool(getattr(settings, "drug_kb_allow_external_llm", False))


def _fmt_sections(sections: list[dict[str, Any]], *, include_text: bool) -> list[str]:
    lines: list[str] = []
    for section in sections:
        header = (
            f"- {section.get('source')}:{section.get('sourceDocId')} "
            f"[{section.get('sectionLabel')}; {section.get('population')}; "
            f"{section.get('reviewStatus', 'unreviewed')}]"
        )
        lines.append(header)
        if include_text:
            lines.append(str(section.get("text") or ""))
    return lines


def build_drug_context(
    *,
    guideline_items: list[dict[str, Any]] | None = None,
    drug_sections: list[dict[str, Any]] | None = None,
    ddi_screen: dict[str, Any] | None = None,
    products: dict[str, Any] | None = None,
    checklists: dict[str, Any] | None = None,
    calculators: list[dict[str, Any]] | None = None,
    for_external_llm: bool = False,
) -> dict[str, Any]:
    """Return labeled context blocks plus a deterministic summary.

    ``blocks`` are safe to show to a clinician. ``promptText`` is what may be
    sent to a model: when proprietary text is not allowed to leave the
    environment it contains only the deterministic structured summary.
    """
    settings = get_settings()
    allow_text = external_drug_text_allowed(settings) or not for_external_llm
    blocks: list[dict[str, Any]] = []
    summary: list[str] = []

    for item in guideline_items or []:
        blocks.append(
            {
                "label": BLOCK_LABELS["guideline"],
                "text": str(item.get("text") or ""),
                "citation": item.get("citation") or item.get("id"),
            }
        )
    if guideline_items:
        summary.append(f"Guideline verified items: {len(guideline_items)}")

    if drug_sections:
        blocks.append(
            {
                "label": BLOCK_LABELS["drug_label"],
                "lines": _fmt_sections(drug_sections, include_text=True),
            }
        )
        labels = sorted({str(s.get("sectionLabel")) for s in drug_sections})
        summary.append(
            f"Drug label sections ({len(drug_sections)}): " + ", ".join(labels[:12])
        )
        for section in drug_sections[:20]:
            summary.append(
                f"  - {section.get('source')}:{section.get('sourceDocId')} "
                f"{section.get('sectionLabel')} ({section.get('reviewStatus', 'unreviewed')})"
            )

    if ddi_screen:
        lines: list[str] = []
        for pair in ddi_screen.get("pairs") or []:
            lines.append(
                f"- {pair.get('pairKey')}: {pair.get('status')} "
                f"(sources: {', '.join(pair.get('foundIn') or []) or 'none'})"
            )
            for record in pair.get("records") or []:
                lines.append(
                    f"    ddi:{record.get('interactionId')} severity={record.get('severityLabel')} "
                    f"risk={record.get('riskRaw')}: {record.get('summary')}"
                )
        blocks.append({"label": BLOCK_LABELS["ddi"], "lines": lines})
        unknown = ddi_screen.get("unknownPairs") or []
        summary.append(
            f"DDI screen: {len(ddi_screen.get('pairs') or [])} pairs; "
            f"unknown_not_found={len(unknown)}; status={ddi_screen.get('status')}"
        )
        summary.extend(ddi_screen.get("warnings") or [])

    if products:
        lines = [
            f"- {p.get('name')} ({p.get('form')}; {p.get('price')} {p.get('currency', 'EGP')}; "
            f"snapshot {p.get('snapshotDate')})"
            for p in (products.get("products") or [])[:20]
        ]
        blocks.append({"label": BLOCK_LABELS["local_product"], "lines": lines})
        summary.append(f"Local EG products: {products.get('count', 0)} (catalog snapshot, not a quote)")

    if checklists:
        lines = []
        for plan in checklists.get("plans") or []:
            lines.append(f"- cco:{plan.get('conditionId')} {plan.get('name')}")
        blocks.append({"label": BLOCK_LABELS["checklist"], "lines": lines})
        summary.append(f"5MCC checklists: {checklists.get('count', 0)} (plan-checklist-only)")

    for calc in calculators or []:
        text = (
            f"{calc.get('calculator')}: status={calc.get('status')} "
            f"score={calc.get('score')} value={calc.get('value')} {calc.get('units')} "
            f"missing={calc.get('missing_fields')}"
        )
        blocks.append({"label": BLOCK_LABELS["calculator"], "text": text})
        summary.append(text)

    prompt_lines = list(summary)
    prompt_lines.append(CITATION_RULES)
    if allow_text:
        for block in blocks:
            if block.get("lines"):
                prompt_lines.append(block["label"])
                prompt_lines.extend(block["lines"])
    return {
        "blocks": blocks,
        "promptText": "\n".join(prompt_lines),
        "proprietaryTextIncluded": bool(allow_text and drug_sections),
        "deterministicSummary": "\n".join(summary),
        "citationRules": CITATION_RULES,
        "researchFlags": {
            "reranker_enabled": getattr(settings, "reranker_enabled", None),
            "verifier_enabled": getattr(settings, "verifier_enabled", None),
            "inference_mode": getattr(settings, "inference_mode", None),
            "drug_kb_enabled": getattr(settings, "drug_kb_enabled", None),
            "drug_kb_allow_external_llm": getattr(settings, "drug_kb_allow_external_llm", None),
        },
    }
