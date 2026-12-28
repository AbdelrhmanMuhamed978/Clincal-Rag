"""Second-judge semantic entailment gate.

The deterministic verifier runs first and remains authoritative: it is the
only component allowed to admit an item. This gate sees already-verified
items and may only remove one when an independent judge cannot confirm that
the recommendation is fully entailed by its quoted passage.
"""
from __future__ import annotations

import json
import re

from app.core import metrics as METRICS
from app.core.config import get_settings
from app.core.logging import get_logger

log = get_logger(__name__)

GATE_PROMPT = """You are an independent clinical entailment reviewer.
A deterministic checker has already accepted every item below. Your only job
is to reject an item when its recommendation is not fully entailed by its
quoted passage. You must not add, rewrite or "improve" anything.

Some items include a contextOnly field: background text from the surrounding
section. contextOnly is NOT citable evidence. Judge entailment against the
item's quote only; reject an item when its recommendation relies on wording
that appears only in contextOnly and not in the quote.

Reject when the recommendation adds or changes any of:
- a dose, number, duration or unit that the quote does not state
- a population (adults, children, pregnancy), severity or comorbidity
- a condition, exception or prerequisite that the quote does not state
- certainty or strength of recommendation beyond the quoted wording
- a different drug, route, or intervention than the quote supports

Items:
{items}

Return ONLY JSON, exactly one decision per item id:
{{"decisions":[{{"id":"P0-I0","entails":true,"reason":"short reason"}}]}}
"""

MAX_ITEMS = 30
MAX_QUOTE_CHARS = 1200
MAX_CONTEXT_CHARS = 1200
MAX_TOTAL_CONTEXT_CHARS = 3000


def count_items(problems: list[dict]) -> int:
    """Count every verifier-admitted item, including items beyond the gate cap."""
    return sum(len(problem.get("items") or []) for problem in problems)


def _gate_items(problems: list[dict]) -> list[tuple[str, dict, dict]]:
    items: list[tuple[str, dict, dict]] = []
    for problem_index, problem in enumerate(problems):
        for item_index, item in enumerate(problem.get("items") or []):
            items.append((f"P{problem_index}-I{item_index}", problem, item))
            if len(items) >= MAX_ITEMS:
                return items
    return items


def _recompute_status(problem: dict) -> None:
    if problem.get("status") == "error":
        return
    if problem.get("items"):
        problem["status"] = "partial" if problem.get("missingFacets") else "ok"
        problem["notCoveredReason"] = (
            "partial_evidence" if problem.get("missingFacets") else None
        )
    elif problem.get("diagnostic"):
        problem["status"] = "no_evidence"
        problem["notCoveredReason"] = "no_evidence"
    else:
        problem["status"] = "unverified"
        problem["notCoveredReason"] = "no_verified_quote"


def apply_decisions(problems: list[dict], decisions: list) -> list[dict]:
    """Apply judge output. Only explicit rejections can change anything."""
    by_id = {
        item_id: (problem, item) for item_id, problem, item in _gate_items(problems)
    }
    removed: list[dict] = []
    for decision in decisions:
        if not isinstance(decision, dict) or decision.get("entails") is not False:
            continue
        item_id = str(decision.get("id") or "")
        target = by_id.get(item_id)
        if target is None:
            continue
        problem, item = target
        current = problem.get("items") or []
        if not any(candidate is item for candidate in current):
            continue
        reason = re.sub(r"\s+", " ", str(decision.get("reason") or "")).strip()[:400]
        problem["items"] = [candidate for candidate in current if candidate is not item]
        problem.setdefault("unverified", []).append(
            {
                **item,
                "issues": [
                    "semantic gate: " + (reason or "entailment not confirmed")
                ],
                "semanticRejected": True,
            }
        )
        removed.append(
            {
                "id": item_id,
                "problem": problem.get("title"),
                "recommendation": str(item.get("recommendation") or "")[:200],
                "reason": reason,
            }
        )
    if removed:
        for problem in problems:
            _recompute_status(problem)
    return removed


def build_gate_payload(problems: list[dict]) -> tuple[list[dict], int]:
    """Build the capped semantic-gate item payload; returns (payload, skipped)."""
    total = count_items(problems)
    gate_items = _gate_items(problems)
    skipped = total - len(gate_items)
    payload: list[dict] = []
    remaining_context = MAX_TOTAL_CONTEXT_CHARS
    for item_id, _, item in gate_items:
        entry = {
            "id": item_id,
            "recommendation": str(item.get("recommendation") or ""),
            "quote": str(item.get("quote") or "")[:MAX_QUOTE_CHARS],
        }
        context_only = str(item.get("contextOnly") or "").strip()
        if context_only and remaining_context > 0:
            clipped = context_only[: min(MAX_CONTEXT_CHARS, remaining_context)]
            entry["contextOnly"] = clipped
            remaining_context -= len(clipped)
        payload.append(entry)
    return payload, skipped


def build_gate_prompt(payload: list[dict]) -> str:
    """Render the semantic gate prompt (pure, no LLM call)."""
    return GATE_PROMPT.format(items=json.dumps(payload, ensure_ascii=False))


async def run_semantic_gate(problems: list[dict], backend) -> dict:
    settings = get_settings()
    total = count_items(problems)
    result: dict = {
        "enabled": bool(settings.semantic_gate_enabled),
        "checked": 0,
        "rejected": 0,
        "total": total,
        "skipped": total,
    }
    if not settings.semantic_gate_enabled:
        return result
    payload, skipped = build_gate_payload(problems)
    result["skipped"] = skipped
    gate_items = _gate_items(problems)
    if result["skipped"]:
        # The judge sees at most MAX_ITEMS. The caller turns this count into a
        # visible degraded warning; never let the overflow vanish silently.
        log.warning(
            "semantic_gate_item_cap",
            total=total,
            checked=len(gate_items),
            skipped=result["skipped"],
        )
    if not gate_items:
        return result
    generate = getattr(backend, "generate_low_reasoning", None)
    if generate is None:
        generate = backend.generate
    raw = await generate(build_gate_prompt(payload), 900)
    data = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
    decisions = data.get("decisions") if isinstance(data.get("decisions"), list) else []
    removed = apply_decisions(problems, decisions)
    rejected = {entry["id"] for entry in removed}
    METRICS.record_semantic_rejection(len(removed))
    log.info(
        "semantic_gate_decisions",
        code_verified=len(gate_items),
        rejected=len(removed),
        decisions=[
            {
                "id": str(decision.get("id") or ""),
                "code_verified": True,
                "entails": decision.get("entails") is not False,
                "reason": str(decision.get("reason") or "")[:200],
            }
            for decision in decisions
            if isinstance(decision, dict)
        ],
        rejected_items=removed,
    )
    result.update(checked=len(gate_items), rejected=len(rejected))
    return result


def not_applied_warning(result: dict) -> str | None:
    """Visible warning for items the semantic gate did not review."""
    skipped = int(result.get("skipped") or 0)
    if skipped <= 0:
        return None
    return f"semantic check not applied to {skipped} items"
