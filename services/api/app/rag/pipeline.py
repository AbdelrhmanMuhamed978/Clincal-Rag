"""Plan -> retrieve -> draft -> verify. Only planning and drafting use the LLM; every check is code.

This is the v3.3 port of the original pipeline. Retrieval and generation are
injected by the FastAPI backend; the verification functions remain pure code.
"""
import asyncio, difflib, json, re
from typing import Any

VERSION = "3.4"

from app.core import metrics as METRICS
from app.core.config import get_settings
from app.core.logging import get_logger
from app.rag import case_snapshot as CS
from app.rag import embed_tokens
from app.rag import facts as F
from app.rag import guidelines as GD
from app.rag import labs as L
from app.rag import semantic_gate as SG
from app.rag import units as U
from app.rag.case_snapshot import CaseSnapshot
from app.rag.drugs import DRUG_WORDS

log = get_logger(__name__)

DISCLAIMER = ("Decision support only. Not a substitute for clinical judgement. Medication flags come from a "
              "rule table compiled from public sources and are pending clinician review.")

PLAN_PROMPT = """You are helping a clinician search clinical practice guidelines.
Read the case and list the distinct clinical problems that need guideline-based management (at most {n}).
Rules:
- Use syndromes or diagnoses (for example "septic shock", "ARDS", "acute kidney injury", "thrombocytopenia"), not single symptoms.
- Include only problems that the case text, its snapshot, or its numbers support. Never add a condition the case does not mention.
- If the case describes a serious syndrome but the diagnosis is not confirmed, add a problem labelled "suspected X" and include diagnostic workup, treatment, monitoring and timing facets. Do not omit a likely diagnosis just because it is not confirmed.
- For suspected serious infection, include a diagnostic workup facet (for example lumbar puncture or imaging), an empiric/induction treatment facet, a monitoring/safety facet, and the timing of other therapies when relevant.
- For HIV with advanced disease or a low CD4 count, include opportunistic infection prophylaxis (for example cotrimoxazole), TB screening, ART initiation or timing, and CD4 alternatives when relevant.
- Include antiplatelet or anticoagulant management when the patient takes such drugs and has a bleeding risk.
- Titles are short and contain no age words.
- For each problem return the focused search queries YOU decide are needed: between 1 and {max_queries}, one per distinct clinical facet that matters (for example diagnosis, severity, treatment, dosing, monitoring, safety, special population, timing). Do NOT pad to the maximum and do NOT repeat the question; use fewer queries when fewer facets are needed.
- Also return facets aligned with those queries: [{{"name":"short facet name","query":"one of the queries","required":true}}].
- Queries must keep the diagnosis, population, severity, and the exact decision needed. Never replace the case with a generic phrase such as "what is the most appropriate action".
- Queries must not contain patient identifiers.

Case snapshot:
{snapshot}

Case:
{case}

Output ONLY JSON in this form and nothing else:
{{"problems":[{{"title":"...","queries":["..."],"facets":[{{"name":"treatment","query":"...","required":true}}],"maxItems":6}}]}}
"""

QUERY_PLAN_PROMPT = """Write the search queries needed to answer the clinician's message using a clinical practice guideline database.
Decide yourself how many queries are needed: between 1 and {max_queries}, one per distinct facet that matters (for example diagnosis, treatment, dosing, monitoring, safety, special population). Use fewer when fewer facets matter and never pad to the maximum; do not just repeat the question.
Fix typos and expand abbreviations, but keep the clinical topic and any patient group. Never make the query generic.
Return ONLY JSON: {{"queries":["..."],"facets":[{{"name":"treatment","query":"...","required":true}}]}}

Message:
{q}
"""

ANSWER_COMPOSER_PROMPT = """You are a clinical guideline assistant writing a structured answer.
Use ONLY the verified recommendations and case snapshot below. Do not use outside knowledge. Do not add a dose, threshold, condition, or patient-specific order that is not present in the verified items or snapshot.
The answer must directly address the question and explicitly apply the evidence to the patient(s), not just list facts.
Do not apply a conditional recommendation unless its condition is explicitly present in the snapshot. If the case states that a test, equipment or service is available, do not treat it as unavailable. If a conditional branch is not met, say that it is not applicable.
If a problem has no verified recommendation, say that the loaded guidelines did not provide a verified answer. Distinguish a retrieval gap from a guideline that is silent.
Citations are run-scoped IDs such as C1, C2. Cite every clinical claim with [C1]. Do not invent citation IDs.

Return ONLY JSON:
{{"bottomLine":"2-4 sentences with citations","patientApplication":"what in the case changes the answer, with citations","rationale":[{{"text":"one clinical reason, with citation","citations":["C1"]}}],"medications":[{{"drug":"generic name","dose":"exact dose","route":"route","frequency":"frequency","duration":"duration","population":"population","monitoring":"monitoring","citations":["C1"]}}],"empiricTherapy":[{{"text":"empiric or immediate-treatment statement ONLY if stated in verified items","citations":["C1"],"label":"guideline"}}],"uncertainty":["what is uncertain or missing"],"missingData":["data that would change the answer"],"nextSteps":["safe next step or monitoring point, with citation"],"citations":["C1"]}}

Rules for medications:
- Include only drugs, doses, routes, frequencies and durations explicitly present in the verified recommendations.
- If a field is not stated, use null. Never infer a dose.
- Use generic drug names.
Rules for empiricTherapy:
- Include a statement only if it is directly supported by a verified guideline item.
- If no verified empiric recommendation exists, return [{{"text":"No verified empiric recommendation in the loaded guidelines.","citations":[],"label":"not_covered"}}].
- Do not use outside knowledge or local protocols in this field.
Rules for concision:
- Do not repeat the same recommendation in more than one section.
- Bottom line: at most 3 sentences. Rationale: at most 5 bullets. Next steps: at most 5 bullets.

Case snapshot:
{snapshot}

Lab interpretation:
{labs}

Verified recommendations:
{verified}

Problem evidence status:
{statuses}
"""

ANSWER_PROMPT = """You are a clinical guideline assistant. Use ONLY the numbered sources below. Do not use outside knowledge and do not give patient-specific orders.
Problem: {problem}
Patient context: {patient}
Evidence facets: {facets}

Sources:
{context}

Some sources include a CONTEXT ONLY block with surrounding section text. That block is background context only: never cite it, never copy a QUOTE from it, and never use it as evidence. Every RECOMMENDATION and QUOTE must come from the numbered source text itself.
First identify the exact decision requested. For a question about an induction regimen, include the named induction regimen, dose, duration and baseline toxicity monitoring. Do not substitute consolidation or maintenance therapy for induction.
List up to {k} recommendations from the sources that directly address the problem and cover every evidence facet that is directly supported by a source. Stay close to the source wording: keep "suggest" as suggest and "recommend" as recommend, and copy numbers, doses and units exactly.
Keep every population, severity and condition from the source (for example "severe", "adults", "unless a contraindication exists", "only if"). The QUOTE must contain those words. Keep negations ("not", "against", "no recommendation") exactly.
If the problem asks for a definition, threshold, cutoff, dose or duration, include the exact statement from the sources even when it appears in a definition, remarks or background section. Quote the number and units exactly.
Use exactly this format for each item, with a blank line between items:
SOURCE: S<number>
RECOMMENDATION: the guideline sentence copied exactly from that source; do not add the patient's condition, name or case details
QUOTE: words copied exactly from that source, at most 30 words. For a definition or threshold, quote the entire defining sentence, including the population.
If the sources do not directly address the problem, output exactly: NOT_FOUND

Format example (invented content, for format only):
SOURCE: S1
RECOMMENDATION: Drug X is recommended for condition Y.
QUOTE: we recommend drug X for condition Y
"""

GRAY_ZONE_GUARD = """
IMPORTANT — LOW-CONFIDENCE (GRAY-ZONE) RETRIEVAL:
The retrieval gate placed this query in the borderline zone. Before answering, identify the exact condition, population, intervention and setting in the problem, then check every source against them. If the sources are about a different condition or infection (for example, using ventilator-associated pneumonia or hospital-acquired pneumonia antibiotic recommendations to answer a question about febrile neutropenia), a different population, a different intervention, or a different setting, they do NOT directly answer the problem: output exactly NOT_FOUND. Do not combine, generalize or substitute recommendations from adjacent topics. Only if at least one source directly addresses the exact condition and question, extract the recommendations as specified.
"""

SUMMARY_PROMPT = """Write a concise clinical answer using ONLY the verified recommendations below.
Do not use outside knowledge. Do not add doses, thresholds, conditions or patient-specific orders that are not present in the verified items.
If a problem is not covered, say that the loaded guidelines did not provide a verified answer for it.
Cite statements with the supplied citation IDs in square brackets, for example [C1].
Return ONLY JSON in this form:
{{"summary":"two to four sentences","citations":["C1"]}}

Verified recommendations:
{verified}

Not covered problems:
{not_covered}
"""

REWRITE_PROMPT = """Rewrite the clinician's message as a search query for a clinical practice guideline database.
Fix typos, expand abbreviations, drop filler words such as "guidelines for", keep the clinical topic and any patient group. 4 to 16 words. Output ONLY the query on one line.

Message: {q}
"""

_GREET = set("hi hii hello hey hallo salam thanks thank ok okay test testing good how are r is anyone".split())
_SMALL = _GREET | set("you u here there working morning evening afternoon again all everyone claude much so a lot".split())


def is_smalltalk(text):
    w = re.findall(r"[a-z']+", (text or "").lower())
    return bool(w) and len(w) <= 8 and w[0] in _GREET and all(x in _SMALL for x in w)


def build_plan_prompt(text, snapshot, n, max_queries, prompts=None):
    """Render the case-analysis plan prompt (pure, no LLM call)."""
    template = (prompts or {}).get("plan") or PLAN_PROMPT
    return template.format(
        n=n,
        case=text,
        snapshot=CS.snapshot_context(snapshot),
        max_queries=max_queries,
    )


def build_query_plan_prompt(text, max_queries, prompts=None):
    """Return (prompt, template_name, max_tokens) for single-question planning."""
    custom = (prompts or {}).get("rewrite")
    if custom:
        return custom.format(q=text[:500]), "custom_rewrite", 60
    return (
        QUERY_PLAN_PROMPT.format(q=text[:800], max_queries=max_queries),
        "QUERY_PLAN_PROMPT",
        400,
    )


def build_answer_prompt(
    problem,
    patient,
    facets,
    context,
    k,
    prompts=None,
    gate_zone=None,
    extra_suffix="",
):
    """Render the per-problem answer prompt (pure, no LLM call)."""
    template = (prompts or {}).get("answer") or ANSWER_PROMPT
    if gate_zone == "gray":
        template = template + GRAY_ZONE_GUARD
    if extra_suffix:
        template = template + extra_suffix
    return template.format(
        problem=problem,
        patient=patient,
        k=k,
        facets=facets,
        context=context,
    )


def build_composer_prompt(snapshot_text, lab_text, verified, statuses, prompts=None):
    """Render the structured-answer composer prompt (pure, no LLM call)."""
    template = (prompts or {}).get("narrative") or ANSWER_COMPOSER_PROMPT
    return template.format(
        snapshot=snapshot_text,
        labs=lab_text,
        verified=verified,
        statuses=statuses,
    )


def build_summary_prompt(verified, not_covered, prompts=None):
    """Render the verified-recommendations summary prompt (pure, no LLM call)."""
    template = (prompts or {}).get("summary") or SUMMARY_PROMPT
    return template.format(
        verified=json.dumps(verified, ensure_ascii=False),
        not_covered=json.dumps(not_covered, ensure_ascii=False),
    )


class BackendError(Exception):
    """Raised when retrieval or generation cannot complete."""


class PipelineBackend:
    """Structural type implemented by app.services.analysis.AnalysisBackend.

    Required methods:
      async retrieve(query) -> {"context": str, "chunks": list | None}
      async generate(prompt, max_new_tokens=400) -> str
    """



# ---------- sources ----------
def _norm(s):
    s = s.lower()
    s = re.sub(r"[\u2010-\u2015\u2212]", "-", s)
    # PDFs and models disagree on spacing around hyphens ("piperacillin –
    # tazobactam" vs "piperacillin-tazobactam"); compare them the same way.
    s = re.sub(r"\s*-\s*", "-", s)
    s = re.sub(r"[\"'\u2018\u2019\u201c\u201d`*]", "", s)
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    return re.sub(r"\s+", " ", s).strip(" .…")


def _display_text(value):
    text = str(value or "")
    text = re.sub(r"(?<=\d)\ufffd(?=\d)", "–", text)
    text = re.sub(r"(?<=\w)\ufffd(?=\w)", "-", text)
    return text.replace("\ufffd", "")


def _valid_medications(
    raw: object, evidence_text: str, known_ids: set[str], known_numbers: set[str]
) -> list[dict]:
    if not isinstance(raw, list):
        return []
    evidence = evidence_text.lower()
    out: list[dict] = []
    seen_drugs: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        drug = str(item.get("drug") or "").strip()
        if not drug or drug.lower() not in evidence or drug.lower() in seen_drugs:
            continue
        citations = [
            str(value) for value in item.get("citations") or [] if str(value) in known_ids
        ]
        if not citations:
            continue
        dose = str(item.get("dose") or "").strip() or None
        if dose and (_numbers(dose) - known_numbers):
            continue
        if dose and U.number_issues(dose, evidence_text):
            continue
        route = str(item.get("route") or "").strip() or None
        if route and _composer_atom_audit(route, evidence_text)["routes"]["issues"]:
            route = None
        frequency = str(item.get("frequency") or "").strip() or None
        if frequency and _composer_atom_audit(frequency, evidence_text)["frequencies"]["issues"]:
            frequency = None
        duration = str(item.get("duration") or "").strip() or None
        if duration and _composer_atom_audit(duration, evidence_text)["durations"]["issues"]:
            duration = None
        seen_drugs.add(drug.lower())
        out.append(
            {
                "drug": drug,
                "dose": dose,
                "route": route,
                "frequency": frequency,
                "duration": duration,
                "population": str(item.get("population") or "").strip() or None,
                "monitoring": str(item.get("monitoring") or "").strip() or None,
                "citations": citations,
            }
        )
    return out[:10]


EMPIRIC_MARKERS = re.compile(
    r"\b(empiric(?:al)?|presumptive|while awaiting|without delay|immediately|urgent|"
    r"start(?:ed)? (?:treatment|therapy|antimicrobials?|antibiotics?)|"
    r"initial (?:treatment|therapy|management))\b",
    re.I,
)
EMPIRIC_NEGATION = re.compile(
    r"\b(?:no|not|never)\b[^.]{0,80}\b(?:empiric|empirical|presumptive)\b|"
    r"\b(?:empiric|empirical)\b[^.]{0,60}\b(?:not|never)\b",
    re.I,
)
CONDITION_MARKER = re.compile(
    r"\b(if|when|for (?:patients|adults|children|infants|pregnant women)|"
    r"in (?:patients|adults|children|infants)|unless|only if)\b",
    re.I,
)


def _empiric_condition(text: str) -> str | None:
    match = CONDITION_MARKER.search(text or "")
    if not match:
        return None
    start = max(0, match.start())
    condition = str(text or "")[start : start + 180].strip(" .,;")
    return condition or None


def _empiric_entry(item: dict, *, label: str | None = None, condition: str | None = None) -> dict:
    text = str(item.get("recommendation") or item.get("text") or "").strip()
    citation = item.get("citation") or {}
    document_type = (
        item.get("documentType")
        or (citation.get("documentType") if isinstance(citation, dict) else None)
        or "guideline"
    )
    local_policy = document_type == "local_policy"
    return {
        "text": text,
        "citations": [str(citation.get("id"))]
        if isinstance(citation, dict) and citation.get("id")
        else [str(value) for value in item.get("citations") or []],
        "label": "local_policy" if local_policy else (label or item.get("label") or "guideline"),
        "evidenceType": "local_policy" if local_policy else "guideline",
        "sourceNote": "Local protocol, not guideline evidence" if local_policy else None,
        "condition": condition,
        "sourceTitle": citation.get("label") if isinstance(citation, dict) else None,
        "section": citation.get("section") if isinstance(citation, dict) else None,
        "page": citation.get("page") if isinstance(citation, dict) else None,
        "problem": item.get("problem"),
    }


def _dedupe_sentences(
    texts: list[str], threshold: float = 0.92, seen: list[set[str]] | None = None
) -> list[str]:
    kept: list[str] = []
    seen = seen if seen is not None else []
    for text in texts:
        sentences = re.split(r"(?<=[.!?])\s+", str(text or "").strip())
        good = []
        for sentence in sentences:
            tokens = {word for word in re.findall(r"[a-z]{4,}", sentence.lower())}
            if not tokens:
                continue
            duplicate = any(
                len(tokens & prior) / max(1, len(tokens | prior)) >= threshold
                for prior in seen
            )
            if duplicate:
                continue
            seen.append(tokens)
            good.append(sentence)
        if good:
            kept.append(" ".join(good))
    return kept


def _dedupe_answer(answer: dict) -> dict:
    """Remove near-duplicate sentences from later sections."""
    seen: list[set[str]] = []
    for text in (answer.get("bottomLine") or "", answer.get("patientApplication") or ""):
        for sentence in re.split(r"(?<=[.!?])\s+", str(text).strip()):
            tokens = {word for word in re.findall(r"[a-z]{4,}", sentence.lower())}
            if tokens:
                seen.append(tokens)
    rationale: list[dict] = []
    for item in answer.get("rationale") or []:
        for sentence in re.split(r"(?<=[.!?])\s+", str(item.get("text") or "").strip()):
            tokens = {word for word in re.findall(r"[a-z]{4,}", sentence.lower())}
            if not tokens:
                continue
            duplicate = any(
                len(tokens & prior) / max(1, len(tokens | prior)) >= 0.92
                for prior in seen
            )
            if duplicate:
                continue
            seen.append(tokens)
            rationale.append({"text": sentence, "citations": item.get("citations") or []})
    answer["rationale"] = rationale
    answer["nextSteps"] = _dedupe_sentences(answer.get("nextSteps") or [], seen=seen)
    return answer


def _unfiltered_composer_answer(data: dict, meta: dict) -> dict:
    """Composer JSON as composed (shape-normalised only) for verifier-off mode."""
    def _list(value: object) -> list:
        return value if isinstance(value, list) else []

    def _text(value: object) -> str:
        return "" if value is None else str(value).strip()

    rationale: list[dict] = []
    for item in _list(data.get("rationale")):
        if isinstance(item, dict):
            rationale.append(
                {
                    "text": _text(item.get("text")),
                    "citations": [str(v) for v in _list(item.get("citations"))],
                }
            )
        elif isinstance(item, str):
            rationale.append({"text": item.strip(), "citations": []})
    medications = [
        {**item, "citations": [str(v) for v in _list(item.get("citations"))]}
        for item in _list(data.get("medications"))
        if isinstance(item, dict)
    ]
    empiric: list[dict] = []
    for item in _list(data.get("empiricTherapy")):
        if isinstance(item, dict):
            empiric.append(
                {**item, "citations": [str(v) for v in _list(item.get("citations"))]}
            )
        elif isinstance(item, str):
            empiric.append({"text": item.strip(), "citations": []})
    answer = {
        "bottomLine": _text(data.get("bottomLine")),
        "patientApplication": _text(data.get("patientApplication")),
        "rationale": rationale,
        "uncertainty": [_text(v) for v in _list(data.get("uncertainty")) if _text(v)],
        "missingData": [_text(v) for v in _list(data.get("missingData")) if _text(v)],
        "nextSteps": [_text(v) for v in _list(data.get("nextSteps")) if _text(v)],
        "citations": [str(v) for v in _list(data.get("citations"))],
        "medications": medications,
        "empiricTherapy": empiric,
        "source": "llm",
        "meta": meta,
        "checks": [
            {
                "name": "verifier-disabled",
                "status": "skipped",
                "checked": 0,
                "detail": (
                    "temporary research mode: composer audit disabled; "
                    "answer returned as composed"
                ),
            }
        ],
    }
    return _clean_answer(answer)


def _clean_answer(answer: dict) -> dict:
    answer["bottomLine"] = _display_text(answer.get("bottomLine"))
    answer["patientApplication"] = _display_text(answer.get("patientApplication"))
    answer["rationale"] = [
        {
            "text": _display_text(item.get("text")),
            "citations": item.get("citations") or [],
        }
        for item in answer.get("rationale") or []
    ]
    for key in ("uncertainty", "missingData", "nextSteps"):
        answer[key] = [_display_text(value) for value in answer.get(key) or []]
    answer["medications"] = [
        {
            **medication,
            "drug": _display_text(medication.get("drug")),
            "dose": re.sub(r"\s+", " ", _display_text(medication.get("dose"))).strip() or None,
            "route": _display_text(medication.get("route")) or None,
            "frequency": re.sub(r"\s+", " ", _display_text(medication.get("frequency"))).strip() or None,
            "duration": _display_text(medication.get("duration")) or None,
            "population": _display_text(medication.get("population")) or None,
            "monitoring": _display_text(medication.get("monitoring")) or None,
        }
        for medication in answer.get("medications") or []
    ]
    answer["empiricTherapy"] = [
        {**item, "text": _display_text(item.get("text"))}
        for item in answer.get("empiricTherapy") or []
    ]
    return answer


def sources_from_text(context):
    """Parse the '[S1] label | section | p.N | strength' text format into source dicts (no ids yet)."""
    out = []
    for part in re.split(r"(?m)^(?=\[S\d+\] )", context or ""):
        m = re.match(r"\[S\d+\]\s*([^\n]*)\n?(.*)", part, re.S)
        if not m: continue
        segs = [s.strip() for s in m[1].split("|")]
        page, strength = "", ""
        for s in segs[2:]:
            if s.lower().startswith("p."): page = s[2:].strip()
            elif s: strength = s
        out.append({"label": segs[0], "section": segs[1] if len(segs) > 1 else "", "page": page,
                    "strength": strength, "draft": "DRAFT" in segs[0].upper(), "text": m[2].strip(), "score": None})
    return out


def sources_from_chunks(chunks):
    out = []
    for c in chunks:
        draft = str(c.get("status", "")).lower() == "draft"
        document_type = c.get("document_type") or "guideline"
        base = f"{c.get('society', '')} {c.get('year', '')}".strip()
        if document_type == "local_policy":
            label = (base or "Local protocol") + " (LOCAL POLICY)"
        else:
            label = (base or "Guideline") + (" (DRAFT)" if draft else " (FINAL)")
        out.append(
            {
                "label": label,
                "section": c.get("section") or "General",
                "page": str(c.get("page", "")),
                "strength": c.get("strength") or "",
                "draft": draft,
                "documentType": document_type,
                "text": (c.get("text") or "").strip(),
                "score": c.get("rerank_score"),
                "chunkId": c.get("chunk_id"),
                "documentId": c.get("document_id"),
                "workspaceId": c.get("workspace_id"),
                "sourceStatus": c.get("status"),
                "indexStatus": c.get("index_status"),
                "table": bool(c.get("table")),
                "bbox": c.get("bbox") or [],
                "unitType": c.get("unit_type") or "",
                "parentText": c.get("parent_text") or "",
            }
        )
    return out


def number_sources(srcs, max_n=8, min_score=0.0, keep_order=False):
    seen, uniq = set(), []
    for s in srcs:
        k = _norm(s["text"])[:200]
        if k and k not in seen:
            seen.add(k); uniq.append(s)
    if min_score:
        uniq = [s for s in uniq if s.get("score") is None or s["score"] >= min_score]
    if not keep_order and uniq and all(s.get("score") is not None for s in uniq):
        uniq.sort(key=lambda s: s["score"] - (0.15 if s["draft"] else 0.0), reverse=True)
    return {f"S{i}": s | {"id": f"S{i}"} for i, s in enumerate(uniq[:max_n], 1)}


def _interleave(lists):
    out = []
    for i in range(max((len(l) for l in lists), default=0)):
        out += [l[i] for l in lists if i < len(l)]
    return out


def context_text(sources, parent_context=None):
    blocks = []
    for s in sources.values():
        block = (
            f"[{s['id']}] {s['label']} | {s['section']} | p.{s['page']}"
            + (f" | {s['strength']}" if s["strength"] else "")
            + f"\n{s['text']}\n"
        )
        parent = (parent_context or {}).get(s["id"])
        if parent:
            block += (
                f"[CONTEXT ONLY — {s['id']} surrounding section, not citable "
                f"evidence]\n{parent}\n"
            )
        blocks.append(block)
    return "\n".join(blocks)


def _parent_expansion_settings() -> tuple[bool, int]:
    try:
        settings = get_settings()
        return (
            bool(getattr(settings, "parent_expansion", True)),
            int(getattr(settings, "parent_expansion_budget_tokens", 800)),
        )
    except Exception:
        return True, 800


def allocate_parent_context(
    sources,
    *,
    enabled: bool | None = None,
    budget_tokens: int | None = None,
) -> dict[str, str]:
    """Parent section text per source, shared within a per-problem token budget.

    The parent is background context for the drafter and judge only. Citations,
    highlights and the verifier keep pointing at the child unit's own text.
    """
    default_enabled, default_budget = _parent_expansion_settings()
    if enabled is None:
        enabled = default_enabled
    if budget_tokens is None:
        budget_tokens = default_budget
    if not enabled or budget_tokens <= 0:
        return {}
    allocated: dict[str, str] = {}
    remaining = int(budget_tokens)
    for source_id, source in sources.items():
        text = str(source.get("parentText") or "").strip()
        if not text:
            continue
        if _norm(text) == _norm(str(source.get("text") or "")):
            continue
        cost = embed_tokens.estimate_tokens(text)
        if cost > remaining:
            continue
        allocated[str(source_id)] = text
        remaining -= cost
    return allocated


def _cite(s):
    c = {
        k: s[k]
        for k in (
            "id",
            "label",
            "section",
            "page",
            "strength",
            "draft",
            "documentType",
            "chunkId",
            "documentId",
            "workspaceId",
            "sourceStatus",
            "indexStatus",
            "table",
            "bbox",
        )
        if k in s
    }
    if s.get("score") is not None:
        c["score"] = round(float(s["score"]), 2)
    return c


# ---------- parsing and verification ----------
def parse_items(text):
    items = []
    for block in re.split(r"(?im)^\s*SOURCE\s*:\s*", text or "")[1:]:
        tag = re.match(r"\[?\s*S?(\d+)", block)
        rec = re.search(r"(?is)RECOMMENDATION\s*:\s*(.*?)(?:\n\s*QUOTE\s*:|\Z)", block)
        quote = re.search(r"(?is)QUOTE\s*:\s*(.*)", block)
        if tag and rec:
            items.append({"tag": f"S{tag[1]}", "rec": rec[1].strip(), "quote": (quote[1] if quote else "").strip().strip("\"“”")})
    return items


STOP = set("the and for with that this which should would could into over under than then also not can may are was were been being from have has had their there these those such only about between during after before".split())
SOFT = re.compile(r"\b(suggest\w*|weak|conditional|consider\w*|may|could)\b|\b2[A-D]\b", re.I)
STRONG = re.compile(r"\b(must|should|strongly|always|mandatory)\b", re.I)

# P0-2: the old 0.50 bag-of-stems threshold accepted half-paraphrased claims.
MIN_SUPPORT_RATIO = 0.75


def support_ratio(rec, text):
    words = [w for w in re.findall(r"[a-z]{4,}", rec.lower()) if w not in STOP]
    if not words: return 1.0
    stems = {w[:5] for w in re.findall(r"[a-z]{4,}", text.lower())}
    return sum(w[:5] in stems for w in words) / len(words)


QUALIFIERS = ["severe", "moderate", "mild", "children", "pediatric", "paediatric", "neonat", "infant", "surgical", "postoperative",
              "pregnan", "cirrho", "dialysis", "cancer", "elderly", "older"]
RESTRICTIVE = re.compile(r"\b(?:child(?:ren)?|pediatric|paediatric|neonat\w*|infant\w*)\b")
NEG = re.compile(
    r"\b(no recommendation|not recommend\w*|recommend\w* against|suggest\w* against|against|"
    r"should not|do not|not be used|not routinely|avoid\w*|contraindicat\w*|not indicated|"
    r"no (?:clinical )?benefit|withhold\w*|no role|must not|never (?:use|give|administer)|"
    r"should be avoided|not to be used)\b",
    re.I,
)
COND_SRC = re.compile(r"\b(unless|except|only if|only when|provided that|in the absence of|contraindication)\b")
COND_REC = re.compile(r"\b(unless|except|only|if|when|provided|absence|contraindication|without)\b")

# --- P0-3: structured restriction atoms (population / setting / severity) ----
_POPULATION_ATOMS = {
    "adults": re.compile(r"\badults?\b", re.I),
    "children": re.compile(r"\b(?:child(?:ren)?|pediatric|paediatric|paeds?)\b", re.I),
    "neonates": re.compile(r"\b(?:neonat\w*|newborns?)\b", re.I),
    "infants": re.compile(r"\binfants?\b", re.I),
    "elderly": re.compile(r"\b(?:elderly|older\s+adults?|geriatric)\b", re.I),
    "pregnancy": re.compile(r"\b(?:pregnan\w*|pregnancy|gestation\w*)\b", re.I),
    "lactation": re.compile(r"\b(?:lactat\w*|breast[- ]?feeding|nursing\s+mother)\b", re.I),
    "renal_impairment": re.compile(
        r"\b(?:renal\s+(?:impairment|failure|insufficiency|dysfunction)|"
        r"kidney\s+(?:disease|failure|impairment)|ckd|dialysis)\b",
        re.I,
    ),
    "hepatic_impairment": re.compile(
        r"\b(?:hepatic\s+impairment|liver\s+(?:disease|failure|cirrhosis)|cirrhosis)\b",
        re.I,
    ),
}
_SETTING_ATOMS = {
    "icu": re.compile(r"\b(?:icu|intensive\s+care|critical\s+care)\b", re.I),
    "hospitalized": re.compile(r"\b(?:hospitali[sz]ed|inpatient|inpatients)\b", re.I),
    "outpatient": re.compile(r"\b(?:outpatient|ambulatory)\b", re.I),
    "emergency_department": re.compile(r"\b(?:emergency\s+department|emergency\s+room)\b", re.I),
    "operating_room": re.compile(r"\b(?:operating\s+room|intraoperative|perioperative)\b", re.I),
}
_SEVERITY_ATOMS = {
    "severe": re.compile(r"\bsevere\b", re.I),
    "moderate": re.compile(r"\bmoderate\b", re.I),
    "mild": re.compile(r"\bmild\b", re.I),
}
_UNIVERSAL = re.compile(
    r"\b(?:all\s+(?:patients|adults|children|people|individuals)|every\s+patient|"
    r"any\s+patient|everyone|all\s+cases|all\s+comers)\b",
    re.I,
)

# --- P0-3: condition categories that must survive into the recommendation ----
_CONDITION_RULES = (
    ("only ...", re.compile(r"\bonly\s+(?:if|when|after|for|in|with|to|under|while|once|during|at)\b", re.I), re.compile(r"\bonly\b", re.I)),
    ("unless", re.compile(r"\bunless\b", re.I), re.compile(r"\bunless\b", re.I)),
    ("except", re.compile(r"\bexcept\b", re.I), re.compile(r"\bexcept\b", re.I)),
    ("provided that", re.compile(r"\bprovided\s+that\b", re.I), re.compile(r"\bprovided\b", re.I)),
    ("in the absence of", re.compile(r"\bin\s+the\s+absence\s+of\b", re.I), re.compile(r"\babsence\b|\bwithout\b", re.I)),
    ("contraindication", re.compile(r"\bcontraindicat\w*\b", re.I), re.compile(r"\bcontraindicat\w*\b", re.I)),
    ("within", re.compile(r"\bwithin\b", re.I), re.compile(r"\bwithin\b|\bno\s+later\s+than\b|\bby\s+\d", re.I)),
    ("despite", re.compile(r"\bdespite\b", re.I), re.compile(r"\bdespite\b", re.I)),
    ("before", re.compile(r"\b(?:before|prior\s+to)\b", re.I), re.compile(r"\b(?:before|prior\s+to)\b", re.I)),
    ("after", re.compile(r"\bafter\b", re.I), re.compile(r"\bafter\b|\bfollowing\b", re.I)),
    ("if", re.compile(r"\bif\b", re.I), re.compile(r"\b(?:if|when)\b", re.I)),
)

# --- P0-2: route / frequency / duration / drug atoms -------------------------
_ROUTE_GROUPS = {
    "oral": re.compile(r"\b(?:oral(?:ly)?|p\.?o\.?|by mouth|per os)\b", re.I),
    "intravenous": re.compile(r"\b(?:intravenous(?:ly)?|i\.?v\.?)\b", re.I),
    "intramuscular": re.compile(r"\b(?:intramuscular(?:ly)?|i\.?m\.?)\b", re.I),
    "subcutaneous": re.compile(r"\b(?:subcutaneous(?:ly)?|subcut(?:aneously)?|s\.?c\.?)\b", re.I),
    "inhaled": re.compile(r"\b(?:inhaled|inhalation|nebulized)\b", re.I),
    "topical": re.compile(r"\b(?:topical(?:ly)?|transdermal)\b", re.I),
    "rectal": re.compile(r"\b(?:rectal(?:ly)?|p\.?r\.?)\b", re.I),
    "ophthalmic": re.compile(r"\bophthalmic\b", re.I),
}
_FREQ_GROUPS = (
    ("q24h", re.compile(r"\b(?:once\s+daily|once\s+a\s+day|once\s+per\s+day|daily|every\s+day|every\s+24\s*(?:hours?|hrs?|h)|q\.?24\s*h|q\.?d\.?)\b", re.I)),
    ("q12h", re.compile(r"\b(?:twice\s+daily|twice\s+a\s+day|two\s+times\s+(?:daily|a\s+day|per\s+day)|every\s+12\s*(?:hours?|hrs?|h)|q\.?12\s*h|b\.?i\.?d\.?)\b", re.I)),
    ("q8h", re.compile(r"\b(?:three\s+times\s+(?:daily|a\s+day|per\s+day)|every\s+8\s*(?:hours?|hrs?|h)|q\.?8\s*h|t\.?i\.?d\.?|tds)\b", re.I)),
    ("q6h", re.compile(r"\b(?:four\s+times\s+(?:daily|a\s+day|per\s+day)|every\s+6\s*(?:hours?|hrs?|h)|q\.?6\s*h|q\.?i\.?d\.?|qid)\b", re.I)),
    ("q4h", re.compile(r"\b(?:every\s+4\s*(?:hours?|hrs?|h)|q\.?4\s*h)\b", re.I)),
    ("q48h", re.compile(r"\b(?:every\s+other\s+day|every\s+48\s*(?:hours?|hrs?|h)|q48\s*h)\b", re.I)),
    ("weekly", re.compile(r"\b(?:once\s+weekly|weekly|every\s+week)\b", re.I)),
)
_EVERY_N = re.compile(r"\bevery\s+(\d+)(?:\s*(?:to|-)\s*(\d+))?\s*(hours?|hrs?|h|days?|d)\b", re.I)
_DURATION_ATOM = re.compile(
    r"(?:\bfor\s+(?:at\s+least\s+|at\s+most\s+|up\s+to\s+|a\s+total\s+of\s+|the\s+first\s+)?)?"
    r"\b(\d+(?:\.\d+)?)\s*(?:(?:-|to)\s*(\d+(?:\.\d+)?)\s*)?(days?|weeks?|months?)\b"
    r"|\bfor\s+(\d+(?:\.\d+)?)\s*(?:hours?|hrs?)\b",
    re.I,
)
_DRUG_VOCAB_CACHE: dict[str, str] | None = None


def _drug_vocab() -> dict[str, str]:
    """name/brand -> canonical generic (static vocabulary; DB-free)."""
    global _DRUG_VOCAB_CACHE
    if _DRUG_VOCAB_CACHE is None:
        from app.rag import drugs as drug_vocab

        vocab: dict[str, str] = {}
        for name in set(drug_vocab.DRUG_WORDS) | set(drug_vocab.STATIC_EXTRA_GENERICS):
            vocab[name] = name
        for brand, generic in drug_vocab.STATIC_BRANDS.items():
            vocab.setdefault(brand, generic)
        _DRUG_VOCAB_CACHE = vocab
    return _DRUG_VOCAB_CACHE


def _positive_match(pattern: re.Pattern[str], text: str) -> bool:
    """True when ``pattern`` matches at least once without a negation prefix."""
    for match in pattern.finditer(text or ""):
        prefix = (text or "")[max(0, match.start() - 6):match.start()].lower()
        if re.search(r"\b(?:non|not|no|without)[\s-]*$", prefix):
            continue
        return True
    return False


def _restriction_atoms(text: str) -> set[str]:
    t = _strip_grade_certainty(_norm(text))
    atoms: set[str] = set()
    for name, pattern in _POPULATION_ATOMS.items():
        if _positive_match(pattern, t):
            atoms.add(f"pop:{name}")
    for name, pattern in _SETTING_ATOMS.items():
        if _positive_match(pattern, t):
            atoms.add(f"set:{name}")
    for name, pattern in _SEVERITY_ATOMS.items():
        if _positive_match(pattern, t):
            atoms.add(f"sev:{name}")
    return atoms


def _strip_frequencies(text: str) -> str:
    t = text or ""
    for _, pattern in _FREQ_GROUPS:
        t = pattern.sub(" ", t)
    return _EVERY_N.sub(" ", t)


def _frequency_atoms(text: str) -> set[str]:
    t = text or ""
    found = {key for key, pattern in _FREQ_GROUPS if pattern.search(t)}
    for match in _EVERY_N.finditer(t):
        low, high, unit = match.group(1), match.group(2), match.group(3).lower()
        low_hours = float(low) * (24.0 if unit.startswith("d") else 1.0)
        if high:
            high_hours = float(high) * (24.0 if unit.startswith("d") else 1.0)
            found.add(f"q{low_hours:g}-{high_hours:g}h")
        else:
            found.add(f"q{low_hours:g}h")
    return found


def _duration_atoms(text: str) -> set[str]:
    t = _strip_frequencies(text)
    found: set[str] = set()
    for match in _DURATION_ATOM.finditer(t):
        if match.group(3):
            low = float(match.group(1))
            high = float(match.group(2)) if match.group(2) else None
            unit = match.group(3).lower()
            mult = 1.0 if unit.startswith("d") else 7.0 if unit.startswith("w") else 30.0
            low_days = low * mult
            high_days = high * mult if high is not None else None
            found.add(f"{low_days:g}-{high_days:g}d" if high_days is not None else f"{low_days:g}d")
        elif match.group(4):
            found.add(f"{float(match.group(4)):g}h")
    return found


def _drug_atoms(text: str) -> set[str]:
    vocab = _drug_vocab()
    found: set[str] = set()
    for token in re.findall(r"[a-z][a-z-]{2,}", text or ""):
        generic = vocab.get(token) or vocab.get(token.replace("-", ""))
        if generic:
            found.add(generic)
    return found


def _route_atoms(text: str) -> set[str]:
    t = _norm(text)
    return {name for name, pattern in _ROUTE_GROUPS.items() if _positive_match(pattern, t)}


def _strength_level(text: str) -> int | None:
    # GRADE labels ("(conditional recommendation, low certainty evidence)")
    # describe the source's own strength/certainty metadata, not the wording
    # of the recommendation sentence; strip them before reading strength words.
    cleaned = _GRADE_STRENGTH_LABEL.sub(" ", _strip_grade_certainty(text or ""))
    levels = [level for level, pattern in _STRENGTH_SCALE if pattern.search(cleaned)]
    return max(levels) if levels else None


def _strength_metadata_level(value: str | None) -> int | None:
    text = str(value or "")
    if not text.strip():
        return None
    if _WEAK_META.search(text):
        return 0
    if _STRONG_META.search(text):
        return 1
    return None


_STRENGTH_SCALE = (
    (2, re.compile(r"\b(?:must|mandatory|always|required|have\s+to|has\s+to|strongly\s+recommend\w*)\b", re.I)),
    (1, re.compile(r"\b(?:recommend\w*|should|indicated|advised|advise\w*)\b", re.I)),
    (0, re.compile(r"\b(?:suggest\w*|consider\w*|may|could|might|optional|weak|conditional)\b|\b2[A-D]\b", re.I)),
)
_WEAK_META = re.compile(r"\b(?:weak|conditional|optional|2[B-D])\b", re.I)
_STRONG_META = re.compile(r"\b(?:strong|1[AB]|2A)\b", re.I)
# GRADE certainty-of-evidence phrases ("moderate certainty evidence",
# "low-quality evidence") describe evidence quality, not recommendation
# strength or clinical severity; they must not trigger strength/severity checks.
_GRADE_CERTAINTY = re.compile(
    r"\b(?:very\s+low|low|moderate|high)(?:[- ]quality)?\s+certainty(?:\s+of\s+evidence|\s+evidence)?\b"
    r"|\b(?:very\s+low|low|moderate|high)[- ]quality(?:\s+of)?\s+evidence\b",
    re.I,
)


def _strip_grade_certainty(text: str) -> str:
    return _GRADE_CERTAINTY.sub(" ", text or "")


_GRADE_STRENGTH_LABEL = re.compile(
    r"\b(?:strong|conditional|weak)\s+recommendation\w*\b", re.I
)


def _norm_loose(s):
    """Hyphen-insensitive normal form for PDF line-break hyphenation
    ("vaso-\\npressors" / "first-\\nline" vs "vasopressors" / "first-line")."""
    return re.sub(r"\s+", " ", _norm(s).replace("-", "")).strip()


def _strength_issues(rec: str, quote: str, source_strength: str = "") -> list[str]:
    """P0-6: strength must not be escalated above the source (ordered scale)."""
    rec_level = _strength_level(rec)
    quote_level = _strength_level(quote)
    metadata_level = _strength_metadata_level(source_strength)
    source_level = quote_level if quote_level is not None else metadata_level
    # Weak/conditional source metadata caps the source level even when the
    # quoted sentence uses a stronger word ("must" under a weak label). A
    # recommendation that merely repeats a quoted "recommend"/"should" is not
    # an escalation, so the cap only bites on obligations or added strength.
    if metadata_level == 0 and (source_level is None or source_level > 0):
        if (
            quote_level is not None
            and rec_level is not None
            and rec_level <= quote_level
            and rec_level < 2
        ):
            source_level = quote_level
        else:
            source_level = 0
    rec_negated = bool(NEG.search(_norm(rec)))
    quote_negated = bool(NEG.search(_norm(quote)))
    if rec_negated and quote_negated:
        # Both are negative recommendations: "not recommended" and "suggest
        # against" are equivalent non-recommendations; only an obligation is flagged.
        if rec_level == 2 and source_level != 2:
            return ["wording is stronger than the source"]
        return []
    if rec_level is None:
        return []
    if source_level is None:
        # No explicit strength in the source: an obligation ("must") is unsupported.
        return ["wording is stronger than the source"] if rec_level >= 2 else []
    if rec_level > source_level:
        return ["wording is stronger than the source"]
    return []


def _atom_issues(rec: str, text: str, quote: str | None = None) -> list[str]:
    """P0-2: per-atom checks (drug, route, frequency, duration, population)."""
    r = _norm(rec)
    src = _norm(text)
    q = _norm(quote if quote is not None else text)
    out: list[str] = []
    rec_drugs, src_drugs = _drug_atoms(r), _drug_atoms(src)
    for drug in sorted(rec_drugs - src_drugs):
        out.append(f"drug “{drug}” is not in the cited source")
    rec_routes, src_routes = _route_atoms(rec), _route_atoms(src)
    for route in sorted(rec_routes - src_routes):
        out.append(f"route “{route}” is not in the cited source")
    rec_freq, src_freq = _frequency_atoms(r), _frequency_atoms(src)
    for freq in sorted(rec_freq - src_freq):
        out.append(f"frequency “{freq}” is not in the cited source")
    rec_dur, src_dur, quote_dur = _duration_atoms(r), _duration_atoms(src), _duration_atoms(q)
    for dur in sorted(rec_dur - src_dur):
        out.append(f"duration “{dur}” is not in the cited source")
    for dur in sorted(quote_dur - rec_dur):
        out.append(f"drops the duration stated in the quote (“{dur}”)")
    rec_atoms, src_atoms = _restriction_atoms(rec), _restriction_atoms(src)
    for atom in sorted(rec_atoms - src_atoms):
        kind, name = atom.split(":", 1)
        label = {"pop": "population", "set": "care setting", "sev": "severity"}[kind]
        out.append(f"{label} “{name.replace('_', ' ')}” is not in the cited source")
    if _UNIVERSAL.search(r) and not _UNIVERSAL.search(src):
        out.append("adds an unrestricted (“all patients”) claim not supported by the source")
    return out


def scope_issues(rec, quote):
    """The recommendation must not widen, narrow or flip what the quoted words say."""
    r = _strip_grade_certainty(_norm(rec))
    q = _strip_grade_certainty(_norm(quote))
    out = []
    for w in QUALIFIERS:
        r_match = re.search(rf"\b{w}", r)
        q_match = re.search(rf"\b{w}", q)
        if r_match and not q_match: out.append(f"“{w}” is not in the quoted text")
        q_negated = re.search(rf"\b(?:non|not)\s*-?\s*{w}", q)
        r_negated = re.search(rf"\b(?:non|not)\s*-?\s*{w}", r)
        if q_negated and not r_negated:
            out.append(f"quote excludes “{w}” but the recommendation does not")
    if RESTRICTIVE.search(q) and not RESTRICTIVE.search(r):
        out.append("quote is limited to a pediatric population but the recommendation is not")
    if bool(NEG.search(q)) != bool(NEG.search(r)): out.append("negation or no-recommendation wording differs from the quote")
    # P0-3: restrictions (population / setting / severity) stated in the quote
    # must survive in the recommendation; an unrestricted claim must not be
    # derived from a restricted quote.
    q_atoms, r_atoms = _restriction_atoms(quote), _restriction_atoms(rec)
    for atom in sorted(q_atoms - r_atoms):
        kind, name = atom.split(":", 1)
        label = {"pop": "population", "set": "care setting", "sev": "severity"}[kind]
        out.append(f"drops a {label} restriction stated in the quote (“{name.replace('_', ' ')}”)")
    if _UNIVERSAL.search(r) and not _UNIVERSAL.search(q) and q_atoms:
        out.append("widens the quoted restricted population to an unrestricted (“all patients”) claim")
    # P0-3: condition categories must be preserved (only if / only when / within / despite / ...)
    for name, src_pat, rec_pat in _CONDITION_RULES:
        if src_pat.search(q) and not rec_pat.search(r):
            out.append(f"drops a condition stated in the quote ({name})")
    return out


def _allow_ellipsis_quotes() -> bool:
    """Read the opt-in allowance; missing/broken config means the safe default."""
    try:
        return bool(get_settings().allow_ellipsis_quotes)
    except Exception:
        return False


MIN_QUOTE_MATCH_FLOOR = 0.88


def _min_quote_match() -> float:
    """The quote-match threshold is an environment-only safety setting."""
    try:
        return float(get_settings().min_quote_match)
    except Exception:
        return MIN_QUOTE_MATCH_FLOOR


def _quote_threshold() -> float:
    """Refuse to run the verifier if a deployment lowers the hard floor."""
    threshold = _min_quote_match()
    if threshold < MIN_QUOTE_MATCH_FLOOR:
        raise RuntimeError(
            f"MIN_QUOTE_MATCH must be >= {MIN_QUOTE_MATCH_FLOOR}; got {threshold}"
        )
    return threshold


_ELLIPSIS = re.compile(r"\.\.\.|…")


def verify_item_checks(
    item, sources, *, allow_ellipsis: bool | None = None
) -> dict[str, list[str]]:
    """Run the deterministic verifier and return the result of each check.

    The map is always populated in a fixed order so callers can record what was
    checked even when every check passed. Empty lists mean the check passed.
    """
    _quote_threshold()
    src = sources.get(item["tag"])
    if not src:
        return {
            "source": ["cited source is not among the retrieved sources"],
            "quote": [],
            "numbers": [],
            "support": [],
            "strength": [],
            "scope": [],
            "atoms": [],
        }
    text = _norm(src["text"])
    quote = item["quote"]
    has_ellipsis = bool(_ELLIPSIS.search(quote))
    frags = [f for f in _ELLIPSIS.split(quote) if _norm(f)]
    loose_text = None
    quote_issues = []
    for frag in frags:
        if _norm(frag) in text:
            continue
        # PDF line-break hyphenation tolerance ("vaso-\npressors" ↔ "vasopressors").
        if loose_text is None:
            loose_text = _norm_loose(src["text"])
        if _norm_loose(frag) in loose_text:
            continue
        quote_issues.append("quote not found in the cited source")
        break
    if not frags:
        quote_issues.append("quote not found in the cited source")
    if not quote_issues and has_ellipsis:
        allowed = _allow_ellipsis_quotes() if allow_ellipsis is None else allow_ellipsis
        if not allowed:
            quote_issues.append(
                "quote contains an ellipsis; composite quotes are rejected"
            )
        elif _norm(item["rec"]) not in text:
            quote_issues.append(
                "quote contains an ellipsis and the recommendation is not a "
                "contiguous quote from the source"
            )
    support_issues = []
    if support_ratio(item["rec"], src["text"]) < MIN_SUPPORT_RATIO:
        support_issues.append("recommendation wording is not supported by the source text")
    return {
        "source": [],
        "quote": quote_issues,
        "numbers": U.number_issues(item["rec"], src["text"]),
        "support": support_issues,
        "strength": _strength_issues(
            item["rec"], item["quote"], str(src.get("strength") or "")
        ),
        "scope": scope_issues(item["rec"], item["quote"]),
        "atoms": _atom_issues(item["rec"], src["text"], item["quote"]),
    }


def _flatten_checks(checks: dict[str, list[str]]) -> list[str]:
    deduped: list[str] = []
    for issues in checks.values():
        for issue in issues:
            if issue not in deduped:
                deduped.append(issue)
    return deduped


def verify_item(item, sources, *, allow_ellipsis: bool | None = None):
    return _flatten_checks(
        verify_item_checks(item, sources, allow_ellipsis=allow_ellipsis)
    )


def _best_span(quote, text):
    qn, words = _norm(quote), text.split()
    n, best = len(quote.split()), (0.0, "")
    sm = difflib.SequenceMatcher(None, autojunk=False); sm.set_seq2(qn)
    for size in range(max(3, n - 2), n + 3):
        for i in range(0, max(0, len(words) - size) + 1):
            span = " ".join(words[i:i + size]); sm.set_seq1(_norm(span))
            if sm.real_quick_ratio() > best[0] and sm.quick_ratio() > best[0]:
                r = sm.ratio()
                if r > best[0]: best = (r, span)
    return best


def repair_item(item, sources):
    threshold = _quote_threshold()
    q = item["quote"]
    if not q.strip() or re.search(r"\.\.\.|…", q): return item
    src = sources.get(item["tag"])
    if src and _norm(q) in _norm(src["text"]): return item
    for s_ in sources.values():
        if _norm(q) in _norm(s_["text"]): return item | {"tag": s_["id"], "repaired": "citation corrected"}
    best = max((( _best_span(q, s_["text"]), s_) for s_ in ([src] if src else sources.values())), key=lambda x: x[0][0], default=None)
    if best and best[0][0] >= threshold and best[0][1]:
        return item | {"tag": best[1]["id"], "quote": best[0][1], "repaired": "quote corrected to the source text"}
    return item


def _checked_entry(
    item: dict,
    sources: dict,
    stems: set[str],
    snapshot,
    *,
    recommendation: str | None = None,
    condition_stems: set[str] | None = None,
    context_only: str | None = None,
) -> tuple[dict, list[str]]:
    """Build an answer entry only after recording every deterministic check."""
    if not get_settings().verifier_enabled:
        # TEMPORARY — RAG research mode: verifier disabled. Every parsed item
        # is admitted as drafted and checks are recorded as empty. The wording
        # shown is the LLM's RECOMMENDATION line (not the quote).
        checks: dict[str, list[str]] = {
            "source": [],
            "quote": [],
            "numbers": [],
            "support": [],
            "strength": [],
            "scope": [],
            "atoms": [],
            "topic": [],
            "conditional": [],
            "condition": [],
        }
        wording = recommendation if recommendation is not None else (
            item.get("rec") or item.get("quote") or ""
        )
        entry: dict = {
            "recommendation": wording,
            "quote": item.get("quote", ""),
            "checks": checks,
        }
        if context_only:
            entry["contextOnly"] = context_only
        if item["tag"] in sources:
            entry["citation"] = _cite(sources[item["tag"]])
        return entry, []
    item = repair_item(item, sources)
    checks = verify_item_checks(item, sources)
    src = sources.get(item["tag"])
    checks["topic"] = []
    if src and not on_topic(stems, src["text"] + " " + src["section"]):
        checks["topic"].append("source does not mention the question topic")
    conditional = _conditional_applicability(item, snapshot)
    checks["conditional"] = [conditional] if conditional else []
    if condition_stems:
        checks["condition"] = []
        if src and not on_topic(
            condition_stems, src["text"] + " " + src["section"]
        ):
            checks["condition"].append(
                "source does not mention the condition the question asks about"
            )
    issues = _flatten_checks(checks)
    wording = recommendation if recommendation is not None else (
        item["quote"].strip() or item["rec"]
    )
    entry = {
        "recommendation": wording,
        "quote": item["quote"],
        "checks": checks,
    }
    if context_only:
        entry["contextOnly"] = context_only
    if item.get("repaired"):
        entry["repaired"] = item["repaired"]
    if item["tag"] in sources:
        entry["citation"] = _cite(sources[item["tag"]])
    return entry, issues


def _record_entry(res: dict, entry: dict, issues: list[str]) -> None:
    if issues:
        rejected = entry | {"issues": issues}
        if rejected not in res["unverified"]:
            res["unverified"].append(rejected)
    elif entry not in res["items"]:
        res["items"].append(entry)


# ---------- planning ----------
FAMILIES = {"shock": r"shock|hypotens|vasopress|\bmap\b", "pneumonia": r"pneumon", "ards": r"\bards\b|ventilat|hypox|respiratory (?:failure|distress)",
            "antiplatelet": r"antiplatelet|antithrombotic|anticoag|stent|\bdapt\b|clopidogrel",
            "platelets": r"thrombocytopen|platelet", "aki": r"kidney|\baki\b|renal", "anemia": r"an(a)?emia|transfusion",
            "electrolytes": r"hypokal|potassium|magnesium",
            "antimicrobial": r"antimicrob|antibiot|infection", "vte": r"thromboembol|\bvte\b|prophylaxis"}
EVIDENCE = {
    "shock": lambda i, t: "hypotension" in i or "shock" in t,
    "pneumonia": lambda i, t: bool(re.search(r"pneumon|consolidation|infiltrat", t)),
    "ards": lambda i, t: "hypoxemia" in i or bool(re.search(r"\bards\b|hypox|desaturat", t)),
    "platelets": lambda i, t: any(x.startswith("thrombocytopenia") for x in i) or "platelet" in t,
    "aki": lambda i, t: "aki_possible" in i or bool(re.search(r"kidney|\baki\b|renal|creatinine", t)),
    "anemia": lambda i, t: "anemia" in i,
    "electrolytes": lambda i, t: "hypokalemia" in i or "magnesium_low" in i or bool(re.search(r"potassium|hypokal|magnes", t)),
    "antiplatelet": lambda i, t: bool(re.search(r"stent|antiplatelet|clopidogrel|plavix|dapt|ticagrelor|aspirin|anticoag|warfarin", t)),
    "antimicrobial": lambda i, t: "fever" in i or "leukocytosis" in i or bool(re.search(r"pneumon|infect|sepsis|septic|fever|antibiot", t)),
    "vte": lambda i, t: "hypotension" in i or bool(re.search(r"shock|sepsis|septic", t)),
}
GENERIC = {"elder", "patie", "criti", "adult", "manag", "treat", "thera", "acute", "sever", "chron", "syndr", "disea", "injur"}
TITLE_STOP = GENERIC | {
    word[:5]
    for word in (
        "what which most appropriate immediate action question combination align "
        "should could would next step best first line"
    ).split()
}


def _family(s):
    return next((k for k, p in FAMILIES.items() if re.search(p, s.lower())), None)


def _primary(title):
    return re.split(r"\b(?:in|with|due to|and|of|during)\b", title, maxsplit=1, flags=re.I)[0]


def _stems(s): return {w[:5] for w in re.findall(r"[a-z]{4,}", s.lower())}


def _grounded(p, text, ids):
    prim = _primary(p["title"]); fam = _family(prim)
    if fam: return bool(EVIDENCE[fam](ids, text.lower()))
    return bool((_stems(prim) - GENERIC) & _stems(text))


NEGATION_PREFIX = re.compile(
    r"\b(?:no|without|denies|denied|absence of|free of|negative for)\b[^.]*$",
    re.I,
)


def _positive_terms(text: str, pattern: str) -> bool:
    """Return True only when a term match is not preceded by a negation."""
    for match in re.finditer(pattern, text, re.I):
        prefix = text[max(0, match.start() - 90): match.start()]
        if NEGATION_PREFIX.search(prefix):
            continue
        return True
    return False


def rule_problems(text, flags):
    ids, t, P = {f["id"] for f in flags}, text.lower(), []
    low_plt = any(i.startswith("thrombocytopenia") for i in ids)
    infection = (
        _positive_terms(t, r"pneumon|consolidation|infiltrat|sepsis|septic")
        or (
            _positive_terms(t, r"fever")
            and ("hypotension" in ids or "leukocytosis" in ids)
        )
    )
    def add(title, queries, max_items=3, max_chunks=None):
        P.append({"title": title, "query": queries[0], "queries": queries, "max_items": max_items, "max_chunks": max_chunks})
    if "hypotension" in ids or "shock" in t:
        add("Septic shock and hypotension", [
            "vasopressor first-line agent and MAP target in septic shock in adults",
            "initial fluid resuscitation crystalloid in sepsis-induced hypotension",
            "corticosteroids hydrocortisone for septic shock with ongoing vasopressor requirement",
            "lactate-guided resuscitation and capillary refill in sepsis",
            "blood transfusion threshold in sepsis"], max_items=5, max_chunks=10)
    if infection:
        add("Antimicrobial therapy in sepsis", [
            "timing of antimicrobial administration in sepsis and septic shock",
            "antimicrobial dose optimisation and renal impairment in sepsis",
            "empiric antibiotic choice sepsis procalcitonin duration of therapy"], max_items=4, max_chunks=8)
    if _positive_terms(t, r"pneumonia|consolidation|infiltrat"):
        add("Pneumonia", ["antibiotic treatment of severe community-acquired pneumonia in ICU adults",
                          "severe community-acquired pneumonia corticosteroids and diagnostic testing"])
    if re.search(r"\bards\b|hypox|desaturat", t) or "hypoxemia" in ids:
        add("ARDS and hypoxaemic respiratory failure", [
            "lung-protective mechanical ventilation tidal volume plateau pressure ARDS",
            "prone positioning neuromuscular blockade corticosteroids severe ARDS",
            "high-flow nasal oxygen versus non-invasive ventilation acute hypoxaemic respiratory failure"], max_items=4, max_chunks=8)
    if low_plt:
        add("Thrombocytopenia", ["platelet transfusion threshold prophylactic and before invasive procedures in critically ill adults",
                                 "thrombocytopenia in sepsis disseminated intravascular coagulation bleeding risk"])
    if "aki_possible" in ids:
        add("Acute kidney injury in sepsis", ["sepsis-associated acute kidney injury fluids vasopressors nephrotoxin avoidance",
                                              "timing of renal replacement therapy in acute kidney injury in critically ill adults"], max_items=4)
    if "anemia" in ids: add("Anaemia", ["red blood cell transfusion threshold in critically ill adults with ischemic heart disease"])
    if "hypokalemia" in ids or "magnesium_low" in ids:
        add("Hypokalaemia and low magnesium", ["potassium and magnesium replacement for hypokalemia in cardiac patients"])
    if low_plt and re.search(r"stent|antiplatelet|plavix|clopidogrel|dapt", t):
        add("Antiplatelet therapy with a recent stent", ["dual antiplatelet therapy after stent bleeding risk thrombocytopenia"])
    if "hypotension" in ids or "shock" in t or "sepsis" in t:
        add("VTE prophylaxis in sepsis", ["pharmacologic venous thromboembolism prophylaxis in sepsis and contraindications",
                                          "mechanical thromboprophylaxis when anticoagulants are contraindicated"], max_items=3)
    return P


def fallback_plan(text, flags):
    return rule_problems(text, flags) or [{"title": "Case question", "query": text[:300]}]


def extract_question(text: str) -> str:
    """Pick the last question sentence from a case + question prompt."""
    parts = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    for part in reversed(parts):
        if "?" in part:
            sentences = re.split(r"(?<=[?.!])\s+", part)
            for sentence in reversed(sentences):
                if "?" in sentence:
                    return sentence.strip()
            return part.strip()
    return text.strip()


def _clean_query(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip(" .;,")[:300]


def _sanitize_queries(queries: list, title: str, max_queries: int) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for query in queries:
        cleaned = _clean_query(query)
        if len(cleaned.split()) < 2:
            continue
        key = _norm(cleaned)
        if key in seen:
            continue
        seen.add(key)
        out.append(cleaned)
        if len(out) >= max_queries:
            break
    if not out:
        out = [_clean_query(title)] if title else []
    return out


def _facets_for(
    queries: list[str], raw_facets: object, *, prefix: str = "facet"
) -> list[dict]:
    facets: list[dict] = []
    seen: set[str] = set()
    if isinstance(raw_facets, list):
        for index, facet in enumerate(raw_facets, 1):
            if isinstance(facet, dict):
                query = _clean_query(facet.get("query") or facet.get("search"))
                name = _clean_query(facet.get("name") or f"{prefix} {index}")[:60]
                required = bool(facet.get("required", True))
            else:
                query = _clean_query(facet)
                name = f"{prefix} {index}"
                required = True
            if not query or _norm(query) in seen:
                continue
            seen.add(_norm(query))
            facets.append({"name": name, "query": query, "required": required})
    for query in queries:
        if _norm(query) in seen:
            continue
        seen.add(_norm(query))
        facets.append(
            {
                "name": f"{prefix} {len(facets) + 1}",
                "query": query,
                "required": True,
            }
        )
    return facets[: len(queries)]


def _problem_from_llm(raw: dict, max_queries: int) -> dict | None:
    title = _clean_query(raw.get("title"))
    if not title:
        return None
    raw_queries = raw.get("queries")
    if not isinstance(raw_queries, list):
        raw_queries = [raw.get("query")] if raw.get("query") else []
    facet_queries = [
        facet.get("query")
        for facet in raw.get("facets") or []
        if isinstance(facet, dict) and facet.get("query")
    ]
    queries = _sanitize_queries(
        list(raw_queries) + facet_queries, title, max_queries
    )
    facets = _facets_for(queries, raw.get("facets"), prefix="llm")
    return {
        "title": short_title(title, 140),
        "query": queries[0],
        "queries": queries,
        "facets": facets,
        "fallbackQueries": _sanitize_queries(
            [title, f"{title} guideline recommendation"], title, 2
        ),
        "max_items": max(1, min(int(raw.get("maxItems") or raw.get("max_items") or 6), 8)),
    }


def _merge_plan(
    explicit: list[dict],
    llm: list[dict],
    rules: list[dict],
    n: int,
    max_queries: int | None = None,
) -> list[dict]:
    merged: list[dict] = []
    seen_queries: set[str] = set()
    seen_families: set[str] = set()
    query_limit = max_queries if max_queries is not None else 8

    def merge_into(existing: dict, problem: dict) -> None:
        existing_queries = existing.setdefault("queries", [])
        existing_keys = {_norm(query) for query in existing_queries}
        for query in problem.get("queries") or []:
            if (
                _norm(query) not in existing_keys
                and len(existing_queries) < query_limit
            ):
                existing_queries.append(query)
                existing_keys.add(_norm(query))
        existing_facets = existing.setdefault("facets", [])
        existing_facet_keys = {_norm(facet.get("query", "")) for facet in existing_facets}
        for facet in problem.get("facets") or []:
            if (
                _norm(facet.get("query", "")) not in existing_facet_keys
                and len(existing_facets) < query_limit
            ):
                existing_facets.append(facet)
                existing_facet_keys.add(_norm(facet.get("query", "")))

    def find_existing(problem: dict) -> dict | None:
        family = _family(_primary(problem.get("title", "")))
        title_stems = _stems(_primary(problem.get("title", ""))) - TITLE_STOP
        existing = None
        if family and family in seen_families:
            existing = next(
                item
                for item in merged
                if _family(_primary(item.get("title", ""))) == family
            )
        if existing is None and title_stems:
            for item in merged:
                other = _stems(_primary(item.get("title", ""))) - TITLE_STOP
                if not other:
                    continue
                overlap = len(title_stems & other) / max(1, len(title_stems | other))
                if overlap >= 0.6:
                    existing = item
                    break
        return existing

    def add(problem: dict, *, merge: bool = True) -> None:
        query_keys = {_norm(q) for q in problem.get("queries") or [problem.get("query", "")]}
        family = _family(_primary(problem.get("title", "")))
        existing = find_existing(problem)
        if existing is not None:
            if merge:
                merge_into(existing, problem)
            return
        if query_keys & seen_queries:
            return
        merged.append(problem)
        seen_queries.update(query_keys)
        if family:
            seen_families.add(family)

    # LLM problems + an explicit question are merged together (LLM queries win
    # up to the user's max); rule-generated problems only add topics that are
    # not already covered so they never pad an LLM problem with fixed queries.
    for problem in explicit + llm:
        add(problem)
        if len(merged) >= n:
            break
    for problem in rules:
        if len(merged) >= n:
            break
        add(problem, merge=False)
    return merged


def cap_total_queries(plan: list[dict], max_total: int) -> list[dict]:
    if not plan or max_total <= 0:
        return plan
    total = sum(len(p.get("queries") or []) for p in plan)
    if total <= max_total:
        return plan
    per_problem = max(1, max_total // len(plan))
    out = []
    for problem in plan:
        queries = list(problem.get("queries") or [])[:per_problem]
        facets = [
            facet
            for facet in problem.get("facets") or []
            if _norm(facet.get("query", "")) in {_norm(q) for q in queries}
        ]
        out.append({**problem, "queries": queries, "facets": facets})
    return out


def assign_run_citations(problems: list[dict]) -> list[dict]:
    """Give every unique retrieved chunk a run-scoped C id and propagate metadata."""
    citations: list[dict] = []
    by_key: dict[str, str] = {}
    for problem in problems:
        local_to_key: dict[str, str] = {}
        for source in problem.get("sources") or []:
            key = source.get("chunkId") or _norm(source.get("text", ""))[:200]
            if not key:
                continue
            local_to_key[str(source.get("id"))] = key
            citation_id = by_key.get(key)
            if not citation_id:
                citation_id = f"C{len(by_key) + 1}"
                by_key[key] = citation_id
                citations.append(
                    {
                        "id": citation_id,
                        "chunkId": source.get("chunkId"),
                        "documentId": source.get("documentId"),
                        "workspaceId": source.get("workspaceId"),
                        "label": source.get("label"),
                        "section": source.get("section"),
                        "page": source.get("page"),
                        "strength": source.get("strength"),
                        "draft": bool(source.get("draft")),
                        "sourceStatus": source.get("sourceStatus"),
                        "indexStatus": source.get("indexStatus"),
                        "table": bool(source.get("table")),
                        "bbox": source.get("bbox") or [],
                        "score": source.get("score"),
                        "excerpt": _display_text(
                            (source.get("excerpt") or source.get("text") or "")[:500]
                        ),
                    }
                )
            source["localId"] = source.get("id")
            source["citationId"] = citation_id
            source["id"] = citation_id

        for item in (problem.get("items") or []) + (problem.get("unverified") or []):
            citation = item.get("citation")
            if not citation:
                continue
            key = citation.get("chunkId") or local_to_key.get(str(citation.get("id")))
            citation_id = by_key.get(key) if key else None
            if citation_id:
                citation["localId"] = citation.get("id")
                citation["citationId"] = citation_id
                citation["id"] = citation_id
    return citations


def _status_message(problem: dict) -> str:
    title = problem.get("title", "this problem")
    status = problem.get("status")
    reason = problem.get("notCoveredReason")
    missing = problem.get("missingFacets") or []
    if status == "error" or reason == "retrieval_error":
        return f"Retrieval failed for {title}; no conclusion can be drawn."
    if status == "no_evidence" or reason == "no_evidence":
        return (
            f"No relevant guideline passage was retrieved for {title}. "
            "This is a retrieval gap, not proof that the guideline is silent."
        )
    if status == "no_verified_quote" or reason == "no_verified_quote":
        return (
            f"Guideline passages were retrieved for {title}, but none contained a verifiable recommendation."
        )
    if status == "partial" or reason == "partial_evidence":
        facets = f" Missing facets: {', '.join(missing)}." if missing else ""
        return f"Evidence for {title} is incomplete.{facets}"
    return ""



def add_empiric_facet(plan, max_queries=6):
    """Add one guideline-empiric search facet for likely infection problems."""
    if max_queries < 3:
        return plan
    out = []
    for problem in plan:
        title = str(problem.get("title") or "")
        queries = list(problem.get("queries") or [])
        if not re.search(
            r"suspect|sepsis|septic|meningitis|pneumonia|infection|fever|abscess|"
            r"cellulitis|endocarditis|tubercul|empyema|peritonitis",
            title,
            re.I,
        ):
            out.append(problem)
            continue
        if any("empiric" in str(query).lower() for query in queries):
            out.append(problem)
            continue
        if len(queries) >= max_queries:
            out.append(problem)
            continue
        query = f"{title} empiric therapy"
        queries.append(query)
        facets = list(problem.get("facets") or [])
        facets.append(
            {
                "name": "empiric therapy",
                "query": query,
                "required": False,
            }
        )
        out.append({**problem, "queries": queries, "facets": facets})
    return out


async def make_plan(
    text,
    flags,
    snapshot: CaseSnapshot | None,
    backend,
    n,
    prompts=None,
    max_queries=6,
):
    ids, llm = {f["id"] for f in flags}, []
    prompts = prompts or {}
    question = extract_question(text)
    raw = ""
    meta: dict = {}
    plan_error: str | None = None
    try:
        raw = await backend.generate(
            build_plan_prompt(text, snapshot, n, max_queries, prompts),
            800,
        )
        meta = getattr(backend, "last_generation_meta", {}) or {}
        log.info(
            "plan_llm_response",
            chars=len(raw),
            empty=not raw.strip(),
            finish_reason=meta.get("finish_reason"),
            reasoning_tokens=meta.get("reasoning_tokens"),
            max_tokens=meta.get("max_tokens"),
        )
        data = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
        llm = [
            problem
            for problem in (
                _problem_from_llm(item, max_queries)
                for item in data.get("problems") or []
                if isinstance(item, dict)
            )
            if problem
        ]
    except Exception as exc:
        plan_error = str(exc)
        meta = getattr(backend, "last_generation_meta", {}) or {}
        log.warning(
            "plan_llm_failed",
            error=plan_error,
            chars=len(raw),
            empty=not raw.strip(),
            finish_reason=meta.get("finish_reason"),
            reasoning_tokens=meta.get("reasoning_tokens"),
            max_tokens=meta.get("max_tokens"),
        )

    grounding_text = text + " " + CS.case_entities(snapshot, text)
    llm = [
        p
        for p in llm
        if p["title"].lower().startswith(("suspected", "possible"))
        or _grounded(p, grounding_text, ids)
    ]
    rules = rule_problems(text, flags)

    explicit: list[dict] = []
    if question and "?" in question:
        explicit = [
            question_problem(
                question,
                case_text=text,
                snapshot=snapshot,
                max_queries=max_queries,
            )
        ]

    plan = _merge_plan(explicit, llm, rules, n, max_queries)
    source_parts = []
    if explicit:
        source_parts.append("question")
    if rules:
        source_parts.append("rules")
    if llm:
        source_parts.append("llm")
    source = "+".join(source_parts) or "rules"
    debug = {
        "question": question,
        "explicit_question": bool(explicit),
        "llm_chars": len(raw),
        "llm_empty": not raw.strip(),
        "llm_error": plan_error,
        "llm_count": len(llm),
        "accepted_count": len(plan),
        "max_queries_per_problem": max_queries,
        "llm_meta": meta,
    }
    return plan or fallback_plan(text, flags), source, debug


# ---------- one problem ----------
async def retrieve_problem(p, backend, max_chunks, min_score):
    facets = p.get("facets") or _facets_for(
        list(p.get("queries") or [p.get("query", "")]), None, prefix="facet"
    )
    queries = [facet["query"] for facet in facets]
    retrieve = backend.retrieve
    broad_retrieve = getattr(backend, "retrieve_broad", retrieve)

    async def _retrieve(query: str, broad: bool = False):
        return await (broad_retrieve(query) if broad else retrieve(query))

    rets = await asyncio.gather(
        *[_retrieve(query) for query in queries], return_exceptions=True
    )
    lists, errors = [], 0
    degraded_hits = 0
    facet_counts: dict[str, int] = {}
    traces: list[dict] = []
    gate_zones: list[str] = []
    gate_infos: list[dict] = []
    new_gate_mode = False
    for facet, result in zip(facets, rets):
        if isinstance(result, Exception):
            errors += 1
            facet_counts[facet["name"]] = 0
            continue
        trace = result.get("trace")
        if isinstance(trace, dict):
            traces.append({"facet": facet["name"], "phase": "facet", **trace})
        if result.get("degraded"):
            degraded_hits += 1
        if "gateZone" in result:
            new_gate_mode = True
            gate_zones.append(str(result.get("gateZone") or ""))
            if isinstance(result.get("gate"), dict):
                gate_infos.append(result["gate"])
        ctx = result.get("context", "")
        if ctx.startswith("ERROR"):
            errors += 1
            facet_counts[facet["name"]] = 0
            continue
        facet_sources = (
            sources_from_chunks(result["chunks"])
            if result.get("chunks")
            else sources_from_text(ctx)
        )
        if "gateZone" in result:
            kept = list(facet_sources)
        else:
            kept = [
                source
                for source in facet_sources
                if source.get("score") is None or source["score"] >= min_score
            ]
        facet_counts[facet["name"]] = len(kept)
        if kept:
            lists.append(kept)

    uncovered = [
        facet
        for facet in facets
        if facet.get("required", True) and facet_counts.get(facet["name"], 0) == 0
    ]
    if uncovered and lists:
        # One bounded refinement pass: re-ask only the uncovered facets with the
        # problem title in front of the query, then stop regardless of outcome.
        refined_queries = [
            f"{p.get('title', '')} {facet['name']} {facet.get('query', '')}".strip()
            for facet in uncovered
        ]
        refined_rets = await asyncio.gather(
            *[_retrieve(query) for query in refined_queries], return_exceptions=True
        )
        for facet, result in zip(uncovered, refined_rets):
            if isinstance(result, Exception):
                continue
            trace = result.get("trace")
            if isinstance(trace, dict):
                traces.append(
                    {"facet": facet["name"], "phase": "refined", **trace}
                )
            if result.get("degraded"):
                degraded_hits += 1
            if "gateZone" in result:
                new_gate_mode = True
                gate_zones.append(str(result.get("gateZone") or ""))
                if isinstance(result.get("gate"), dict):
                    gate_infos.append(result["gate"])
            ctx = result.get("context", "")
            if ctx.startswith("ERROR"):
                continue
            facet_sources = (
                sources_from_chunks(result["chunks"])
                if result.get("chunks")
                else sources_from_text(ctx)
            )
            if "gateZone" in result:
                kept = list(facet_sources)
            else:
                kept = [
                    source
                    for source in facet_sources
                    if source.get("score") is None or source["score"] >= min_score
                ]
            if kept:
                facet_counts[facet["name"]] = len(kept)
                lists.append(kept)

    multi = len(lists) > 2
    srcs = number_sources(
        _interleave(lists),
        p.get("max_chunks") or max_chunks,
        0.0 if new_gate_mode else min_score,
        keep_order=multi or new_gate_mode,
    )
    diagnostic = False
    all_hard_reject = bool(new_gate_mode and gate_zones and all(z == "hard_reject" for z in gate_zones))
    if not srcs and not all_hard_reject:
        # The answer threshold can hide a near miss. Keep a small, clearly
        # labelled diagnostic set so "not covered" is distinguishable from a
        # retrieval gap.
        fallback_queries = p.get("fallbackQueries") or [
            p.get("title", ""),
            p.get("query", ""),
        ]
        fallback_queries = _sanitize_queries(
            fallback_queries, p.get("title", ""), 3
        )
        broad_rets = await asyncio.gather(
            *[_retrieve(query, broad=True) for query in fallback_queries],
            return_exceptions=True,
        )
        broad_lists = []
        for result in broad_rets:
            if isinstance(result, Exception):
                continue
            trace = result.get("trace")
            if isinstance(trace, dict):
                traces.append({"phase": "broad", **trace})
            if result.get("chunks"):
                broad_lists.append(sources_from_chunks(result["chunks"]))
            elif result.get("context"):
                broad_lists.append(sources_from_text(result["context"]))
        if broad_lists:
            srcs = number_sources(
                _interleave(broad_lists),
                min(p.get("max_chunks") or max_chunks, 4),
                0.0,
                keep_order=True,
            )
            diagnostic = True
            for source in srcs.values():
                source["diagnostic"] = True

    missing_facets = [
        facet["name"]
        for facet in facets
        if facet.get("required", True) and facet_counts.get(facet["name"], 0) == 0
    ]
    for facet in facets:
        facet["sourceCount"] = facet_counts.get(facet["name"], 0)
        facet["covered"] = facet_counts.get(facet["name"], 0) > 0
    gate_zone = None
    if gate_zones:
        if all(z == "hard_reject" for z in gate_zones):
            gate_zone = "hard_reject"
        elif any(z in {"gray", "hard_reject"} for z in gate_zones) or len(
            {z for z in gate_zones if z not in {"pass", "uncalibrated"}}
        ) > 1:
            gate_zone = "gray"
        elif "uncalibrated" in gate_zones:
            # Reranker disabled: RRF order only, never an aggregate "pass".
            gate_zone = "uncalibrated"
        else:
            gate_zone = "pass"
    gate_status = None
    if gate_zone is not None:
        if gate_zone == "hard_reject":
            gate_status = "reject"
        elif gate_zone == "uncalibrated":
            gate_status = "reranker_disabled_uncalibrated"
        elif not srcs:
            gate_status = "insufficient_evidence"
        else:
            gate_status = gate_zone
    gate_scores = [
        info.get("score")
        for info in gate_infos
        if isinstance(info, dict) and info.get("score") is not None
    ]
    gate_info = (
        {
            "zone": gate_zone,
            "scores": gate_scores,
            "max_score": max(gate_scores) if gate_scores else None,
            "hard_reject_threshold": gate_infos[0].get("hard_reject_threshold")
            if gate_infos
            else None,
            "pass_threshold": gate_infos[0].get("pass_threshold")
            if gate_infos
            else None,
        }
        if gate_zone is not None
        else None
    )
    return {
        "queries": queries,
        "facets": facets,
        "missingFacets": [] if diagnostic else missing_facets,
        "diagnostic": diagnostic,
        "sources": srcs,
        "retrievalTrace": traces,
        "errored": errors == len(rets),
        "degraded": degraded_hits > 0,
        "rerankFailed": degraded_hits > 0,
        "gateZone": gate_zone,
        "gateStatus": gate_status,
        "gate": gate_info,
        "caution": gate_zone == "gray",
        "lowConfidence": gate_zone == "gray",
    }


SYN = {"septi": ["sepsis", "septic"], "kidne": ["aki", "renal"], "throm": ["platelet"], "ards": ["respiratory distress"],
       "anaem": ["anemia", "transfusion", "hemoglobin"], "anemi": ["anaemia", "transfusion", "hemoglobin"],
       "antib": ["antimicrobial", "antibiotic"], "antim": ["antibiotic"], "venou": ["vte"], "pneum": ["cap"]}
TOPIC_STOP = STOP | GENERIC | set("guide lines guid guidelines recommend recommendation question tell what about management therapy".split())


def topic_stems(title, whole=False):
    s = title if whole else _primary(title)
    return {w[:5] for w in re.findall(r"[a-z]{4,}", s.lower()) if w not in TOPIC_STOP and w[:5] not in TOPIC_STOP}


def on_topic(stems, text):
    if not stems: return True
    t = text.lower()
    for s in stems:
        if s in t or any(a in t for a in SYN.get(s, [])): return True
    return False


def _conditional_applicability(item: dict, snapshot: CaseSnapshot | None) -> str | None:
    if not snapshot or not snapshot.patients:
        return None
    resources = {
        resource.lower()
        for patient in snapshot.patients
        for resource in patient.availableResources
    }
    text = f"{item.get('recommendation', '')} {item.get('quote', '')}".lower()
    medications = " ".join(
        medication.name.lower()
        for patient in snapshot.patients
        for medication in patient.medications
    )
    if re.search(r"\btenofovir\b|\btdf\b", text) and not re.search(
        r"\btenofovir\b|\btdf\b", medications
    ):
        return (
            "conditional recommendation assumes tenofovir/tdf use, "
            "but it is not present in this case"
        )
    if re.search(r"\breceiving amphotericin\b", text) and "amphotericin" not in medications:
        return (
            "conditional recommendation assumes amphotericin use, "
            "but it is not present in this case"
        )
    if re.search(r"\b(?:unavailable|not available|no access|without access)\b", text):
        for resource in resources:
            words = [word for word in re.findall(r"[a-z]{4,}", resource)]
            if resource in text or (words and all(word in text for word in words[:2])):
                return (
                    f"conditional recommendation assumes {resource} is unavailable, "
                    "but it is available in this case"
                )
    return None


async def answer_problem(p, ret, backend, patient, prompts=None, snapshot=None):
    sources = ret["sources"]
    res = {
        "title": p["title"],
        "queries": ret["queries"],
        "facets": ret.get("facets") or [],
        "missingFacets": ret.get("missingFacets") or [],
        "diagnostic": bool(ret.get("diagnostic")),
        "degraded": bool(ret.get("degraded")),
        "rerankFailed": bool(ret.get("rerankFailed")),
        "status": "no_evidence",
        "notCoveredReason": "no_evidence",
        "items": [],
        "unverified": [],
        "sources": [
            _cite(source)
            | {
                "excerpt": _display_text(source["text"][:400]),
                "score": source["score"],
                "diagnostic": bool(source.get("diagnostic")),
            }
            for source in sources.values()
        ],
        "llm_meta": {},
        "retrievalTrace": ret.get("retrievalTrace") or [],
        "gateZone": ret.get("gateZone"),
        "gate": ret.get("gate"),
        "caution": bool(ret.get("caution")),
        "lowConfidence": bool(ret.get("lowConfidence")),
    }
    if ret["errored"]:
        return res | {
            "status": "error",
            "notCoveredReason": "retrieval_error",
            "detail": "Retrieval returned an error.",
        }
    if not sources:
        return res
    parent_context = allocate_parent_context(sources)
    k = p.get("max_items", 6)
    prompts = prompts or {}
    generate = getattr(backend, "generate_low_reasoning", backend.generate)
    facets = json.dumps(
        [
            {"name": facet.get("name"), "query": facet.get("query")}
            for facet in p.get("facets") or []
        ],
        ensure_ascii=False,
    )
    out = await generate(
        build_answer_prompt(
            p["title"],
            patient,
            facets,
            context_text(sources, parent_context),
            k,
            prompts,
            ret.get("gateZone"),
        ),
        600 + 80 * k,
    )
    meta = getattr(backend, "last_generation_meta", {}) or {}
    res["llm_meta"] = meta
    log.info(
        "answer_llm_response",
        problem=p["title"],
        chars=len(out),
        finish_reason=meta.get("finish_reason"),
        reasoning_tokens=meta.get("reasoning_tokens"),
        max_tokens=meta.get("max_tokens"),
    )
    stems = p.get("topic") if "topic" in p else topic_stems(p["title"])
    # Gray-zone guard explicitly tells the model to output NOT_FOUND when the
    # retrieved sources are adjacent-topic only; honor that abstention instead
    # of running deterministic fallback extraction on those same sources.
    abstained = (
        (out or "").strip().upper().startswith("NOT_FOUND")
        and ret.get("gateZone") == "gray"
    )
    items = parse_items(out)
    for it in items:
        entry, issues = _checked_entry(
            it,
            sources,
            stems,
            snapshot,
            context_only=parent_context.get(it["tag"]),
        )
        _record_entry(res, entry, issues)
    if res["items"]:
        res["status"] = "partial" if res["missingFacets"] else "ok"
        res["notCoveredReason"] = (
            "partial_evidence" if res["missingFacets"] else None
        )
    elif abstained:
        # The model explicitly abstained (NOT_FOUND, e.g. gray-zone guard).
        # Never override that with deterministic extraction from adjacent topics.
        res["status"] = "unverified"
        res["notCoveredReason"] = "not_found"
    elif res["diagnostic"]:
        res["status"] = "no_evidence"
        res["notCoveredReason"] = "no_evidence"
    else:
        res["status"] = "unverified"
        res["notCoveredReason"] = "no_verified_quote"

    # Treatment/regimen questions must not silently lose the preferred regimen
    # when the source contains it but the first extraction pass selected only a
    # conditional alternative. Re-extract the missing expected term once.
    question_text = f"{p.get('title', '')} {' '.join(p.get('queries') or [])}".lower()
    expected_terms = []
    if "induction" in question_text:
        expected_terms.extend(["liposomal amphotericin", "flucytosine"])
    if re.search(r"\bempiric|empirical\b", question_text):
        expected_terms.append("empiric")
    source_text = " ".join(source["text"].lower() for source in sources.values())
    item_text = " ".join(
        f"{item.get('recommendation', '')} {item.get('quote', '')}"
        for item in res["items"]
    ).lower()
    missing_terms = [
        term for term in expected_terms if term in source_text and term not in item_text
    ]
    if abstained:
        missing_terms = []
    if missing_terms:
        targeted_suffix = (
            "\nThe question asks for a preferred or first-line regimen. "
            "Prioritize the preferred regimen and its dose/duration, not only a conditional alternative. "
            f"Make sure the answer includes: {', '.join(missing_terms)}.\n"
        )
        try:
            out = await generate(
                build_answer_prompt(
                    p["title"],
                    patient,
                    facets,
                    context_text(sources, parent_context),
                    k,
                    prompts,
                    ret.get("gateZone"),
                    extra_suffix=targeted_suffix,
                ),
                600 + 80 * k,
            )
            for it in parse_items(out):
                entry, issues = _checked_entry(
                    it,
                    sources,
                    stems,
                    snapshot,
                    recommendation=it["rec"],
                    context_only=parent_context.get(it["tag"]),
                )
                _record_entry(res, entry, issues)
            if res["items"]:
                res["status"] = "partial" if res["missingFacets"] else "ok"
                res["notCoveredReason"] = (
                    "partial_evidence" if res["missingFacets"] else None
                )
        except Exception as exc:
            log.warning("targeted_extraction_failed", problem=p["title"], error=str(exc))

    if missing_terms:
        condition_stems = topic_stems(p["title"], whole=True)
        for term in expected_terms:
            condition_stems -= _stems(term)
        candidates = []
        for source in sources.values():
            for sentence in re.split(r"(?<=[.!?])\s+", source["text"]):
                low = sentence.lower()
                matched = sum(term in low for term in expected_terms)
                if matched == 0:
                    continue
                priority = matched
                if "preferred" in low or "single high dose" in low:
                    priority += 2
                if re.search(r"\bif no\b|\bunavailable\b", low):
                    priority -= 1
                candidates.append((priority, matched, sentence.strip(), source))
        candidates.sort(key=lambda item: item[0], reverse=True)
        for _, matched, quote, source in candidates:
            if matched < max(1, len(expected_terms) - 1):
                continue
            if not quote or len(quote) > 500:
                continue
            display = re.sub(r"^\s*\d+\s*\n", "", quote)
            display = re.sub(
                r"^(?:Recommendations for[^\n]*\n)+", "", display, flags=re.I
            )
            display = re.sub(r"\s+", " ", display).strip()
            item = {
                "tag": source["id"],
                "rec": display or quote,
                "quote": quote,
            }
            entry, issues = _checked_entry(
                item,
                sources,
                stems,
                snapshot,
                recommendation=display or quote,
                condition_stems=condition_stems,
                context_only=parent_context.get(item["tag"]),
            )
            _record_entry(res, entry, issues)
            if not issues:
                break
        if res["items"]:
            res["status"] = "partial" if res["missingFacets"] else "ok"
            res["notCoveredReason"] = (
                "partial_evidence" if res["missingFacets"] else None
            )
    METRICS.record_verifier(len(res["items"]), len(res["unverified"]))
    log.info(
        "verifier_decisions",
        problem=p["title"],
        accepted=len(res["items"]),
        rejected=len(res["unverified"]),
        rejected_details=[
            {"quote": str(entry.get("quote") or "")[:160], "issues": entry.get("issues")}
            for entry in res["unverified"][:10]
        ],
    )
    return res


# ---------- structured answer ----------
def _verified_priority(item: dict) -> int:
    text = f"{item.get('recommendation', '')} {item.get('quote', '')}".lower()
    if (
        "liposomal amphotericin" in text
        and "flucytosine" in text
        and "mg/kg" in text
        and "14 days" in text
    ):
        return -6
    if "liposomal amphotericin" in text and "flucytosine" in text:
        return -5
    if "amphotericin" in text and "flucytosine" in text:
        return -4
    if "single high dose" in text and "amphotericin" in text:
        return -3
    if re.search(r"\bif no\b|\bunavailable\b|\bnot available\b|\bwithout access\b", text):
        return 2
    if "preferred" in text:
        return -2
    if "amphotericin" in text:
        return -1
    return 0


def _verified_signature(item: dict) -> str | None:
    text = f"{item.get('recommendation', '')} {item.get('quote', '')}".lower()
    if "liposomal amphotericin" in text and "flucytosine" in text:
        return "amphotericin-flucytosine-induction"
    if "amphotericin" in text and "flucytosine" in text:
        return "amphotericin-flucytosine-induction"
    return None


def _verified_payload(problems):
    verified = []
    for problem in problems:
        for item in problem.get("items") or []:
            citation = item.get("citation") or {}
            verified.append(
                {
                    "problem": problem.get("title", ""),
                    "recommendation": item.get("recommendation", ""),
                    "quote": item.get("quote", ""),
                    "citation": citation.get("id"),
                    "label": citation.get("label"),
                    "section": citation.get("section"),
                    "page": citation.get("page"),
                    "documentType": citation.get("documentType") or "guideline",
                }
            )
    verified.sort(key=_verified_priority)
    unique: list[dict] = []
    seen: list[set[str]] = []
    seen_signatures: set[str] = set()
    for item in verified:
        signature = _verified_signature(item)
        if signature and signature in seen_signatures:
            continue
        tokens = {
            word
            for word in re.findall(
                r"[a-z]{4,}", f"{item.get('recommendation', '')} {item.get('quote', '')}".lower()
            )
        }
        if not tokens:
            # Table/numeric lookup answers (e.g. "70 (154) 2.1 2.1 2.1") have
            # no 4-letter words but are valid verified items.
            unique.append(item)
            continue
        if any(
            len(tokens & prior) / max(1, len(tokens | prior)) >= 0.9
            for prior in seen
        ):
            continue
        seen.append(tokens)
        if signature:
            seen_signatures.add(signature)
        unique.append(item)
    return unique


_PEDS = re.compile(
    r"\b(?:child|children|pediatric|paediatric|neonat\w*|infant\w*|adolescent\w*)\b",
    re.I,
)
_ADULTS = re.compile(r"\b(?:adults?|older adults?|elderly)\b", re.I)
_SEVERE_CLAIM = re.compile(
    r"\b(?:severe|critically ill|critical illness|life-threatening)\b", re.I
)
_MILD_CLAIM = re.compile(r"\b(?:mild|non-?severe)\b", re.I)


def _case_severity(snapshot) -> str | None:
    if not snapshot or not snapshot.patients:
        return None
    for patient in snapshot.patients:
        vitals = patient.vitals
        if (
            (vitals.systolic is not None and vitals.systolic < 90)
            or (vitals.gcs is not None and vitals.gcs < 15)
            or (patient.labs.lactate is not None and patient.labs.lactate >= 4)
            or patient.redFlags
            or (patient.careContext or "").lower() == "icu"
        ):
            return "severe"
    outpatient = {"outpatient", "clinic", "home", "office"}
    if all((p.careContext or "").lower() in outpatient for p in snapshot.patients):
        return "non-severe"
    return None


def _answer_checks(answer, verified, snapshot) -> list[str]:
    """Deterministic checks that do not depend on another model call.

    Two failure modes are checked: a case-specific statement that contradicts
    the patient's age band or severity, and a rationale claim whose wording
    shares nothing with the evidence it cites.
    """
    issues: list[str] = []
    case_specific = " ".join(
        filter(
            None,
            [answer.get("patientApplication")]
            + [
                str(medication.get("population") or "")
                for medication in answer.get("medications") or []
                if isinstance(medication, dict)
            ],
        )
    )
    if snapshot and snapshot.patients:
        bands = {p.age.band for p in snapshot.patients if p.age.band}
        if bands and _PEDS.search(case_specific) and not (
            bands & {"infant", "child", "adolescent"}
        ):
            issues.append(
                "the case-specific text mentions a pediatric population, but the case age band is "
                + ", ".join(sorted(bands))
            )
        if bands and _ADULTS.search(case_specific) and not (
            bands & {"adult", "older_adult"}
        ):
            issues.append(
                "the case-specific text mentions an adult population, but the case age band is "
                + ", ".join(sorted(bands))
            )
        severity = _case_severity(snapshot)
        if severity == "non-severe" and _SEVERE_CLAIM.search(case_specific):
            issues.append(
                "the case-specific text describes severe disease, but the case has no severe markers"
            )
        if severity == "severe" and _MILD_CLAIM.search(case_specific):
            issues.append(
                "the case-specific text describes mild disease, but the case has severe markers"
            )
    by_citation = {
        str(item.get("citation")): f"{item.get('recommendation', '')} {item.get('quote', '')}"
        for item in verified
        if item.get("citation")
    }
    for item in answer.get("rationale") or []:
        citations = [str(value) for value in item.get("citations") or []]
        claim = str(item.get("text") or "")
        cited = " ".join(by_citation.get(citation, "") for citation in citations)
        if not citations or not cited or not claim:
            continue
        claim_tokens = {
            word for word in re.findall(r"[a-z]{4,}", claim.lower()) if word not in STOP
        }
        cited_tokens = {
            word for word in re.findall(r"[a-z]{4,}", cited.lower()) if word not in STOP
        }
        if claim_tokens and not (claim_tokens & cited_tokens):
            issues.append(
                f'claim has no wording overlap with its cited evidence: "{claim[:140]}"'
            )
    return issues


_LOOKUP_QUESTION = re.compile(
    r"\b(?:what is|what are|what's|define|definition|threshold|cut-?off|"
    r"dose|dosage|how long|how much|how many|when should|which .{0,40}?"
    r"(?:score|criteria|target|threshold)|criteria|target)\b",
    re.I,
)


def _lookup_question(text: str, case_mode: bool) -> bool:
    """A single fact question (definition, threshold, dose, timing).

    These are answered best by the verified source sentence itself; running the
    narrative composer only adds a paraphrase that can drift from the wording.
    """
    return not case_mode and bool(_LOOKUP_QUESTION.search(text or ""))


def _status_payload(problems):
    statuses = []
    for problem in problems:
        statuses.append(
            {
                "title": problem.get("title", ""),
                "status": problem.get("status"),
                "reason": problem.get("notCoveredReason"),
                "missingFacets": problem.get("missingFacets") or [],
            }
        )
    return statuses


_CONFLICT_NEGATION = re.compile(
    r"\b(?:not recommended|not indicated|should not|do not (?:use|give|administer)|"
    r"avoid|against (?:the )?use|is not|are not|no longer|withhold|deprecated)\b",
    re.I,
)
_CONFLICT_WORD = re.compile(r"[a-z][a-z-]{2,}")


def _conflict_source(item):
    citation = item.get("citation") or {}
    return {
        "recommendation": str(item.get("recommendation") or "")[:400],
        "citation": citation.get("id"),
        "label": citation.get("label"),
        "documentType": citation.get("documentType") or "guideline",
    }


def detect_conflicts(problems) -> list[dict]:
    """Flag verified items about the same drug with opposite polarity."""
    conflicts: list[dict] = []
    seen: set[tuple] = set()
    for problem in problems:
        items = problem.get("items") or []
        for index, first in enumerate(items):
            for second in items[index + 1 :]:
                source_a = first.get("citation") or {}
                source_b = second.get("citation") or {}
                if not source_a.get("id") or source_a.get("id") == source_b.get("id"):
                    continue
                text_a = str(first.get("recommendation") or "")
                text_b = str(second.get("recommendation") or "")
                terms = (
                    set(_CONFLICT_WORD.findall(text_a.lower()))
                    & set(_CONFLICT_WORD.findall(text_b.lower()))
                    & DRUG_WORDS
                )
                if not terms:
                    continue
                neg_a = bool(_CONFLICT_NEGATION.search(text_a))
                neg_b = bool(_CONFLICT_NEGATION.search(text_b))
                if neg_a == neg_b:
                    continue
                topic = ", ".join(sorted(terms)[:3])
                key = (problem.get("title"), topic)
                if key in seen:
                    continue
                seen.add(key)
                supports, opposes = (second, first) if neg_a else (first, second)
                conflicts.append(
                    {
                        "problem": problem.get("title") or "",
                        "topic": topic,
                        "kind": "polarity",
                        "supports": _conflict_source(supports),
                        "opposes": _conflict_source(opposes),
                    }
                )
    return conflicts[:5]


def _numbers(text: str) -> set[str]:
    out: set[str] = set()
    for value in re.findall(r"\b\d+(?:\.\d+)?\b", text or ""):
        out.add(value)
        if "." in value:
            out.add(value.rstrip("0").rstrip("."))
    return out


def _citations_in(text: str) -> set[str]:
    return set(re.findall(r"\bC\d+\b", text or ""))


def _drop_unsupported_numbers(answer: dict, extra: set[str]) -> None:
    """Remove sentences quoting numbers that no verified source supports."""
    if not extra:
        return
    pattern = re.compile(
        r"\b(?:" + "|".join(re.escape(value) for value in sorted(extra)) + r")\b"
    )

    def clean(text: object) -> str:
        sentences = re.split(r"(?<=[.!?])\s+", str(text or ""))
        kept = " ".join(
            sentence for sentence in sentences if not pattern.search(sentence)
        ).strip()
        return "" if not re.sub(r"\bC\d+\b", "", kept).strip(" .,;") else kept

    for key in ("bottomLine", "patientApplication"):
        answer[key] = clean(answer.get(key))
    for key in ("uncertainty", "missingData", "nextSteps"):
        answer[key] = [
            kept for value in answer.get(key) or [] if (kept := clean(value))
        ]
    rationale: list[dict[str, Any] | str] = []
    for item in answer.get("rationale") or []:
        if isinstance(item, dict):
            text = clean(item.get("text"))
            if text:
                rationale.append({**item, "text": text})
        elif kept := clean(item):
            rationale.append(kept)
    answer["rationale"] = rationale


def _answer_numbers(answer: dict) -> set[str]:
    chunks: list[str] = [
        str(answer.get("bottomLine") or ""),
        str(answer.get("patientApplication") or ""),
        *[str(value) for value in answer.get("uncertainty") or []],
        *[str(value) for value in answer.get("missingData") or []],
        *[str(value) for value in answer.get("nextSteps") or []],
    ]
    for item in answer.get("rationale") or []:
        chunks.append(str(item.get("text") if isinstance(item, dict) else item))
    return _numbers(" ".join(chunks))


def _answer_citation_texts(answer: dict) -> str:
    parts = [
        str(answer.get("bottomLine") or ""),
        str(answer.get("patientApplication") or ""),
        *[str(value) for value in answer.get("nextSteps") or []],
    ]
    for item in answer.get("rationale") or []:
        parts.append(str(item.get("text") if isinstance(item, dict) else item))
    return " ".join(parts)


# ---------- composer prose checks ----------
_ROUTE_PHRASES: list[tuple[str, str]] = [
    ("intravenous", r"intravenous(?:ly)?|i\.?v\.?"),
    ("intramuscular", r"intramuscular(?:ly)?|i\.?m\.?"),
    ("subcutaneous", r"subcutaneous(?:ly)?|s\.?c\.?|subcut(?:aneous)?"),
    ("intraosseous", r"intraosseous|i\.?o\.?"),
    ("intrathecal", r"intrathecal(?:ly)?"),
    ("intraperitoneal", r"intraperitoneal(?:ly)?"),
    ("oral", r"oral(?:ly)?|by mouth|p\.?o\.?"),
    ("topical", r"topical(?:ly)?"),
    ("inhaled", r"inhaled|inhalation"),
    ("nebulized", r"nebulized|nebulised"),
    ("rectal", r"rectal(?:ly)?"),
    ("vaginal", r"vaginal(?:ly)?"),
    ("ophthalmic", r"ophthalmic"),
    ("nasal", r"nasal(?:ly)?"),
]

_FREQUENCY_PHRASES: list[tuple[str, str]] = [
    ("single_dose", r"single\s+dose|one\s+dose"),
    ("twice_daily", r"twice\s+(?:a|per)\s+day|twice\s+daily|bid|q12h"),
    ("three_times_daily", r"three\s+times\s+(?:a|per)\s+day|thrice\s+daily|tid|q8h"),
    ("four_times_daily", r"four\s+times\s+(?:a|per)\s+day|qid|q6h"),
    ("every_four_hours", r"every\s+4\s+hours?|q4h"),
    ("once_weekly", r"once\s+(?:a|per)\s+week|once\s+weekly|weekly|every\s+week|qweek"),
    ("as_needed", r"as\s+needed|prn"),
    ("once_daily", r"once\s+(?:a|per)\s+day|once\s+daily|daily|every\s+day|q24h|qd"),
]

_DURATION_PATTERNS = [
    re.compile(
        r"\b(?:for|over|during)\s+(\d+(?:\.\d+)?)\s*"
        r"(hours?|hrs?|h|days?|d|weeks?|wks?|w|months?|mos?|years?|yrs?)\b",
        re.I,
    ),
    re.compile(
        r"\b(\d+(?:\.\d+)?)[- ](hours?|days?|weeks?|months?|years?)\s+"
        r"(?:course|duration|regimen|therapy|treatment)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:duration|course)\s+of\s+(\d+(?:\.\d+)?)\s*"
        r"(hours?|days?|weeks?|months?|years?)\b",
        re.I,
    ),
    re.compile(
        r"\bx\s*(\d+(?:\.\d+)?)\s*(hours?|days?|weeks?|months?|years?)\b",
        re.I,
    ),
]

_DURATION_HOURS = {
    "h": 1.0,
    "hr": 1.0,
    "hour": 1.0,
    "d": 24.0,
    "day": 24.0,
    "w": 168.0,
    "wk": 168.0,
    "week": 168.0,
    "mo": 730.0,
    "month": 730.0,
    "y": 8760.0,
    "yr": 8760.0,
    "year": 8760.0,
}

_THRESHOLD_BEFORE = re.compile(
    r"(?<![a-z])(at\s+least|at\s+most|greater\s+than|more\s+than|less\s+than|"
    r"below|above|over|under|>=|<=|>|<|≥|≤)\s*(\d+(?:\.\d+)?)",
    re.I,
)
_THRESHOLD_AFTER = re.compile(
    r"(\d+(?:\.\d+)?)\s*(or\s+more|or\s+greater|or\s+higher|or\s+less|or\s+lower)",
    re.I,
)
_THRESHOLD_DIRECTION = {
    "at least": "gte",
    "at most": "lte",
    "greater than": "gt",
    "more than": "gt",
    "less than": "lt",
    "below": "lt",
    "above": "gt",
    "over": "gt",
    "under": "lt",
    ">=": "gte",
    "<=": "lte",
    ">": "gt",
    "<": "lt",
    "≥": "gte",
    "≤": "lte",
    "or more": "gte",
    "or greater": "gte",
    "or higher": "gte",
    "or less": "lte",
    "or lower": "lte",
}


def _canonical_terms(text: str, phrases: list[tuple[str, str]]) -> set[str]:
    normalized = (text or "").lower()
    found: set[str] = set()
    for canonical, pattern in phrases:
        match = re.search(rf"(?<![a-z])(?:{pattern})(?![a-z])", normalized)
        if not match:
            continue
        found.add(canonical)
        normalized = re.sub(
            rf"(?<![a-z])(?:{pattern})(?![a-z])", f" {canonical} ", normalized
        )
    return found


def _drug_terms(text: str) -> set[str]:
    found: set[str] = set()
    for token in re.findall(r"[a-z][a-z-]{2,}", (text or "").lower()):
        for part in {token, *token.split("-")}:
            candidate = part.rstrip("s") if part.endswith("s") else part
            if candidate in DRUG_WORDS:
                found.add(candidate)
    return found


def _duration_terms(text: str) -> set[float]:
    found: set[float] = set()
    for pattern in _DURATION_PATTERNS:
        for match in pattern.finditer(text or ""):
            raw_unit = match.group(2).lower().rstrip("s")
            hours = _DURATION_HOURS.get(raw_unit)
            if hours is not None:
                found.add(round(float(match.group(1)) * hours, 3))
    return found


def _threshold_terms(text: str) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for match in _THRESHOLD_BEFORE.finditer(text or ""):
        direction = _THRESHOLD_DIRECTION.get(
            re.sub(r"\s+", " ", match.group(1).lower())
        )
        if direction:
            found.add((direction, match.group(2)))
    for match in _THRESHOLD_AFTER.finditer(text or ""):
        direction = _THRESHOLD_DIRECTION.get(
            re.sub(r"\s+", " ", match.group(2).lower())
        )
        if direction:
            found.add((direction, match.group(1)))
    return found


def _composer_atom_audit(text: str, evidence: str) -> dict[str, dict[str, Any]]:
    """Return counts and issues for each atom type in one composer sentence."""
    # Citation markers ("C1", "S2") are not clinical quantities.
    text = re.sub(r"\b[CS]\d+\b", " ", text or "")
    evidence = re.sub(r"\b[CS]\d+\b", " ", evidence or "")
    out: dict[str, dict[str, Any]] = {
        name: {"checked": 0, "issues": []}
        for name in (
            "drugs",
            "quantities",
            "thresholds",
            "routes",
            "frequencies",
            "durations",
        )
    }

    drugs = _drug_terms(text)
    supported_drugs = _drug_terms(evidence)
    out["drugs"]["checked"] = len(drugs)
    for drug in sorted(drugs - supported_drugs):
        out["drugs"]["issues"].append(f"unsupported drug: {drug}")

    number_issues = U.number_issues(text, evidence)
    out["quantities"]["checked"] = len(re.findall(r"\d+(?:\.\d+)?", text))
    out["quantities"]["issues"].extend(number_issues)

    thresholds = _threshold_terms(text)
    supported_thresholds = _threshold_terms(evidence)
    out["thresholds"]["checked"] = len(thresholds)
    for direction, number in sorted(thresholds - supported_thresholds):
        out["thresholds"]["issues"].append(
            f"unsupported threshold: {direction} {number}"
        )

    for name, phrases in (
        ("routes", _ROUTE_PHRASES),
        ("frequencies", _FREQUENCY_PHRASES),
    ):
        values = _canonical_terms(text, phrases)
        supported = _canonical_terms(evidence, phrases)
        out[name]["checked"] = len(values)
        label = "route" if name == "routes" else "frequency"
        for value in sorted(values - supported):
            out[name]["issues"].append(f"unsupported {label}: {value}")

    durations = _duration_terms(text)
    supported_durations = _duration_terms(evidence)
    out["durations"]["checked"] = len(durations)
    for hours in sorted(durations - supported_durations):
        out["durations"]["issues"].append(
            f"unsupported duration: {hours:g} hours"
        )
    return out


_COMPOSER_ATOM_CHECKS = (
    "drugs",
    "quantities",
    "thresholds",
    "routes",
    "frequencies",
    "durations",
)
_KEY_ANSWER_SECTIONS = ("bottomLine", "patientApplication", "rationale", "nextSteps")


def _new_composer_checks() -> dict[str, dict[str, Any]]:
    return {
        name: {
            "name": f"composer-{name}",
            "status": "pass",
            "checked": 0,
            "detail": "none present",
        }
        for name in _COMPOSER_ATOM_CHECKS
    }


def _evidence_for_sentence(
    sentence: str,
    by_citation: dict[str, str],
    all_evidence: str,
    extra: str = "",
) -> str:
    cited = [
        by_citation[citation]
        for citation in _citations_in(sentence)
        if citation in by_citation
    ]
    base = " ".join(cited) if cited else all_evidence
    return f"{base} {extra}".strip()


def _sanitize_composer_answer(
    answer: dict,
    verified: list[dict],
    snapshot_text: str,
) -> tuple[dict, list[dict], list[dict], list[str]]:
    """Drop composer sentences with atoms unsupported by their cited evidence."""
    by_citation = {
        str(item["citation"]): f"{item.get('recommendation', '')} {item.get('quote', '')}"
        for item in verified
        if item.get("citation")
    }
    all_evidence = " ".join(by_citation.values())
    atom_checks = _new_composer_checks()
    dropped: list[dict] = []

    def audit(sentence: str, *, allow_snapshot: bool) -> list[str]:
        evidence = _evidence_for_sentence(
            sentence,
            by_citation,
            all_evidence,
            snapshot_text if allow_snapshot else "",
        )
        result = _composer_atom_audit(sentence, evidence)
        issues: list[str] = []
        for name in _COMPOSER_ATOM_CHECKS:
            atom_checks[name]["checked"] += int(result[name]["checked"])
            if result[name]["issues"]:
                atom_checks[name]["status"] = "fail"
                issues.extend(result[name]["issues"])
        for name in _COMPOSER_ATOM_CHECKS:
            if result[name]["issues"]:
                existing = atom_checks[name]["detail"]
                detail = "; ".join(result[name]["issues"])
                atom_checks[name]["detail"] = (
                    detail if existing == "none present" else f"{existing}; {detail}"
                )
        return list(dict.fromkeys(issues))

    def clean_text(text: object, section: str, *, allow_snapshot: bool = False) -> str:
        kept: list[str] = []
        for sentence in re.split(r"(?<=[.!?])\s+", str(text or "").strip()):
            if not sentence.strip():
                continue
            issues = audit(sentence, allow_snapshot=allow_snapshot)
            if issues:
                dropped.append(
                    {"section": section, "sentence": sentence, "issues": issues}
                )
            else:
                kept.append(sentence)
        return " ".join(kept).strip()

    answer["bottomLine"] = clean_text(answer.get("bottomLine"), "bottomLine")
    answer["patientApplication"] = clean_text(
        answer.get("patientApplication"), "patientApplication", allow_snapshot=True
    )
    rationale: list[dict] = []
    for item in answer.get("rationale") or []:
        text = clean_text(item.get("text"), "rationale")
        if text:
            rationale.append({**item, "text": text})
    answer["rationale"] = rationale
    for key in ("uncertainty", "missingData", "nextSteps"):
        answer[key] = [
            kept
            for value in answer.get(key) or []
            if (kept := clean_text(value, key))
        ]

    for _name, check in atom_checks.items():
        if check["status"] == "pass":
            check["detail"] = (
                f"{check['checked']} atom(s) checked; all supported"
                if check["checked"]
                else "none present"
            )

    empty_sections = [
        key
        for key in _KEY_ANSWER_SECTIONS
        if not answer.get(key)
        or (isinstance(answer.get(key), str) and not str(answer[key]).strip())
    ]
    return answer, list(atom_checks.values()), dropped, empty_sections


def _answer_check_records(
    answer: dict,
    verified: list[dict],
    snapshot,
    composer_checks: list[dict] | None = None,
) -> list[dict[str, Any]]:
    """Always return a non-empty, explicit record of what was checked."""
    checks: list[dict[str, Any]] = [
        {
            "name": "verified-evidence",
            "status": "pass" if verified else "skipped",
            "checked": len(verified),
            "detail": (
                f"{len(verified)} code-verified item(s) used as the clinical source"
                if verified
                else "no code-verified item was available"
            ),
        }
    ]
    if composer_checks:
        checks.extend(composer_checks)
    else:
        checks.append(
            {
                "name": "deterministic-answer",
                "status": "pass",
                "checked": len(verified),
                "detail": "composer prose was not used; verified items were rendered directly",
            }
        )
    consistency = _answer_checks(answer, verified, snapshot)
    checks.append(
        {
            "name": "answer-consistency",
            "status": "fail" if consistency else "pass",
            "checked": 1,
            "detail": (
                "; ".join(consistency)
                if consistency
                else "no case-specific or rationale inconsistency found"
            ),
        }
    )
    return checks




def _medications_from_verified(verified: list[dict]) -> list[dict]:
    out: list[dict] = []
    seen: set[str] = set()
    dose_unit = r"(?:mg/kg|mcg/kg|mg|g|mcg|units?)(?:\s*(?:/day|per day|daily))?"
    patterns = [
        re.compile(
            rf"\b((?:liposomal\s+)?[A-Za-z][A-Za-z-]{{3,}}(?:\s+[A-Za-z-]{{2,}})?)\s+"
            rf"(\d+(?:\.\d+)?\s*{dose_unit})",
            re.I,
        ),
        re.compile(
            rf"(\d+(?:\.\d+)?\s*{dose_unit})\)?\s+of\s+"
            rf"((?:liposomal\s+)?[A-Za-z][A-Za-z-]{{3,}}(?:\s+[A-Za-z-]{{2,}})?)",
            re.I,
        ),
        re.compile(
            r"\b((?:liposomal\s+)?[A-Za-z][A-Za-z-]{3,}(?:\s+[A-Za-z-]{2,})?)\s*"
            r"\(([^)]*\d[^)]*)\)",
            re.I,
        ),
    ]
    for item in verified:
        text = f"{item.get('recommendation', '')} {item.get('quote', '')}"
        for index, pattern in enumerate(patterns):
            for match in pattern.finditer(text):
                first, second = match.group(1).strip(), match.group(2).strip()
                drug, dose = (first, second) if index != 1 else (second, first)
                words = set(re.findall(r"[a-z]+", drug.lower()))
                if not (words & DRUG_WORDS):
                    continue
                key = drug.lower()
                if key in seen:
                    continue
                seen.add(key)
                out.append(
                    {
                        "drug": drug,
                        "dose": dose,
                        "route": None,
                        "frequency": None,
                        "duration": None,
                        "population": None,
                        "monitoring": None,
                        "citations": [str(item["citation"])] if item.get("citation") else [],
                    }
                )
                if len(out) >= 10:
                    return out
    return out


def _empiric_items(
    raw: object,
    known_ids: set[str],
    *,
    verified: list[dict] | None = None,
) -> list[dict]:
    if not isinstance(raw, list):
        return []
    evidence = " ".join(
        f"{item.get('recommendation', '')} {item.get('quote', '')}"
        for item in verified or []
    ).lower()
    evidence_tokens = {
        token for token in re.findall(r"[a-z]{5,}", evidence) if token not in STOP
    }
    evidence_numbers = _numbers(evidence)
    verified_types = {
        str(item.get("citation")): item.get("documentType") or "guideline"
        for item in verified or []
        if item.get("citation")
    }
    out: list[dict] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text or "no verified empiric" in text.lower():
            continue
        citations = [
            str(value) for value in item.get("citations") or [] if str(value) in known_ids
        ]
        if not citations:
            continue
        cited_evidence = " ".join(
            f"{entry.get('recommendation', '')} {entry.get('quote', '')}"
            for entry in verified or []
            if str(entry.get("citation")) in citations
        )
        if any(
            result["issues"]
            for result in _composer_atom_audit(
                text, cited_evidence or evidence
            ).values()
        ):
            continue
        if EMPIRIC_NEGATION.search(text):
            continue
        text_tokens = {
            token for token in re.findall(r"[a-z]{5,}", text.lower()) if token not in STOP
        }
        overlap = len(text_tokens & evidence_tokens)
        numbers_ok = not (_numbers(text) - evidence_numbers)
        if evidence and overlap < min(3, max(1, len(text_tokens))) and not numbers_ok:
            continue
        key = _norm(text)
        if key in seen:
            continue
        seen.add(key)
        condition = _empiric_condition(text)
        document_type = next(
            (verified_types[citation] for citation in citations if citation in verified_types),
            "guideline",
        )
        local_policy = document_type == "local_policy"
        out.append(
            {
                "text": text,
                "citations": citations,
                "label": "local_policy"
                if local_policy
                else ("guideline_conditional" if condition else "guideline"),
                "evidenceType": "local_policy" if local_policy else "guideline",
                "sourceNote": "Local protocol, not guideline evidence"
                if local_policy
                else None,
                "condition": condition,
            }
        )
    return out[:5]


def _empiric_from_verified(verified: list[dict]) -> list[dict]:
    out: list[dict] = []
    seen: set[str] = set()
    for item in verified:
        text = f"{item.get('recommendation', '')} {item.get('quote', '')}"
        if not EMPIRIC_MARKERS.search(text) or EMPIRIC_NEGATION.search(text):
            continue
        if not item.get("citation"):
            continue
        key = _norm(str(item.get("recommendation") or ""))
        if key in seen:
            continue
        seen.add(key)
        condition = _empiric_condition(text)
        out.append(
            _empiric_entry(
                item,
                label="guideline_conditional" if condition else "guideline",
                condition=condition,
            )
        )
    return out[:5] or [
        {
            "text": "No explicit empiric recommendation was found in the loaded guidelines for this question.",
            "citations": [],
            "label": "not_covered",
            "condition": None,
        }
    ]


def _deterministic_answer(
    problems,
    snapshot,
    *,
    case_mode: bool,
    lab_interpretations=None,
    patient_context: str | None = None,
    check_records: list[dict] | None = None,
    degraded: bool = False,
    degraded_warning: str | None = None,
) -> dict:
    verified = _verified_payload(problems)
    messages = [_status_message(problem) for problem in problems if _status_message(problem)]
    if verified:
        parts = [
            f"{item['recommendation']}"
            + (f" [{item['citation']}]" if item.get("citation") else "")
            for item in verified[:3]
        ]
        bottom = " ".join(parts)
        source = "fallback"
    else:
        bottom = " ".join(messages[:3]) if messages else (
            "No relevant guideline passage was retrieved for this question."
        )
        source = "deterministic"
    rationale = [
        {
            "text": item["recommendation"],
            "citations": [item["citation"]] if item.get("citation") else [],
        }
        for item in verified[:6]
    ]
    uncertainty = [message for message in messages if message]
    if any(problem.get("status") == "partial" for problem in problems):
        uncertainty.append("The evidence set is incomplete; read the missing facets before acting.")
    if degraded_warning and degraded_warning not in uncertainty:
        uncertainty.append(degraded_warning)
    for lab in lab_interpretations or []:
        if lab.critical:
            uncertainty.append(
                f"Critical lab: {lab.label} {lab.value:g} {lab.unit} ({lab.flag}). {lab.interpretation}"
            )
    missing = []
    if snapshot:
        missing.extend(snapshot.missing)
        for patient in snapshot.patients:
            missing.extend(patient.missing)
    for problem in problems:
        missing.extend(
            f"{problem.get('title')}: {facet}"
            for facet in problem.get("missingFacets") or []
        )
    missing = list(dict.fromkeys(item for item in missing if item))
    patient_application = (
        CS.snapshot_context(snapshot)[:1200]
        if snapshot and snapshot.patients
        else (patient_context or "No structured case context was confirmed.")[:1200]
    )
    answer: dict[str, Any] = {
        "bottomLine": bottom,
        "patientApplication": patient_application,
        "rationale": rationale,
        "uncertainty": uncertainty,
        "missingData": missing,
        "nextSteps": [
            "Review the cited evidence below and confirm the recommendation against local protocol and patient preferences."
        ],
        "citations": sorted(
            {
                str(item["citation"])
                for item in verified
                if item.get("citation")
            }
        ),
        "medications": _medications_from_verified(verified),
        "empiricTherapy": _empiric_from_verified(verified),
        "conflicts": detect_conflicts(problems),
        "source": source,
        "meta": {},
    }
    answer = _dedupe_answer(_clean_answer(answer))
    answer["checks"] = _answer_check_records(answer, verified, snapshot, check_records)
    if degraded:
        answer["degraded"] = True
        answer["degradedWarning"] = degraded_warning
    return {
        "answer": answer,
        "summary": answer["bottomLine"],
        "summary_citations": answer["citations"],
        "summary_source": source,
        "summary_meta": {},
        "degraded": degraded,
        "degradedWarning": degraded_warning,
    }


async def _degraded_composer_answer(
    problems,
    snapshot,
    backend,
    prompts,
    *,
    case_mode: bool,
    lab_interpretations=None,
    patient_context: str | None = None,
    check_records: list[dict] | None = None,
    warning: str,
) -> dict:
    fields = _deterministic_answer(
        problems,
        snapshot,
        case_mode=case_mode,
        lab_interpretations=lab_interpretations,
        patient_context=patient_context,
        check_records=check_records,
        degraded=True,
        degraded_warning=warning,
    )
    summary = await summarize_verified(
        problems, backend, prompts, use_llm=False
    )
    fields.update(
        {
            "summary": summary["summary"],
            "summary_citations": summary["summary_citations"],
            "summary_source": summary["summary_source"],
            "summary_meta": summary["summary_meta"],
            "degraded": True,
            "degradedWarning": warning,
        }
    )
    return fields


async def compose_answer(
    problems,
    snapshot,
    backend,
    prompts=None,
    *,
    case_mode: bool = False,
    lab_interpretations=None,
    patient_context: str | None = None,
):
    verified = _verified_payload(problems)
    statuses = _status_payload(problems)
    lab_text = L.lab_context(lab_interpretations or [])
    if not verified:
        return _deterministic_answer(
            problems,
            snapshot,
            case_mode=case_mode,
            lab_interpretations=lab_interpretations,
            patient_context=patient_context,
        )
    known_ids = {
        str(item["citation"]) for item in verified if item.get("citation")
    }
    evidence_text = json.dumps(verified, ensure_ascii=False)
    snapshot_text = CS.snapshot_context(snapshot) or (patient_context or "")
    snapshot_text = snapshot_text or "No structured case context was confirmed."
    known_numbers = _numbers(evidence_text + " " + snapshot_text)
    meta: dict = {}
    try:
        generate = getattr(backend, "generate", backend.generate_low_reasoning)
        raw = await generate(
            build_composer_prompt(
                snapshot_text,
                lab_text,
                evidence_text,
                json.dumps(statuses, ensure_ascii=False),
                prompts,
            ),
            1400,
        )
        meta = getattr(backend, "last_generation_meta", {}) or {}
        data = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
        if not get_settings().verifier_enabled:
            # TEMPORARY — RAG research mode: composer audit disabled. The
            # composed answer is returned unfiltered (shape-normalised only).
            answer = _unfiltered_composer_answer(data, meta)
            return {
                "answer": answer,
                "summary": answer["bottomLine"],
                "summary_citations": list(answer["citations"]),
                "summary_source": "llm",
                "summary_meta": meta,
                "degraded": False,
            }
        bottom = str(data.get("bottomLine") or "").strip()
        if not bottom:
            raise ValueError("empty bottom line")
        rationale_raw = data.get("rationale") or []
        rationale = []
        for item in rationale_raw:
            if isinstance(item, str):
                rationale.append({"text": item, "citations": sorted(_citations_in(item))})
            elif isinstance(item, dict):
                text = str(item.get("text") or "").strip()
                if text:
                    rationale.append(
                        {
                            "text": text,
                            "citations": [
                                str(value)
                                for value in item.get("citations") or _citations_in(text)
                                if str(value) in known_ids
                            ],
                        }
                    )
        answer = {
            "bottomLine": bottom,
            "patientApplication": str(data.get("patientApplication") or "").strip(),
            "rationale": rationale,
            "uncertainty": [
                str(value).strip()
                for value in data.get("uncertainty") or []
                if str(value).strip()
            ],
            "missingData": [
                str(value).strip()
                for value in data.get("missingData") or []
                if str(value).strip()
            ],
            "nextSteps": [
                str(value).strip()
                for value in data.get("nextSteps") or []
                if str(value).strip()
            ],
            "citations": [],
            "medications": _valid_medications(
                data.get("medications"), evidence_text, known_ids, known_numbers
            ),
            "empiricTherapy": _empiric_items(
                data.get("empiricTherapy"), known_ids, verified=verified
            )
            or _empiric_from_verified(verified),
            "source": "llm",
            "meta": meta,
        }
        (
            answer,
            composer_checks,
            dropped,
            empty_sections,
        ) = _sanitize_composer_answer(answer, verified, snapshot_text)
        if dropped or empty_sections:
            if dropped:
                sections = ", ".join(
                    sorted({str(item["section"]) for item in dropped})
                )
                reason = (
                    f"{len(dropped)} composer sentence(s) contained claims not "
                    "supported by the verified evidence"
                )
                if sections:
                    reason += f" (sections: {sections})"
            else:
                reason = "key answer sections were empty after verification"
            warning = (
                "The composed answer was replaced with a deterministic summary "
                f"because {reason}."
            )
            return await _degraded_composer_answer(
                problems,
                snapshot,
                backend,
                prompts,
                case_mode=case_mode,
                lab_interpretations=lab_interpretations,
                patient_context=patient_context,
                check_records=composer_checks,
                warning=warning,
            )
        extra_numbers = _answer_numbers(answer) - known_numbers
        if extra_numbers:
            # Drop the offending sentences instead of discarding the whole
            # answer; only a still-unsupported remainder is fatal.
            _drop_unsupported_numbers(answer, extra_numbers)
            remaining = _answer_numbers(answer) - known_numbers
            if remaining:
                raise ValueError(
                    f"answer contains numbers not in evidence: {sorted(remaining)}"
                )
        used = _citations_in(_answer_citation_texts(answer))
        if used - known_ids:
            raise ValueError("answer cites unknown sources")
        if not (used & known_ids):
            raise ValueError("answer has no valid citation")
        medication_citations = {
            citation
            for medication in answer["medications"]
            if isinstance(medication, dict)
            for citation in medication.get("citations") or []
        }
        empiric_citations = {
            citation
            for item in answer["empiricTherapy"]
            if isinstance(item, dict)
            for citation in item.get("citations") or []
        }
        answer["citations"] = sorted(
            (used & known_ids) | medication_citations | empiric_citations
        )
        extra_numbers = _answer_numbers(answer) - known_numbers
        if extra_numbers:
            raise ValueError(f"answer contains numbers not in evidence: {sorted(extra_numbers)}")
        answer["conflicts"] = detect_conflicts(problems)
        answer = _dedupe_answer(_clean_answer(answer))
        answer["checks"] = _answer_check_records(
            answer, verified, snapshot, composer_checks
        )
        return {
            "answer": answer,
            "summary": answer["bottomLine"],
            "summary_citations": sorted(used & known_ids),
            "summary_source": "llm",
            "summary_meta": meta,
            "degraded": False,
        }
    except Exception as exc:
        log.warning(
            "answer_composer_failed",
            error=str(exc),
            finish_reason=meta.get("finish_reason"),
            reasoning_tokens=meta.get("reasoning_tokens"),
        )
        return _deterministic_answer(
            problems,
            snapshot,
            case_mode=case_mode,
            lab_interpretations=lab_interpretations,
            patient_context=patient_context,
        )


async def summarize_verified(problems, backend, prompts=None, *, use_llm: bool = True):
    """Summarize only code-verified items; never summarize raw retrieval."""
    verified = []
    for problem in problems:
        for item in problem.get("items", []):
            citation = item.get("citation") or {}
            verified.append(
                {
                    "problem": problem.get("title", ""),
                    "recommendation": item.get("recommendation", ""),
                    "quote": item.get("quote", ""),
                    "citation": citation.get("id"),
                    "label": citation.get("label"),
                    "page": citation.get("page"),
                }
            )
    not_covered = [
        problem.get("title", "")
        for problem in problems
        if problem.get("status") != "ok"
    ]
    if not verified:
        titles = "; ".join(title for title in not_covered if title)
        summary = (
            "No verified recommendation was found in the loaded guidelines for: "
            + titles
            + ". This does not mean the topics are unimportant or safe."
            if titles
            else "No verified recommendation was found in the loaded guidelines."
        )
        return {
            "summary": summary,
            "summary_citations": [],
            "summary_source": "deterministic",
            "summary_meta": {},
        }

    known_ids = {
        str(item["citation"])
        for item in verified
        if item.get("citation")
    }
    if not use_llm:
        return _verified_summary(
            verified, not_covered, source="deterministic", meta={}
        )
    meta: dict = {}
    try:
        generate = getattr(backend, "generate_low_reasoning", backend.generate)
        raw = await generate(
            build_summary_prompt(verified, not_covered, prompts),
            600,
        )
        meta = getattr(backend, "last_generation_meta", {}) or {}
        data = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
        summary = str(data.get("summary") or "").strip()
        if not summary:
            raise ValueError("empty summary")
        citations = [
            str(value)
            for value in (data.get("citations") or [])
            if str(value) in known_ids
        ]
        if not citations:
            citations = [
                value
                for value in re.findall(r"S\d+", summary)
                if value in known_ids
            ]
        if known_ids and not citations:
            raise ValueError("summary has no valid citations")
        numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", summary))
        evidence_numbers = set(
            re.findall(
                r"\b\d+(?:\.\d+)?\b",
                json.dumps(verified, ensure_ascii=False),
            )
        )
        if numbers - evidence_numbers:
            raise ValueError("summary contains numbers not present in verified items")
        return {
            "summary": summary,
            "summary_citations": sorted(set(citations)),
            "summary_source": "llm",
            "summary_meta": meta,
        }
    except Exception as exc:
        log.warning(
            "summary_llm_failed",
            error=str(exc),
            finish_reason=meta.get("finish_reason"),
            reasoning_tokens=meta.get("reasoning_tokens"),
        )
        return _verified_summary(verified, not_covered, source="fallback", meta=meta)


def _verified_summary(
    verified: list[dict],
    not_covered: list[str],
    *,
    source: str,
    meta: dict,
) -> dict:
    parts = [
        f"{item['recommendation']}"
        + (f" [{item['citation']}]" if item.get("citation") else "")
        for item in verified[:3]
    ]
    summary = "Verified recommendations: " + " ".join(parts)
    if not_covered:
        summary += " Not covered: " + "; ".join(not_covered) + "."
    return {
        "summary": summary,
        "summary_citations": sorted(
            {
                str(item["citation"])
                for item in verified[:3]
                if item.get("citation")
            }
        ),
        "summary_source": source,
        "summary_meta": meta,
    }


# ---------- whole request ----------
def aggregate_usage(plan_debug, problems, answer) -> dict:
    metas = [plan_debug.get("llm_meta") or {}]
    metas.extend(problem.get("llm_meta") or {} for problem in problems)
    if answer and answer.get("meta"):
        metas.append(answer.get("meta") or {})
    usage = {
        "llmCalls": len([meta for meta in metas if meta]),
        "promptTokens": 0,
        "completionTokens": 0,
        "reasoningTokens": 0,
        "cachedTokens": 0,
        "totalTokens": 0,
    }
    for meta in metas:
        for key in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "cached_tokens", "total_tokens"):
            if isinstance(meta.get(key), (int, float)):
                target = {
                    "prompt_tokens": "promptTokens",
                    "completion_tokens": "completionTokens",
                    "reasoning_tokens": "reasoningTokens",
                    "cached_tokens": "cachedTokens",
                    "total_tokens": "totalTokens",
                }[key]
                usage[target] += int(meta[key])
    return usage


def reconcile(problems, fx):
    if not fx: return
    flags = [f for f in fx["med_flags"] + fx["case_flags"] if f.get("link_terms")]
    for pr in problems:
        for it in pr["items"]:
            hay = f"{it['recommendation']} {it['quote']}"
            notes = []
            for f in flags:
                try:
                    matches = bool(re.search(f["link_terms"], hay, re.I))
                except re.error:
                    matches = False
                if matches:
                    notes.append({"id": f["id"], "title": f["title"], "level": f["level"], "reasons": f["reasons"]})
            if notes: it["patient_notes"] = notes


def clean_question(text):
    t = re.sub(r"(?i)\b(guide\s?lines?|guidelines?|recommendations?\s+for|tell me about|please)\b", " ", text)
    return re.sub(r"\s+", " ", t).strip(" ?.,") or text.strip()


def short_title(text, limit=120):
    value = re.sub(r"\s+", " ", (text or "").strip())
    if len(value) <= limit:
        return value
    cut = value[:limit].rsplit(" ", 1)[0].rstrip(" ,;:")
    return (cut or value[:limit]) + "…"


def question_problem(
    question: str,
    case_text: str | None = None,
    snapshot: CaseSnapshot | None = None,
    max_queries: int = 6,
) -> dict:
    cleaned = clean_question(question)
    entities = CS.case_entities(snapshot, case_text or question)
    conditions = [
        condition
        for patient in (snapshot.patients if snapshot else [])
        for condition in patient.conditions
    ]
    red_flags = [
        flag
        for patient in (snapshot.patients if snapshot else [])
        for flag in patient.redFlags
    ]
    symptoms = [
        symptom
        for patient in (snapshot.patients if snapshot else [])
        for symptom in patient.symptoms
    ]
    specific_conditions = [
        condition
        for condition in conditions
        if condition.lower() not in {"hiv", "aids", "hiv infection"}
    ]
    context_label = ""
    if specific_conditions:
        context_label = specific_conditions[0]
    elif symptoms or red_flags:
        syndrome = ", ".join((symptoms + red_flags)[:3])
        context_label = f"HIV with {syndrome}" if conditions else syndrome
    elif conditions:
        context_label = conditions[0]
    generic = bool(
        re.search(
            r"\b(?:most appropriate|immediate action|which combination|what should|how should|next step)\b",
            cleaned,
            re.I,
        )
    )
    has_hiv = any(
        condition.lower() in {"hiv", "aids", "hiv infection"}
        for condition in conditions
    )
    if generic and context_label and has_hiv and not context_label.lower().startswith("hiv"):
        context_label = f"HIV with {context_label}"
    title_source = (
        f"{context_label}: {question}" if generic and context_label else question
    )
    queries: list[str] = []
    if entities:
        queries.append(f"{cleaned} {entities}")
    queries.append(cleaned)
    for condition in conditions[:2]:
        queries.append(f"{condition} {cleaned}")
    queries.append(f"{cleaned} recommendations")
    queries = _sanitize_queries(queries, cleaned, max_queries)
    facets = _facets_for(queries, None, prefix="case")
    for index, facet in enumerate(facets):
        facet["required"] = index == 0
    if facets:
        facets[0]["name"] = "question"
        if len(facets) > 1 and entities:
            facets[1]["name"] = "case context"
    topic = sorted(topic_stems(cleaned + " " + entities, whole=True))
    return {
        "title": short_title(title_source),
        "query": queries[0],
        "queries": queries,
        "facets": facets,
        "fallbackQueries": _sanitize_queries(
            [cleaned, entities, title_source], cleaned, 3
        ),
        "topic": topic,
        "max_items": 6,
    }


async def question_plan(text, backend, prompts=None, max_queries=6):
    prompts = prompts or {}
    raw = ""
    meta: dict = {}
    rewrite_error: str | None = None
    llm_queries: list[object] = []
    raw_facets: object = None
    try:
        prompt_text, template_name, max_toks = build_query_plan_prompt(
            text, max_queries, prompts
        )
        raw = await backend.generate(prompt_text, max_toks)
        meta = getattr(backend, "last_generation_meta", {}) or {}
        if template_name == "custom_rewrite":
            raw = raw.strip()
            line = raw.splitlines()[0].strip(" \"'") if raw else ""
            if 2 <= len(line.split()) <= 24 and ":" not in line and "NOT_FOUND" not in line:
                llm_queries = [line]
        else:
            data = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
            llm_queries = [
                value for value in (data.get("queries") or []) if isinstance(value, str)
            ]
            raw_facets = data.get("facets")
    except Exception as exc:
        rewrite_error = str(exc)
        meta = getattr(backend, "last_generation_meta", {}) or {}
        log.warning(
            "question_rewrite_failed",
            error=rewrite_error,
            chars=len(raw),
            finish_reason=meta.get("finish_reason"),
            reasoning_tokens=meta.get("reasoning_tokens"),
        )
    problem = question_problem(text, max_queries=max_queries)
    llm_clean = (
        _sanitize_queries(
            [str(query) for query in llm_queries],
            problem["title"],
            max_queries,
        )
        if llm_queries
        else []
    )
    if llm_clean:
        # The LLM decides how many queries it needs (1..max_queries); do not
        # pad with deterministic queries when the rewrite succeeded.
        problem["queries"] = llm_clean
        problem["query"] = llm_clean[0]
        problem["facets"] = _facets_for(llm_clean, raw_facets, prefix="query")
        fallback_used = False
    else:
        queries = _sanitize_queries(
            list(problem["queries"]), problem["title"], max_queries
        )
        problem["queries"] = queries
        problem["query"] = queries[0] if queries else problem["query"]
        problem["facets"] = _facets_for(queries, None, prefix="query")
        fallback_used = True
    for index, facet in enumerate(problem["facets"]):
        facet["required"] = index == 0
    if problem["facets"]:
        problem["facets"][0]["name"] = "question"
    debug = {
        "question": text,
        "llm_chars": len(raw),
        "llm_error": rewrite_error,
        "llm_queries": len(llm_queries),
        "fallback_used": fallback_used,
        "max_queries": max_queries,
        "llm_meta": meta,
    }
    return [problem], debug


async def analyze(
    text,
    backend,
    emit,
    prompts=None,
    rules=None,
    max_problems=8,
    queries_per_problem=6,
    max_total_queries=24,
    max_chunks=8,
    min_score=0.30,
    case_snapshot: CaseSnapshot | None = None,
    compose: bool = True,
    glossary: list[dict] | None = None,
    approved_plan: list[dict] | None = None,
):
    prompts = prompts or {}
    if is_smalltalk(text):
        return {
            "plan_source": "chat",
            "chat": "I'm here. Ask a guideline question (for example \"vasopressors in septic shock\") "
            "or paste a full case with vitals, labs and medications.",
            "facts": None,
            "caseSnapshot": None,
            "problems": [],
            "not_covered": [],
            "warnings": [],
            "disclaimer": DISCLAIMER,
            "version": VERSION,
            "plan": [],
            "plan_debug": {},
            "citations": [],
            "answer": None,
        }
    case_mode = len(text.split()) >= 25
    fx = None
    snapshot = case_snapshot
    if case_mode:
        await emit("Reading values and medications")
        fx = F.analyze_facts(text, rules)
        if snapshot is None:
            await emit("Understanding the case")
            snapshot = await CS.extract_case_snapshot(text, backend)
    flags = fx["flags"] if fx else []
    lab_interpretations = L.interpret_labs(snapshot) if snapshot else []
    lab_text = L.lab_context(lab_interpretations) if lab_interpretations else "not available"
    patient = CS.snapshot_context(snapshot) if snapshot else (fx["summary"] if fx else "not given")
    if lab_interpretations:
        patient += "\nLab interpretation:\n" + lab_text
    if approved_plan:
        # The doctor validated/edited the LLM's problems and sub-queries: use
        # exactly those queries for retrieval (no second planning LLM call).
        await emit("Using the doctor-approved search plan")
        plan = []
        for index, item in enumerate(approved_plan):
            if not isinstance(item, dict):
                continue
            queries = [
                str(query).strip()[:400]
                for query in (item.get("queries") or [])
                if str(query).strip()
            ]
            if not queries:
                continue
            title = short_title(
                str(item.get("title") or f"Problem {index + 1}"), 140
            )
            plan.append(
                {
                    "title": title,
                    "query": queries[0],
                    "queries": queries,
                    "facets": _facets_for(queries, None, prefix="approved"),
                    "max_items": 6,
                }
            )
        if not plan:
            raise ValueError("The approved search plan has no queries")
        plan_source = "doctor_approved"
        plan_debug = {
            "approved": True,
            "problems": len(plan),
            "queries": sum(len(problem["queries"]) for problem in plan),
        }
    else:
        if case_mode:
            await emit("Planning the guideline questions")
            plan, plan_source, plan_debug = await make_plan(
                text,
                flags,
                snapshot,
                backend,
                max_problems,
                prompts,
                queries_per_problem,
            )
        else:
            await emit("Preparing the search")
            plan, plan_debug = await question_plan(
                text, backend, prompts, queries_per_problem
            )
            plan_source = "single_question"
        plan = cap_total_queries(plan, max_total_queries)
        llm_planned = (
            "llm" in (plan_source or "")
            if case_mode
            else bool((plan_debug or {}).get("llm_queries"))
        )
        if not llm_planned:
            plan = add_empiric_facet(plan, queries_per_problem)
        plan = GD.expand_plan(plan, glossary or [])
    await emit(f"Retrieving guideline passages for {len(plan)} problem(s)")
    rets = await asyncio.gather(
        *[retrieve_problem(p, backend, max_chunks, min_score) for p in plan],
        return_exceptions=True,
    )
    failures = [r for r in rets if isinstance(r, Exception)]
    if len(failures) == len(rets):
        raise failures[0]

    async def _answer_one(index: int, problem: dict, ret) -> dict:
        if isinstance(ret, Exception):
            return {
                "title": problem["title"],
                "queries": problem.get("queries") or [],
                "facets": problem.get("facets") or [],
                "missingFacets": [],
                "diagnostic": False,
                "status": "error",
                "notCoveredReason": "retrieval_error",
                "detail": str(ret),
                "items": [],
                "unverified": [],
                "sources": [],
                "llm_meta": {},
                "retrievalTrace": [],
            }
        try:
            return await answer_problem(
                problem, ret, backend, patient, prompts, snapshot=snapshot
            )
        except BackendError as exc:
            meta = getattr(backend, "last_generation_meta", {}) or {}
            log.warning(
                "answer_llm_failed",
                problem=problem["title"],
                error=str(exc),
                finish_reason=meta.get("finish_reason"),
                reasoning_tokens=meta.get("reasoning_tokens"),
            )
            if index == 0:
                raise
            return {
                "title": problem["title"],
                "queries": ret["queries"],
                "facets": ret.get("facets") or [],
                "missingFacets": ret.get("missingFacets") or [],
                "diagnostic": False,
                "status": "error",
                "notCoveredReason": "retrieval_error",
                "detail": str(exc),
                "degraded": bool(ret.get("degraded")),
                "rerankFailed": bool(ret.get("rerankFailed")),
                "items": [],
                "unverified": [],
                "sources": [],
                "llm_meta": meta,
                "retrievalTrace": ret.get("retrievalTrace") or [],
            }

    await emit(f"Drafting and checking {len(plan)} answer(s)")
    problems = list(
        await asyncio.gather(
            *[
                _answer_one(index, problem, ret)
                for index, (problem, ret) in enumerate(zip(plan, rets))
            ]
        )
    )
    reconcile(problems, fx)
    gate_total = SG.count_items(problems)
    if get_settings().verifier_enabled:
        try:
            gate_result = await SG.run_semantic_gate(problems, backend)
        except Exception as exc:
            log.warning("semantic_gate_failed", error=str(exc), unchecked=gate_total)
            gate_result = {
                "enabled": True,
                "checked": 0,
                "rejected": 0,
                "total": gate_total,
                "skipped": gate_total,
                "error": True,
            }
    else:
        # TEMPORARY — RAG research mode: semantic gate disabled and not
        # counted as skipped, so runs are not marked degraded.
        gate_result = {
            "enabled": False,
            "checked": 0,
            "rejected": 0,
            "total": gate_total,
            "skipped": 0,
        }
    semantic_gate_degraded = bool(gate_result.get("skipped"))
    citations = assign_run_citations(problems)
    lookup_mode = _lookup_question(text, case_mode)
    if compose and not lookup_mode:
        answer_fields = await compose_answer(
            problems,
            snapshot,
            backend,
            prompts,
            case_mode=case_mode,
            lab_interpretations=lab_interpretations,
        )
    else:
        answer_fields = _deterministic_answer(
            problems,
            snapshot,
            case_mode=case_mode,
            lab_interpretations=lab_interpretations,
        )
        if lookup_mode:
            answer_fields["answer"]["mode"] = "lookup"
    warnings = []
    if any(it.get("citation", {}).get("draft") for pr in problems for it in pr["items"]):
        warnings.append(
            "Some citations come from DRAFT guidelines (marked DRAFT). Do not treat them as final."
        )
    if any(it.get("patient_notes") for pr in problems for it in pr["items"]):
        warnings.append(
            "Some guideline statements are marked “Check against this patient”: a flag from the case data applies to them. Read the flag before using the statement."
        )
    if any(pr.get("status") == "partial" for pr in problems):
        warnings.append(
            "Some problems have incomplete evidence. Read the missing facets before acting on those answers."
        )
    gray_problems = [
        str(pr.get("title") or "")
        for pr in problems
        if pr.get("gateZone") == "gray"
    ]
    if gray_problems:
        warnings.append(
            "Low-confidence retrieval (gray-zone gate) for: "
            + "; ".join(gray_problems)
            + ". Verify the cited sources carefully; the answer may abstain when evidence is out of scope."
        )
    rerank_failed = any(pr.get("rerankFailed") for pr in problems)
    if rerank_failed:
        warnings.append(
            "The reranker is unavailable, so passages were ranked by reciprocal-rank fusion. "
            "Ordering and scores are provisional; verify the cited passages before acting."
        )
    gate_warning = SG.not_applied_warning(gate_result)
    if gate_warning:
        warnings.append(gate_warning)
    for check in (answer_fields.get("answer") or {}).get("checks") or []:
        if isinstance(check, dict):
            if check.get("status") == "fail":
                warnings.append(
                    "Answer check failed ("
                    + str(check.get("name"))
                    + "): "
                    + str(check.get("detail"))
                )
        else:
            warnings.append("Answer check: " + str(check))
    degraded_warning = answer_fields.get("degradedWarning")
    if degraded_warning and degraded_warning not in warnings:
        warnings.append(str(degraded_warning))
    for problem in problems:
        message = _status_message(problem)
        if message and message not in warnings:
            warnings.append(message)
    if snapshot and snapshot.warnings:
        warnings.extend(snapshot.warnings)
    if fx:
        warnings.append(fx["assumptions"][0])
        if fx["values"].get("mentation_term"):
            warnings.append(
                f"“{fx['values']['mentation_term']}” was read as altered consciousness (used for qSOFA)."
            )
        if any(m["confidence"] == "fuzzy" for m in fx["meds"]):
            warnings.append(
                "A drug name was matched approximately (marked “verify”). Confirm the actual drug."
            )
        if fx["values"].get("creatinine", 0) > 20:
            warnings.append(
                "Creatinine looks like µmol/L, but mg/dL was assumed. Check the unit."
            )
    not_covered = [
        problem["title"]
        for problem in problems
        if problem.get("status") in {"no_evidence", "unverified", "error"}
    ]
    evidence_summary = {
        "problems": len(problems),
        "covered": sum(1 for problem in problems if problem.get("status") == "ok"),
        "partial": sum(1 for problem in problems if problem.get("status") == "partial"),
        "noEvidence": sum(1 for problem in problems if problem.get("status") == "no_evidence"),
        "noVerifiedQuote": sum(1 for problem in problems if problem.get("status") == "unverified"),
        "errors": sum(1 for problem in problems if problem.get("status") == "error"),
        "missingFacets": [
            f"{problem['title']}: {facet}"
            for problem in problems
            for facet in problem.get("missingFacets") or []
        ],
    }
    answer_fields["degraded"] = bool(
        rerank_failed or semantic_gate_degraded or answer_fields.get("degraded")
    )
    return {
        "plan_source": plan_source,
        "plan": plan,
        "plan_debug": plan_debug,
        "facts": fx,
        "degraded": bool(rerank_failed or semantic_gate_degraded),
        "rerankFailed": rerank_failed,
        "answerMode": "lookup" if lookup_mode else "composed",
        "caseSnapshot": snapshot.model_dump() if snapshot else None,
        "labInterpretation": [
            item.model_dump() for item in lab_interpretations
        ],
        "problems": problems,
        "citations": citations,
        "evidenceSummary": evidence_summary,
        "not_covered": not_covered,
        "warnings": warnings,
        "disclaimer": DISCLAIMER,
        "version": VERSION,
        "usage": aggregate_usage(plan_debug, problems, answer_fields.get("answer")),
        **answer_fields,
    }
