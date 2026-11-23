"""Plan -> retrieve -> draft -> verify. Only planning and drafting use the LLM; every check is code.

This is the v3.3 port of the original pipeline. Retrieval and generation are
injected by the FastAPI backend; the verification functions remain pure code.
"""
import asyncio, difflib, json, re

VERSION = "3.4"

from app.core.logging import get_logger
from app.rag import case_snapshot as CS
from app.rag import facts as F
from app.rag.case_snapshot import CaseSnapshot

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
- For each problem return 1 to {max_queries} focused search queries. You decide the number from the distinct clinical facets needed (for example diagnosis, severity, treatment, dosing, monitoring, safety, special population, timing). Do not just repeat the question.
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

QUERY_PLAN_PROMPT = """Rewrite the clinician's message into 1 to {max_queries} distinct search queries for a clinical practice guideline database.
Use one query per facet that matters (for example diagnosis, treatment, dosing, monitoring, safety, special population).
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
{{"bottomLine":"2-4 sentences with citations","patientApplication":"what in the case changes the answer, with citations","rationale":[{{"text":"one clinical reason, with citation","citations":["C1"]}}],"uncertainty":["what is uncertain or missing"],"missingData":["data that would change the answer"],"nextSteps":["safe next step or monitoring point, with citation"],"citations":["C1"]}}

Case snapshot:
{snapshot}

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

First identify the exact decision requested. For a question about an induction regimen, include the named induction regimen, dose, duration and baseline toxicity monitoring. Do not substitute consolidation or maintenance therapy for induction.
List up to {k} recommendations from the sources that directly address the problem and cover every evidence facet that is directly supported by a source. Stay close to the source wording: keep "suggest" as suggest and "recommend" as recommend, and copy numbers, doses and units exactly.
Keep every population, severity and condition from the source (for example "severe", "adults", "unless a contraindication exists", "only if"). The QUOTE must contain those words. Keep negations ("not", "against", "no recommendation") exactly.
If the problem asks for a definition, threshold, cutoff, dose or duration, include the exact statement from the sources even when it appears in a definition, remarks or background section. Quote the number and units exactly.
Use exactly this format for each item, with a blank line between items:
SOURCE: S<number>
RECOMMENDATION: one sentence
QUOTE: words copied exactly from that source, at most 30 words. For a definition or threshold, quote the entire defining sentence, including the population.
If the sources do not directly address the problem, output exactly: NOT_FOUND

Format example (invented content, for format only):
SOURCE: S1
RECOMMENDATION: Drug X is recommended for condition Y.
QUOTE: we recommend drug X for condition Y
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
    s = re.sub(r"[\u2010-\u2015]", "-", s)
    s = re.sub(r"[\"'\u2018\u2019\u201c\u201d`*]", "", s)
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    return re.sub(r"\s+", " ", s).strip(" .…")


def _display_text(value):
    text = str(value or "")
    text = re.sub(r"(?<=\d)\ufffd(?=\d)", "–", text)
    text = re.sub(r"(?<=\w)\ufffd(?=\w)", "-", text)
    return text.replace("\ufffd", "")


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
        base = f"{c.get('society', '')} {c.get('year', '')}".strip()
        label = (base or "Guideline") + (" (DRAFT)" if draft else " (FINAL)")
        out.append(
            {
                "label": label,
                "section": c.get("section") or "General",
                "page": str(c.get("page", "")),
                "strength": c.get("strength") or "",
                "draft": draft,
                "text": (c.get("text") or "").strip(),
                "score": c.get("rerank_score"),
                "chunkId": c.get("chunk_id"),
                "documentId": c.get("document_id"),
                "workspaceId": c.get("workspace_id"),
                "sourceStatus": c.get("status"),
                "indexStatus": c.get("index_status"),
                "table": bool(c.get("table")),
                "bbox": c.get("bbox") or [],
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


def context_text(sources):
    return "\n".join(f"[{s['id']}] {s['label']} | {s['section']} | p.{s['page']}" + (f" | {s['strength']}" if s["strength"] else "")
                     + f"\n{s['text']}\n" for s in sources.values())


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


def support_ratio(rec, text):
    words = [w for w in re.findall(r"[a-z]{4,}", rec.lower()) if w not in STOP]
    if not words: return 1.0
    stems = {w[:5] for w in re.findall(r"[a-z]{4,}", text.lower())}
    return sum(w[:5] in stems for w in words) / len(words)


QUALIFIERS = ["severe", "moderate", "mild", "children", "pediatric", "paediatric", "neonat", "infant", "surgical", "postoperative",
              "pregnan", "cirrho", "dialysis", "cancer", "elderly", "older"]
NEG = re.compile(r"\b(no recommendation|not recommend\w*|recommend\w* against|suggest\w* against|against|should not|do not|not be used|not routinely|avoid\w*)\b")
COND_SRC = re.compile(r"\b(unless|except|only if|only when|provided that|in the absence of|contraindication)\b")
COND_REC = re.compile(r"\b(unless|except|only|if|when|provided|absence|contraindication|without)\b")


def scope_issues(rec, quote):
    """The recommendation must not widen, narrow or flip what the quoted words say."""
    r, q, out = _norm(rec), _norm(quote), []
    for w in QUALIFIERS:
        if re.search(rf"\b{w}", r) and not re.search(rf"\b{w}", q): out.append(f"“{w}” is not in the quoted text")
    if bool(NEG.search(q)) != bool(NEG.search(r)): out.append("negation or no-recommendation wording differs from the quote")
    if COND_SRC.search(q) and not COND_REC.search(r): out.append("drops a condition stated in the quote (unless/except/only if)")
    return out


def verify_item(item, sources):
    src = sources.get(item["tag"])
    if not src: return ["cited source is not among the retrieved sources"]
    text, issues = _norm(src["text"]), []
    frags = [f for f in re.split(r"\.\.\.|…", item["quote"]) if _norm(f)]
    if not frags or any(_norm(f) not in text for f in frags): issues.append("quote not found in the cited source")
    missing = [n for n in re.findall(r"\d+(?:\.\d+)?", _norm(item["rec"]))
               if not re.search(rf"(?<![\d.]){re.escape(n)}(?!\d)", text)]
    if missing: issues.append("number(s) not in source: " + ", ".join(missing))
    if support_ratio(item["rec"], src["text"]) < 0.5: issues.append("recommendation wording is not supported by the source text")
    if STRONG.search(item["rec"]) and SOFT.search(src["strength"] + " " + item["quote"]):
        issues.append("wording is stronger than the source")
    issues += scope_issues(item["rec"], item["quote"])
    return issues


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


def repair_item(item, sources, threshold=0.88):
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
) -> list[dict]:
    merged: list[dict] = []
    seen_queries: set[str] = set()
    seen_families: set[str] = set()

    def merge_into(existing: dict, problem: dict) -> None:
        existing_queries = existing.setdefault("queries", [])
        existing_keys = {_norm(query) for query in existing_queries}
        for query in problem.get("queries") or []:
            if _norm(query) not in existing_keys and len(existing_queries) < 8:
                existing_queries.append(query)
                existing_keys.add(_norm(query))
        existing_facets = existing.setdefault("facets", [])
        existing_facet_keys = {_norm(facet.get("query", "")) for facet in existing_facets}
        for facet in problem.get("facets") or []:
            if (
                _norm(facet.get("query", "")) not in existing_facet_keys
                and len(existing_facets) < 8
            ):
                existing_facets.append(facet)
                existing_facet_keys.add(_norm(facet.get("query", "")))

    def add(problem: dict) -> None:
        query_keys = {_norm(q) for q in problem.get("queries") or [problem.get("query", "")]}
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
        if existing is not None:
            merge_into(existing, problem)
            return
        if query_keys & seen_queries:
            return
        merged.append(problem)
        seen_queries.update(query_keys)
        if family:
            seen_families.add(family)

    for problem in explicit + llm + rules:
        add(problem)
        if len(merged) >= n:
            break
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
        _plan_prompt = prompts.get("plan") or PLAN_PROMPT
        raw = await backend.generate(
            _plan_prompt.format(
                n=n,
                case=text,
                snapshot=CS.snapshot_context(snapshot),
                max_queries=max_queries,
            ),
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

    plan = _merge_plan(explicit, llm, rules, n)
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
    facet_counts: dict[str, int] = {}
    for facet, result in zip(facets, rets):
        if isinstance(result, Exception):
            errors += 1
            facet_counts[facet["name"]] = 0
            continue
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
        kept = [
            source
            for source in facet_sources
            if source.get("score") is None or source["score"] >= min_score
        ]
        facet_counts[facet["name"]] = len(kept)
        if kept:
            lists.append(kept)

    multi = len(lists) > 2
    srcs = number_sources(
        _interleave(lists), p.get("max_chunks") or max_chunks, min_score, keep_order=multi
    )
    diagnostic = False
    if not srcs:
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
    return {
        "queries": queries,
        "facets": facets,
        "missingFacets": [] if diagnostic else missing_facets,
        "diagnostic": diagnostic,
        "sources": srcs,
        "errored": errors == len(rets),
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
    }
    if ret["errored"]:
        return res | {
            "status": "error",
            "notCoveredReason": "retrieval_error",
            "detail": "Retrieval returned an error.",
        }
    if not sources:
        return res
    k = p.get("max_items", 6)
    prompts = prompts or {}
    _ans_prompt = prompts.get("answer") or ANSWER_PROMPT
    generate = getattr(backend, "generate_low_reasoning", backend.generate)
    facets = json.dumps(
        [
            {"name": facet.get("name"), "query": facet.get("query")}
            for facet in p.get("facets") or []
        ],
        ensure_ascii=False,
    )
    out = await generate(
        _ans_prompt.format(
            problem=p["title"],
            patient=patient,
            k=k,
            facets=facets,
            context=context_text(sources),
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
    items = parse_items(out)
    for it in items:
        it = repair_item(it, sources)
        issues = verify_item(it, sources)
        src_ = sources.get(it["tag"])
        if src_ and not on_topic(stems, src_["text"] + " " + src_["section"]):
            issues.append("source does not mention the question topic")
        conditional = _conditional_applicability(it, snapshot)
        if conditional:
            issues.append(conditional)
        entry = {"recommendation": it["rec"], "quote": it["quote"]} | (
            {"repaired": it["repaired"]} if it.get("repaired") else {}
        )
        if it["tag"] in sources:
            entry["citation"] = _cite(sources[it["tag"]])
        (res["unverified"] if issues else res["items"]).append(
            entry | ({"issues": issues} if issues else {})
        )
    if res["items"]:
        res["status"] = "partial" if res["missingFacets"] else "ok"
        res["notCoveredReason"] = (
            "partial_evidence" if res["missingFacets"] else None
        )
    elif res["diagnostic"]:
        res["status"] = "no_evidence"
        res["notCoveredReason"] = "no_evidence"
    else:
        res["status"] = "unverified"
        res["notCoveredReason"] = "no_verified_quote"
    return res


# ---------- structured answer ----------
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
                }
            )
    return verified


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


def _numbers(text: str) -> set[str]:
    out: set[str] = set()
    for value in re.findall(r"\b\d+(?:\.\d+)?\b", text or ""):
        out.add(value)
        if "." in value:
            out.add(value.rstrip("0").rstrip("."))
    return out


def _citations_in(text: str) -> set[str]:
    return set(re.findall(r"\bC\d+\b", text or ""))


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


def _deterministic_answer(problems, snapshot, *, case_mode: bool) -> dict:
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
        else "No structured case context was confirmed."
    )
    answer = {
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
        "source": source,
        "meta": {},
    }
    answer = _clean_answer(answer)
    return {
        "answer": answer,
        "summary": answer["bottomLine"],
        "summary_citations": answer["citations"],
        "summary_source": source,
        "summary_meta": {},
    }


async def compose_answer(problems, snapshot, backend, prompts=None, *, case_mode: bool = False):
    verified = _verified_payload(problems)
    statuses = _status_payload(problems)
    if not verified:
        return _deterministic_answer(problems, snapshot, case_mode=case_mode)
    known_ids = {
        str(item["citation"]) for item in verified if item.get("citation")
    }
    evidence_text = json.dumps(verified, ensure_ascii=False)
    snapshot_text = CS.snapshot_context(snapshot)
    known_numbers = _numbers(evidence_text + " " + snapshot_text)
    meta: dict = {}
    try:
        prompt = (prompts or {}).get("narrative") or ANSWER_COMPOSER_PROMPT
        generate = getattr(backend, "generate_low_reasoning", backend.generate)
        raw = await generate(
            prompt.format(
                snapshot=snapshot_text,
                verified=evidence_text,
                statuses=json.dumps(statuses, ensure_ascii=False),
            ),
            1400,
        )
        meta = getattr(backend, "last_generation_meta", {}) or {}
        data = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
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
            "source": "llm",
            "meta": meta,
        }
        used = _citations_in(_answer_citation_texts(answer))
        if used - known_ids:
            raise ValueError("answer cites unknown sources")
        if not (used & known_ids):
            raise ValueError("answer has no valid citation")
        answer["citations"] = sorted(used & known_ids)
        extra_numbers = _answer_numbers(answer) - known_numbers
        if extra_numbers:
            raise ValueError(f"answer contains numbers not in evidence: {sorted(extra_numbers)}")
        answer = _clean_answer(answer)
        return {
            "answer": answer,
            "summary": answer["bottomLine"],
            "summary_citations": sorted(used & known_ids),
            "summary_source": "llm",
            "summary_meta": meta,
        }
    except Exception as exc:
        log.warning(
            "answer_composer_failed",
            error=str(exc),
            finish_reason=meta.get("finish_reason"),
            reasoning_tokens=meta.get("reasoning_tokens"),
        )
        return _deterministic_answer(problems, snapshot, case_mode=case_mode)


async def summarize_verified(problems, backend, prompts=None):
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
    prompt = (prompts or {}).get("summary") or SUMMARY_PROMPT
    meta: dict = {}
    try:
        generate = getattr(backend, "generate_low_reasoning", backend.generate)
        raw = await generate(
            prompt.format(
                verified=json.dumps(verified, ensure_ascii=False),
                not_covered=json.dumps(not_covered, ensure_ascii=False),
            ),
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
            "summary_source": "fallback",
            "summary_meta": meta,
        }


# ---------- whole request ----------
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
        custom_rewrite = prompts.get("rewrite")
        if custom_rewrite:
            raw = (await backend.generate(custom_rewrite.format(q=text[:500]), 60)).strip()
            meta = getattr(backend, "last_generation_meta", {}) or {}
            line = raw.splitlines()[0].strip(" \"'") if raw else ""
            if 2 <= len(line.split()) <= 24 and ":" not in line and "NOT_FOUND" not in line:
                llm_queries = [line]
        else:
            raw = await backend.generate(
                QUERY_PLAN_PROMPT.format(q=text[:800], max_queries=max_queries), 400
            )
            meta = getattr(backend, "last_generation_meta", {}) or {}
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
    queries = _sanitize_queries(
        list(llm_queries) + list(problem["queries"]), problem["title"], max_queries
    )
    problem["queries"] = queries
    problem["query"] = queries[0]
    problem["facets"] = _facets_for(queries, raw_facets, prefix="query")
    for index, facet in enumerate(problem["facets"]):
        facet["required"] = index == 0
    if problem["facets"]:
        problem["facets"][0]["name"] = "question"
    debug = {
        "question": text,
        "llm_chars": len(raw),
        "llm_error": rewrite_error,
        "llm_queries": len(llm_queries),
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
    patient = CS.snapshot_context(snapshot) if snapshot else (fx["summary"] if fx else "not given")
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
                "items": [],
                "unverified": [],
                "sources": [],
                "llm_meta": meta,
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
    citations = assign_run_citations(problems)
    answer_fields = await compose_answer(
        problems, snapshot, backend, prompts, case_mode=case_mode
    )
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
    return {
        "plan_source": plan_source,
        "plan": plan,
        "plan_debug": plan_debug,
        "facts": fx,
        "caseSnapshot": snapshot.model_dump() if snapshot else None,
        "problems": problems,
        "citations": citations,
        "evidenceSummary": evidence_summary,
        "not_covered": not_covered,
        "warnings": warnings,
        "disclaimer": DISCLAIMER,
        "version": VERSION,
        **answer_fields,
    }
