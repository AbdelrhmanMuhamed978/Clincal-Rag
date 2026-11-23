"""Plan -> retrieve -> draft -> verify. Only planning and drafting use the LLM; every check is code.

This is the v3.3 port of the original pipeline. Retrieval and generation are
injected by the FastAPI backend; the verification functions remain pure code.
"""
import asyncio, difflib, json, re

VERSION = "3.3"

from app.core.logging import get_logger
from app.rag import facts as F

log = get_logger(__name__)

DISCLAIMER = ("Decision support only. Not a substitute for clinical judgement. Medication flags come from a "
              "rule table compiled from public sources and are pending clinician review.")

PLAN_PROMPT = """You are helping a clinician search clinical practice guidelines.
Read the case and list the distinct clinical problems that need guideline-based management (at most {n}).
Rules:
- Use syndromes or diagnoses (for example "septic shock", "ARDS", "acute kidney injury", "thrombocytopenia"), not single symptoms.
- Include only problems that the case text or its numbers support. Never add a condition the case does not mention.
- Include antiplatelet or anticoagulant management when the patient takes such drugs and has a bleeding risk.
- Titles are short and contain no age words.
- For each problem give a search query (8 to 20 words) written for a guideline database: no patient identifiers, include the key patient factors.
Output ONLY JSON in this form and nothing else:
{{"problems":[{{"title":"...","query":"..."}}]}}

Case:
{case}
"""

ANSWER_PROMPT = """You are a clinical guideline assistant. Use ONLY the numbered sources below. Do not use outside knowledge and do not give patient-specific orders.
Problem: {problem}
Patient context: {patient}

Sources:
{context}

List up to {k} recommendations from the sources that directly address the problem. Stay close to the source wording: keep "suggest" as suggest and "recommend" as recommend, and copy numbers, doses and units exactly.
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
Cite statements with the supplied citation IDs in square brackets, for example [S1].
Return ONLY JSON in this form:
{{"summary":"two to four sentences","citations":["S1"]}}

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
        label = f"{c.get('society', '')} {c.get('year', '')}".strip() + (" (DRAFT)" if draft else " (FINAL)")
        out.append({"label": label, "section": c.get("section") or "General", "page": str(c.get("page", "")),
                    "strength": c.get("strength") or "", "draft": draft, "text": (c.get("text") or "").strip(),
                    "score": c.get("rerank_score")})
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
    c = {k: s[k] for k in ("id", "label", "section", "page", "strength", "draft")}
    if s.get("score") is not None: c["score"] = round(float(s["score"]), 2)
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
        _positive_terms(t, r"pneumon|consolidation|infiltrat|sepsis|septic|infection|fever")
        or "fever" in ids
        or "leukocytosis" in ids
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


async def make_plan(text, flags, backend, n, prompts=None):
    ids, llm = {f["id"] for f in flags}, []
    prompts = prompts or {}
    question = extract_question(text)
    raw = ""
    meta: dict = {}
    plan_error: str | None = None
    try:
        _plan_prompt = prompts.get("plan") or PLAN_PROMPT
        raw = await backend.generate(_plan_prompt.format(n=n, case=text), 500)
        meta = getattr(backend, "last_generation_meta", {}) or {}
        log.info(
            "plan_llm_response",
            chars=len(raw),
            empty=not raw.strip(),
            finish_reason=meta.get("finish_reason"),
            reasoning_tokens=meta.get("reasoning_tokens"),
            max_tokens=meta.get("max_tokens"),
        )
        data = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
        llm = [
            {
                "title": str(p["title"])[:80],
                "query": str(p["query"])[:300],
                "max_items": 4,
            }
            for p in data["problems"]
            if p.get("title") and p.get("query")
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
    rules = rule_problems(text, flags)
    rfam = {_family(_primary(p["title"])) for p in rules} - {None}
    ok, seen = [], set()
    for p in llm:
        if not _grounded(p, text, ids): continue
        fam = _family(_primary(p["title"]))
        if fam and (fam in seen or fam in rfam): continue
        if fam: seen.add(fam)
        ok.append(p)
    ok.sort(key=lambda p: _family(_primary(p["title"])) is None)

    explicit = []
    if question and "?" in question and question.strip() != text.strip():
        qp = question_problem(question)
        if not any(_norm(qp["query"]) == _norm(p["query"]) for p in rules + ok):
            explicit.append(qp)

    llm_accepted_before_question = len(ok)
    if explicit:
        # The explicit question is the user's primary intent. Keep
        # deterministic rule problems, but do not add LLM-derived duplicates.
        ok = []

    plan = (explicit + rules + ok)[:max(n, len(explicit) + len(rules))]
    source_parts = []
    if explicit:
        source_parts.append("question")
    if rules:
        source_parts.append("rules")
    if ok:
        source_parts.append("llm")
    source = "+".join(source_parts) or "rules"
    debug = {
        "question": question,
        "explicit_question": bool(explicit),
        "llm_chars": len(raw),
        "llm_empty": not raw.strip(),
        "llm_error": plan_error,
        "llm_count": len(llm),
        "accepted_count": len(ok),
        "llm_accepted_before_question": llm_accepted_before_question,
        "llm_meta": meta,
    }
    return plan or fallback_plan(text, flags), source, debug


# ---------- one problem ----------
async def retrieve_problem(p, backend, n_queries, max_chunks, min_score):
    queries = list(p.get("queries") or [p["query"], f"{p['title']} recommendation"][:n_queries])
    rets = await asyncio.gather(*[backend.retrieve(q) for q in queries])
    lists, errors = [], 0
    for r in rets:
        ctx = r["context"]
        if ctx.startswith("ERROR"): errors += 1; continue
        lists.append(sources_from_chunks(r["chunks"]) if r.get("chunks") else sources_from_text(ctx))
    multi = len(queries) > 2
    srcs = number_sources(_interleave(lists), p.get("max_chunks") or max_chunks, min_score, keep_order=multi)
    return {"queries": queries, "sources": srcs, "errored": errors == len(rets)}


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


async def answer_problem(p, ret, backend, patient, prompts=None):
    sources = ret["sources"]
    res = {"title": p["title"], "queries": ret["queries"], "status": "not_found", "items": [], "unverified": [],
           "sources": [_cite(s) | {"excerpt": s["text"][:400], "score": s["score"]} for s in sources.values()],
           "llm_meta": {}}
    if ret["errored"]: return res | {"status": "error", "detail": "Retrieval returned an error."}
    if not sources: return res
    k = p.get("max_items", 3)
    prompts = prompts or {}
    _ans_prompt = prompts.get("answer") or ANSWER_PROMPT
    generate = getattr(backend, "generate_low_reasoning", backend.generate)
    out = await generate(_ans_prompt.format(problem=p["title"], patient=patient, k=k, context=context_text(sources)), 450 + 60 * k)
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
        if src_ and not on_topic(stems, src_["text"] + " " + src_["section"]): issues.append("source does not mention the question topic")
        entry = {"recommendation": it["rec"], "quote": it["quote"]} | ({"repaired": it["repaired"]} if it.get("repaired") else {})
        if it["tag"] in sources: entry["citation"] = _cite(sources[it["tag"]])
        (res["unverified"] if issues else res["items"]).append(entry | ({"issues": issues} if issues else {}))
    res["status"] = "ok" if res["items"] else ("unverified" if items else "not_found")
    return res


# ---------- summary ----------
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


def question_problem(question: str) -> dict:
    cleaned = clean_question(question)
    queries = [cleaned]
    extra = f"{cleaned} recommendations"
    if _norm(extra) != _norm(cleaned):
        queries.append(extra)
    return {
        "title": short_title(question),
        "query": cleaned,
        "queries": queries,
        "topic": sorted(topic_stems(cleaned, whole=True)),
        "max_items": 4,
    }


async def question_plan(text, backend, prompts=None):
    cleaned = clean_question(text)
    q = cleaned
    prompts = prompts or {}
    _rw_prompt = prompts.get("rewrite") or REWRITE_PROMPT
    raw = ""
    meta: dict = {}
    rewrite_error: str | None = None
    try:
        raw = (await backend.generate(_rw_prompt.format(q=text[:500]), 60)).strip()
        meta = getattr(backend, "last_generation_meta", {}) or {}
        r = raw.splitlines()[0].strip(" \"'") if raw else ""
        if 2 <= len(r.split()) <= 24 and ":" not in r and "NOT_FOUND" not in r:
            q = r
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
    queries = [q] + ([cleaned] if _norm(cleaned) != _norm(q) else [f"{q} recommendations"])
    problem = {
        "title": short_title(text),
        "query": q,
        "queries": queries,
        "topic": sorted(topic_stems(cleaned, whole=True)),
        "max_items": 4,
    }
    debug = {
        "question": text,
        "llm_chars": len(raw),
        "llm_error": rewrite_error,
        "llm_meta": meta,
    }
    return [problem], debug


async def analyze(text, backend, emit, prompts=None, rules=None, max_problems=8, queries_per_problem=2, max_chunks=8, min_score=0.30):
    prompts = prompts or {}
    if is_smalltalk(text):
        return {"plan_source": "chat", "chat": "I'm here. Ask a guideline question (for example \"vasopressors in septic shock\") "
                "or paste a full case with vitals, labs and medications.", "facts": None, "problems": [], "not_covered": [],
                "warnings": [], "disclaimer": DISCLAIMER, "version": VERSION, "plan": [], "plan_debug": {}}
    case_mode = len(text.split()) >= 40
    fx = None
    if case_mode:
        await emit("Reading values and medications")
        fx = F.analyze_facts(text, rules)
    flags = fx["flags"] if fx else []
    patient = fx["summary"] if fx else "not given"
    if case_mode:
        await emit("Planning the guideline questions")
        plan, plan_source, plan_debug = await make_plan(text, flags, backend, max_problems, prompts)
    else:
        await emit("Preparing the search")
        plan, plan_debug = await question_plan(text, backend, prompts)
        plan_source = "single_question"
    await emit(f"Retrieving guideline passages for {len(plan)} problem(s)")
    rets = await asyncio.gather(*[retrieve_problem(p, backend, queries_per_problem, max_chunks, min_score) for p in plan],
                                return_exceptions=True)
    failures = [r for r in rets if isinstance(r, Exception)]
    if len(failures) == len(rets): raise failures[0]
    problems = []
    for i, (p, ret) in enumerate(zip(plan, rets), 1):
        await emit(f"Drafting and checking answer {i} of {len(plan)}: {p['title']}")
        if isinstance(ret, Exception):
            problems.append({"title": p["title"], "queries": [], "status": "error", "detail": str(ret), "items": [], "unverified": [], "sources": [], "llm_meta": {}})
            continue
        try:
            problems.append(await answer_problem(p, ret, backend, patient, prompts))
        except BackendError as e:
            meta = getattr(backend, "last_generation_meta", {}) or {}
            log.warning(
                "answer_llm_failed",
                problem=p["title"],
                error=str(e),
                finish_reason=meta.get("finish_reason"),
                reasoning_tokens=meta.get("reasoning_tokens"),
            )
            if i == 1: raise
            problems.append({"title": p["title"], "queries": ret["queries"], "status": "error", "detail": str(e), "items": [], "unverified": [], "sources": [], "llm_meta": meta})
    reconcile(problems, fx)
    summary = await summarize_verified(problems, backend, prompts)
    warnings = []
    if any(it.get("citation", {}).get("draft") for pr in problems for it in pr["items"]):
        warnings.append("Some citations come from DRAFT guidelines (marked DRAFT). Do not treat them as final.")
    if any(it.get("patient_notes") for pr in problems for it in pr["items"]):
        warnings.append("Some guideline statements are marked “Check against this patient”: a flag from the case data applies to them. Read the flag before using the statement.")
    if any(pr["status"] != "ok" for pr in problems):
        warnings.append("“Not covered” means the loaded guidelines gave no verifiable answer. It does not mean the topic is unimportant or safe.")
    if fx:
        warnings.append(fx["assumptions"][0])
        if fx["values"].get("mentation_term"):
            warnings.append(f"“{fx['values']['mentation_term']}” was read as altered consciousness (used for qSOFA).")
        if any(m["confidence"] == "fuzzy" for m in fx["meds"]):
            warnings.append("A drug name was matched approximately (marked “verify”). Confirm the actual drug.")
        if fx["values"].get("creatinine", 0) > 20:
            warnings.append("Creatinine looks like µmol/L, but mg/dL was assumed. Check the unit.")
    return {"plan_source": plan_source, "plan": plan, "plan_debug": plan_debug, "facts": fx, "problems": problems,
            "not_covered": [p["title"] for p in problems if p["status"] != "ok"],
            "warnings": warnings, "disclaimer": DISCLAIMER, "version": VERSION,
            **summary}
