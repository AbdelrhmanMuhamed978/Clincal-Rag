"""Hybrid agentic chunker.

Design (from the architecture note):
  - Code does structure (parse, split, validate). The LLM only judges and fixes.
  - Chunk text is NEVER rewritten. The LLM only chooses split points and metadata.
  - Stored text must be a verbatim slice of the source page text, so quotes stay checkable.

Pipeline:
  1. parse   (code):  text + page markers -> list of {page, text}
  2. profile (LLM, once): document kind + strategy (shown to user)
  3. split   (code):  headings -> blocks -> sentences, max ~max_tokens
  4. critic  (LLM, per batch): keep / merge_with_previous / split_here
  5. enrich  (LLM):   section path, strength, population, status (FINAL/DRAFT)
  6. validate (code): chunk text must be a verbatim slice of its page text
  7. human review: handled in the UI (accepted/rejected/edited)

The LLM is injected as `llm(prompt: str) -> str` so this module runs both on Colab
(vLLM) and in tests (fake backend).
"""
import re, json, math
from typing import Callable, List, Dict, Any

LLM = Callable[[str], str]

MAX_TOKENS_DEFAULT = 400
WORDS_PER_TOKEN = 0.75


def _tok(s: str) -> int:
    return int(len(s.split()) / WORDS_PER_TOKEN)


# ---------- 1. parse ----------
PAGE_MARKER = re.compile(r"(?m)^\s*---\s*Page\s+(\d+)\s*---\s*$")


def parse_pages(text: str) -> List[Dict[str, Any]]:
    """Split a full document text into per-page blocks using '--- Page N ---' markers."""
    pages = []
    parts = PAGE_MARKER.split(text)
    if len(parts) == 1:
        return [{"page": 1, "text": text.strip()}]
    if parts[0].strip():
        pages.append({"page": 1, "text": parts[0].strip()})
    for i in range(1, len(parts), 2):
        num = int(parts[i])
        body = parts[i + 1] if i + 1 < len(parts) else ""
        pages.append({"page": num, "text": body.strip()})
    return pages


# ---------- 2. profile ----------
PROFILE_PROMPT = """You are profiling a clinical document to choose a chunking strategy.
Document sample (first ~1500 words):
{sample}

User guidance (may be empty): {guidance}

Reply ONLY with JSON:
{{"kind":"guideline|protocol|paper|textbook|other",
  "structure":"headings|numbered_recommendations|free_text|mixed",
  "strategy":"split by recommendation grade; keep tables intact; ...",
  "notes":"one sentence for the user"}}"""


def profile_document(llm: LLM, pages: List[Dict], guidance: str = "") -> Dict[str, Any]:
    sample = " ".join(p["text"] for p in pages[:3])[:6000]
    raw = llm(PROFILE_PROMPT.format(sample=sample, guidance=guidance or "(none)"))
    try:
        return json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    except Exception:
        return {"kind": "other", "structure": "mixed", "strategy": "split by headings then sentences", "notes": "profiling failed; using default strategy"}


# ---------- 3. split (code) ----------
HEADING_RE = re.compile(r"(?m)^(#{1,6}\s+.+|[A-Z][A-Za-z ,\-]{3,60}:?\s*)$")


def _sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def split_page(page_text: str, max_tokens: int = MAX_TOKENS_DEFAULT) -> List[str]:
    """Split a page into candidate chunks: first by headings, then by sentences, <= max_tokens."""
    lines = page_text.splitlines()
    blocks, cur = [], []
    for ln in lines:
        if HEADING_RE.match(ln.strip()) and cur:
            blocks.append("\n".join(cur).strip()); cur = [ln]
        else:
            cur.append(ln)
    if cur: blocks.append("\n".join(cur).strip())
    blocks = [b for b in blocks if b]

    out = []
    for b in blocks:
        if _tok(b) <= max_tokens:
            out.append(b); continue
        sents = _sentences(b)
        buf = []
        for s in sents:
            if buf and _tok(" ".join(buf + [s])) > max_tokens:
                out.append(" ".join(buf)); buf = [s]
            else:
                buf.append(s)
        if buf: out.append(" ".join(buf))
    return out


def candidate_chunks(pages: List[Dict], max_tokens: int = MAX_TOKENS_DEFAULT) -> List[Dict[str, Any]]:
    out = []
    for p in pages:
        for i, t in enumerate(split_page(p["text"], max_tokens)):
            out.append({"page": p["page"], "text": t, "index": i})
    return out


# ---------- 4. critic ----------
CRITIC_PROMPT = """You are a chunk critic for a clinical RAG system.
User guidance: {guidance}

For each candidate chunk below, decide: KEEP, MERGE_WITH_PREVIOUS, or SPLIT (and where).
Rules:
 - Chunk text must stay verbatim; you only decide boundaries.
 - A chunk should be self-contained (one topic).
 - Do not split a table or a recommendation from its strength grade.
 - Flag chunks that mix two topics or cut mid-sentence.

Candidates:
{candidates}

Reply ONLY with JSON: {{"decisions":[{{"i":0,"action":"KEEP|MERGE_WITH_PREVIOUS|SPLIT","note":"..."}}]}}"""


def critic(llm: LLM, chunks: List[Dict], guidance: str = "", batch_size: int = 12) -> List[Dict]:
    decisions = []
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        cand_text = "\n".join(f"[{i}] {c['text'][:500]}" for i, c in enumerate(batch))
        raw = llm(CRITIC_PROMPT.format(guidance=guidance or "(none)", candidates=cand_text))
        try:
            d = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])["decisions"]
        except Exception:
            d = [{"i": i, "action": "KEEP", "note": "critic parse failed"} for i in range(len(batch))]
        for dd in d:
            idx = dd.get("i", 0)
            if 0 <= idx < len(batch):
                decisions.append({"global": start + idx, "action": dd.get("action", "KEEP"), "note": dd.get("note", "")})
    decided = {d["global"] for d in decisions}
    for i in range(len(chunks)):
        if i not in decided:
            decisions.append({"global": i, "action": "KEEP", "note": ""})
    return decisions


def apply_decisions(chunks: List[Dict], decisions: List[Dict]) -> List[Dict]:
    """Apply MERGE_WITH_PREVIOUS; SPLIT is left as a marker note (UI handles manual split)."""
    by_i = {d["global"]: d for d in decisions}
    out = []
    for i, c in enumerate(chunks):
        d = by_i.get(i, {"action": "KEEP"})
        action = d.get("action", "KEEP")
        if action == "MERGE_WITH_PREVIOUS" and out:
            out[-1]["text"] = out[-1]["text"] + "\n\n" + c["text"]
            out[-1]["merged"] = True
            out[-1]["note"] = d.get("note", "")
        else:
            nc = dict(c)
            nc["critic_action"] = action
            nc["critic_note"] = d.get("note", "")
            out.append(nc)
    return out


# ---------- 5. enrich ----------
ENRICH_PROMPT = """Extract metadata for this chunk from a clinical document.
Chunk:
{text}

Reply ONLY with JSON:
{{"section_path":"...", "strength":"strong|weak|conditional|none",
  "population":"...", "status":"FINAL|DRAFT|unknown", "topic":"..."}}"""


def enrich(llm: LLM, chunk: Dict) -> Dict:
    raw = llm(ENRICH_PROMPT.format(text=chunk["text"][:1500]))
    try:
        meta = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    except Exception:
        meta = {"section_path": "", "strength": "none", "population": "", "status": "unknown", "topic": ""}
    chunk["metadata"] = meta
    return chunk


# ---------- 6. validate (code, no LLM) ----------
def is_verbatim(chunk_text: str, page_text: str) -> bool:
    """Chunk text must be a verbatim slice (substring) of the page text, ignoring whitespace runs."""
    def norm(s):
        return re.sub(r"\s+", " ", s).strip()
    ct, pt = norm(chunk_text), norm(page_text)
    return ct in pt and len(ct) > 0


def validate_chunks(chunks: List[Dict], pages: List[Dict]) -> List[Dict]:
    page_text = {p["page"]: p["text"] for p in pages}
    for c in chunks:
        pt = page_text.get(c["page"], "")
        c["verbatim"] = is_verbatim(c["text"], pt)
        if not c["verbatim"]:
            c["validation_error"] = "chunk text is not a verbatim slice of the source page"
    return chunks


# ---------- orchestrator ----------
def chunk_document(llm: LLM, text: str, guidance: str = "", max_tokens: int = MAX_TOKENS_DEFAULT,
                   preview_pages: int = 0) -> Dict[str, Any]:
    """Full hybrid pipeline. If preview_pages>0, only chunk the first N pages (for preview)."""
    pages = parse_pages(text)
    if preview_pages and preview_pages < len(pages):
        pages = pages[:preview_pages]

    profile = profile_document(llm, pages, guidance)
    cands = candidate_chunks(pages, max_tokens)
    decisions = critic(llm, cands, guidance)
    merged = apply_decisions(cands, decisions)

    for c in merged:
        try:
            enrich(llm, c)
        except Exception:
            c["metadata"] = {}

    validate_chunks(merged, pages)

    accepted = [c for c in merged if c.get("verbatim", True)]
    rejected = [c for c in merged if not c.get("verbatim", True)]

    return {
        "profile": profile,
        "pages": [{"page": p["page"], "chars": len(p["text"])} for p in pages],
        "chunks": accepted,
        "rejected": rejected,
        "stats": {"candidates": len(cands), "accepted": len(accepted), "rejected": len(rejected)}
    }
