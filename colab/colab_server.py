"""Clinical RAG model server (port 8000). RAG + hybrid chunker + PDF parse."""
import asyncio, collections, math, re, threading, time, traceback, uuid, os, tempfile
from typing import Optional
import nest_asyncio, uvicorn
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from pymongo import MongoClient
from transformers import AutoTokenizer

from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.async_llm_engine import AsyncLLMEngine
from vllm.sampling_params import SamplingParams

nest_asyncio.apply()
app = FastAPI()

class RequestModel(BaseModel):
    prompt: str
    mongodb_uri: Optional[str] = None
    max_new_tokens: int = 750
    repetition_penalty: float = 1.0
    temperature: float = 0.1
    top_k: int = 6

# ---- 1. vLLM first ----
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
print(f"⏳ Loading {MODEL} via vLLM ..")
tokenizer = AutoTokenizer.from_pretrained(MODEL)
engine_args = AsyncEngineArgs(
    model=MODEL, tensor_parallel_size=1, gpu_memory_utilization=0.70,
    max_model_len=8192, max_num_seqs=8, dtype="half", enforce_eager=True,
    trust_remote_code=True,
)
engine = AsyncLLMEngine.from_engine_args(engine_args)

# ---- 2. Embedder + reranker ----
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print(f"⏳ Loading embedder + reranker on {DEV}...")
embedder = SentenceTransformer("pritamdeka/S-PubMedBert-MS-MARCO", device=DEV)
embedder.half()
reranker = CrossEncoder("BAAI/bge-reranker-large", device=DEV, max_length=512,
                        model_kwargs={"torch_dtype": torch.float16})

_clients = {}
_retrieve_lock = threading.Lock()
MIN_RERANK = 0.30
CANDIDATES = 30
FINAL_MAX = 8

FILLER = re.compile(r"\b(guide\s?lines?|guidelines?|recommendations?\s+for|what\s+(is|are)|tell me about|please)\b", re.I)

def clean_query(q):
    q = FILLER.sub(" ", q, flags=re.I)
    return re.sub(r"\s+", " ", q).strip(" ?.,")

def collection(uri):
    if uri not in _clients:
        _clients[uri] = MongoClient(uri, serverSelectionTimeoutMS=15000)
    return _clients[uri]["Rag_Db"]["Guidlines_Embbdding"]

@app.post("/retrieve")
def retrieve(req: RequestModel):
    uri = req.mongodb_uri
    if not uri:
        return {"context": "ERROR: No MongoDB URI provided"}
    query = clean_query(req.prompt) or req.prompt
    try:
        coll = collection(uri)
        with _retrieve_lock:
            q_vec = embedder.encode([query], normalize_embeddings=True)[0].tolist()
            vec = list(coll.aggregate([{"$vectorSearch": {
                "index": "vector_index", "path": "embedding", "queryVector": q_vec,
                "numCandidates": 200, "limit": 40}}]))
            txt = list(coll.aggregate([
                {"$search": {"index": "text_index", "compound": {"must": [
                    {"text": {"query": query, "path": ["text", "section", "title"]}}]}}},
                {"$limit": 40}]))
            scores, docs = collections.defaultdict(float), {}
            for lst in (vec, txt):
                for r, d in enumerate(lst):
                    scores[d["chunk_id"]] += 1.0 / (60 + r + 1)
                    docs.setdefault(d["chunk_id"], d)
            ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:CANDIDATES]
            merged = [docs[i] for i, _ in ranked]
            if not merged:
                return {"context": "NOT_FOUND", "chunks": []}
            pairs = [(query, (c.get("section", "") + "\n" + c["text"])[:2000]) for c in merged]
            r_scores = reranker.predict(pairs, batch_size=8)
        if min(r_scores) < 0 or max(r_scores) > 1:
            r_scores = [1 / (1 + math.exp(-float(x))) for x in r_scores]
        for c, s in zip(merged, r_scores):
            c["rerank_score"] = float(s)
        k = max(1, min(req.top_k, FINAL_MAX))
        top = [c for c in sorted(merged, key=lambda x: x["rerank_score"], reverse=True)[:k]
               if c["rerank_score"] >= MIN_RERANK]
        if not top:
            return {"context": "NOT_FOUND", "chunks": []}
        parts, chunks = [], []
        for i, c in enumerate(top, 1):
            status = "DRAFT" if c.get("status") == "draft" else "FINAL"
            section = c.get("section", "General")
            strength = f" | {c['strength']}" if c.get("strength") else ""
            parts.append(f"[S{i}] {c.get('society','')} {c.get('year','')} ({status}) | {section} | p.{c.get('page','')}{strength}\n{c['text']}\n")
            chunks.append({"chunk_id": c.get("chunk_id"), "society": c.get("society",""),
                           "year": c.get("year",""), "status": c.get("status",""),
                           "section": section, "page": c.get("page",""),
                           "strength": c.get("strength",""), "text": c["text"],
                           "rerank_score": round(c["rerank_score"], 4)})
        return {"context": "\n".join(parts), "chunks": chunks}
    except Exception as e:
        traceback.print_exc()
        return {"context": f"ERROR: {e}", "chunks": []}

@app.post("/generate")
async def generate_text(req: RequestModel):
    try:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": req.prompt}], tokenize=False, add_generation_prompt=True)
        n_prompt = len(tokenizer(prompt).input_ids)
        budget = 8192 - n_prompt - 16
        if budget < 64:
            return {"response": f"PROMPT_TOO_LONG: {n_prompt} tokens"}
        sampling_params = SamplingParams(
            max_tokens=max(32, min(req.max_new_tokens, 1500, budget)),
            temperature=req.temperature, top_p=0.95,
            repetition_penalty=req.repetition_penalty,
        )
        final_output = None
        async for out in engine.generate(prompt, sampling_params, str(uuid.uuid4())):
            final_output = out
        return {"response": final_output.outputs[0].text.strip()}
    except Exception:
        err = traceback.format_exc()
        print("GENERATION ERROR:\n" + err)
        return {"response": f"COLAB SERVER ERROR:\n{err}"}

@app.get("/health")
def health():
    return {"ok": True, "model": MODEL, "device": DEV, "engine": "vLLM"}

# ---------- PDF parse ----------
@app.post("/parse-pdf")
async def parse_pdf(file: UploadFile = File(...)):
    try:
        import fitz  # PyMuPDF
        contents = await file.read()
        if not contents:
            return {"text": "", "pageCount": 0, "error": "empty file received"}
        # Save to temp file (more reliable than stream)
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
        tmp.write(contents)
        tmp.close()
        try:
            doc = fitz.open(tmp.name)
            page_count = len(doc)
            pages = []
            for i, page in enumerate(doc):
                text = page.get_text().strip()
                if text:
                    pages.append(f"--- Page {i + 1} ---\n{text}")
            doc.close()
            return {"text": "\n\n".join(pages), "pageCount": page_count}
        finally:
            os.unlink(tmp.name)
    except Exception as e:
        return {"text": "", "pageCount": 0, "error": str(e)}

# ---------- Hybrid chunker ----------
import json
PAGE_MARKER = re.compile(r"(?m)^\s*---\s*Page\s+(\d+)\s*---\s*$")
HEADING_RE = re.compile(r"(?m)^(#{1,6}\s+.+|[A-Z][A-Za-z ,\-]{3,60}:?\s*)$")
MAX_TOKENS_DEFAULT = 400
WORDS_PER_TOKEN = 0.75

def _tok(s): return int(len(s.split()) / WORDS_PER_TOKEN)
def _sentences(t): return [s.strip() for s in re.split(r"(?<=[.!?])\s+", t) if s.strip()]

def parse_pages(text):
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

def split_page(text, max_tokens=MAX_TOKENS_DEFAULT):
    lines = text.splitlines()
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

PROFILE_PROMPT = """You are profiling a clinical document to choose a chunking strategy.
Document sample:
{sample}
User guidance: {guidance}
Reply ONLY JSON: {{"kind":"guideline|protocol|paper|other",
  "structure":"headings|numbered_recommendations|free_text|mixed",
  "strategy":"split by recommendation grade; keep tables intact",
  "notes":"one sentence"}}"""

CRITIC_PROMPT = """You are a chunk critic. User guidance: {guidance}
Decide: KEEP, MERGE_WITH_PREVIOUS, or SPLIT.
Rules: chunk text stays verbatim; self-contained one topic; don't split tables or recommendation from strength.
Candidates:
{candidates}
Reply ONLY JSON: {{"decisions":[{{"i":0,"action":"KEEP|MERGE_WITH_PREVIOUS|SPLIT","note":"..."}}]}}"""

ENRICH_PROMPT = """Extract metadata for this clinical chunk:
{text}
Reply ONLY JSON: {{"section_path":"...", "strength":"strong|weak|conditional|none",
  "population":"...", "status":"FINAL|DRAFT|unknown", "topic":"..."}}"""

def is_verbatim(chunk_text, page_text):
    def norm(s): return re.sub(r"\s+", " ", s).strip()
    ct, pt = norm(chunk_text), norm(page_text)
    return ct in pt and len(ct) > 0

def profile_document(llm, pages, guidance=""):
    sample = " ".join(p["text"] for p in pages[:3])[:6000]
    raw = llm(PROFILE_PROMPT.format(sample=sample, guidance=guidance or "(none)"))
    try:
        return json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    except Exception:
        return {"kind": "other", "structure": "mixed", "strategy": "split by headings then sentences", "notes": "default"}

def critic(llm, chunks, guidance="", batch_size=12):
    decisions = []
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        cand_text = "\n".join(f"[{i}] {c['text'][:500]}" for i, c in enumerate(batch))
        raw = llm(CRITIC_PROMPT.format(guidance=guidance or "(none)", candidates=cand_text))
        try:
            d = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])["decisions"]
        except Exception:
            d = [{"i": i, "action": "KEEP", "note": "parse failed"} for i in range(len(batch))]
        for dd in d:
            idx = dd.get("i", 0)
            if 0 <= idx < len(batch):
                decisions.append({"global": start + idx, "action": dd.get("action", "KEEP"), "note": dd.get("note", "")})
    decided = {d["global"] for d in decisions}
    for i in range(len(chunks)):
        if i not in decided:
            decisions.append({"global": i, "action": "KEEP", "note": ""})
    return decisions

def enrich(llm, chunk):
    raw = llm(ENRICH_PROMPT.format(text=chunk["text"][:1500]))
    try:
        chunk["metadata"] = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    except Exception:
        chunk["metadata"] = {}
    return chunk

def validate_chunks(chunks, pages):
    page_text = {p["page"]: p["text"] for p in pages}
    for c in chunks:
        pt = page_text.get(c["page"], "")
        c["verbatim"] = is_verbatim(c["text"], pt)
    return chunks

def _llm_async(prompt):
    import uuid as _uuid
    prompt_full = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    sp = SamplingParams(max_tokens=400, temperature=0.0, top_p=0.95, repetition_penalty=1.0)
    final = None
    async for out in engine.generate(prompt_full, sp, str(_uuid.uuid4())):
        final = out
    return (final.outputs[0].text if final else "").strip()

def _llm_sync(prompt):
    loop = asyncio.get_event_loop()
    return loop.run_until_complete(_llm_async(prompt))

@app.post("/chunk/profile")
async def chunk_profile(payload: dict = None):
    if payload is None:
        payload = {}
    pages = parse_pages(payload.get("text", ""))
    prof = profile_document(_llm_sync, pages, payload.get("guidance", ""))
    return {"pages": len(pages), "profile": prof}

@app.post("/chunk/preview")
async def chunk_preview(payload: dict = None):
    if payload is None:
        payload = {}
    pages = parse_pages(payload.get("text", ""))
    pages = pages[:payload.get("pages", 3)]
    cands = []
    for p in pages:
        for i, t in enumerate(split_page(p["text"])):
            cands.append({"page": p["page"], "text": t, "index": i})
    decisions = critic(_llm_sync, cands, payload.get("guidance", ""))
    by_i = {d["global"]: d for d in decisions}
    out = []
    for i, c in enumerate(cands):
        d = by_i.get(i, {"action": "KEEP"})
        if d.get("action") == "MERGE_WITH_PREVIOUS" and out:
            out[-1]["text"] = out[-1]["text"] + "\n\n" + c["text"]
        else:
            nc = dict(c); nc["critic_action"] = d.get("action", "KEEP"); out.append(nc)
    merged = out
    for c in merged:
        enrich(_llm_sync, c)
    validate_chunks(merged, pages)
    accepted = [c for c in merged if c.get("verbatim", True)]
    return {
        "stats": {"candidates": len(cands), "accepted": len(accepted)},
        "chunks": accepted,
        "pages": [{"page": p["page"], "chars": len(p["text"])} for p in pages]
    }

@app.post("/chunk/run")
async def chunk_run(payload: dict = None):
    if payload is None:
        payload = {}
    return await chunk_preview(payload)

def _serve():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(uvicorn.Server(uvicorn.Config(
        app, host="127.0.0.1", port=8000, log_level="error", loop="asyncio")).serve())

threading.Thread(target=_serve, daemon=True).start()
time.sleep(3)
print("✅ Colab server running on 127.0.0.1:8000 (RAG + chunker + PDF parse)")
