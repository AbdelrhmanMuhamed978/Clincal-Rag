"""Extended Colab server: original RAG (/retrieve, /generate) + hybrid chunker endpoints.

Drop-in replacement for colab_server.py. Adds:
  POST /chunk/profile   {text, guidance}            -> profile + page count
  POST /chunk/preview   {text, guidance, pages}      -> chunk first N pages (preview)
  POST /chunk/run       {text, guidance, max_tokens} -> chunk whole document
  GET  /health
"""
import asyncio, sys, os, traceback
sys.path.insert(0, os.path.dirname(__file__))

from fastapi import Body, UploadFile, File

import nest_asyncio
nest_asyncio.apply()

import colab_server as base
app = base.app          # same FastAPI app: /retrieve, /generate, /health
engine = base.engine
tokenizer = base.tokenizer


async def _llm_async(prompt: str) -> str:
    """Async LLM call via vLLM engine — safe inside FastAPI async endpoints."""
    import uuid
    from vllm.sampling_params import SamplingParams
    prompt_full = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    sp = SamplingParams(max_tokens=400, temperature=0.0, top_p=0.95, repetition_penalty=1.0)
    final = None
    async for out in engine.generate(prompt_full, sp, str(uuid.uuid4())):
        final = out
    return (final.outputs[0].text if final else "").strip()


def _llm_sync(prompt: str) -> str:
    """Sync wrapper: run async LLM on current event loop (nest_asyncio allows nesting)."""
    loop = asyncio.get_event_loop()
    return loop.run_until_complete(_llm_async(prompt))


# ---- chunker endpoints ----
from chunker import chunk_document, parse_pages, profile_document


@app.post("/chunk/profile")
async def chunk_profile(payload: dict = Body(...)):
    pages = parse_pages(payload.get("text", ""))
    prof = profile_document(_llm_sync, pages, payload.get("guidance", ""))
    return {"pages": len(pages), "profile": prof}


@app.post("/chunk/preview")
async def chunk_preview(payload: dict = Body(...)):
    res = chunk_document(_llm_sync, payload.get("text", ""), payload.get("guidance", ""),
                         max_tokens=payload.get("max_tokens", 400),
                         preview_pages=payload.get("pages", 3))
    return res


@app.post("/chunk/run")
async def chunk_run(payload: dict = Body(...)):
    res = chunk_document(_llm_sync, payload.get("text", ""), payload.get("guidance", ""),
                         max_tokens=payload.get("max_tokens", 400))
    return res


print("✅ Extended Colab server loaded (RAG + hybrid chunker)")


# ---- PDF parse endpoint ----
@app.post("/parse-pdf")
async def parse_pdf(file: UploadFile = File(...)):
    """Extract text from a PDF using PyMuPDF, with '--- Page N ---' markers."""
    try:
        import fitz  # PyMuPDF
        contents = await file.read()
        doc = fitz.open(stream=contents, filetype="pdf")
        pages = []
        for i, page in enumerate(doc):
            text = page.get_text().strip()
            if text:
                pages.append(f"--- Page {i + 1} ---\n{text}")
        doc.close()
        full_text = "\n\n".join(pages)
        return {"text": full_text, "pageCount": len(doc) if doc else 0}
    except Exception as e:
        traceback.print_exc()
        return {"text": "", "pageCount": 0, "error": str(e)}
