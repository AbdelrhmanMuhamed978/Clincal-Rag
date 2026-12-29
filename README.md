# Clinical RAG Platform v2

> **Research prototype. Not validated. Do not use with patient data or for clinical decisions.**

A local-first, configurable clinical guideline assistant. The intended design is
**code-verified citations**. Phase 1A closed the structural bypasses the Phase
0.6 audit found and Phase 2 closed the verifier accuracy gaps (P0-2 support/atom
checks, P0-3 scope/negation/conditions, P0-6 strength scale), but clinical
accuracy is still not validated, so do not assume every displayed statement is
clinically correct yet (see [Known gaps](#known-gaps)).

The LLM plans and drafts. Deterministic Python is the only admission path: it
checks each recommendation against a verbatim quote from a retrieved source
before it is shown. Fallback and composer text now go through the same checks;
unsupported statements are rejected and problems with no verified answer are
reported as **not covered**. Passing the gate is still not proof of clinical
correctness.

> **Current running configuration (Dec 2026):**
> - **Retrieval:** Finalist 2 — `qwen3_embedding_0_6b` (Qwen3-Embedding-0.6B, **1024-d**) +
>   weighted RRF (`w=0.6, k=20`), hybrid search on (`chunks_vector` + `chunks_search`).
>   **Reranker is currently OFF** (`RERANKER_ENABLED=false`): the bge reranker call and
>   its 3-zone top-5 gate (`<0.15` reject, `0.15–0.80` gray, `≥0.80` pass) are skipped
>   and retrieval keeps the RRF order. Set `RERANKER_ENABLED=true` to re-enable the
>   reranker + gate. (Speed mode — Quick/Moderate/Thinker — has been removed.)
> - **Local GPU inference:** `services/inference/server.py` — embedder + reranker only
>   (CUDA, `USE_VLLM=false`, no local LLM). Runs in the optional GPU Docker container
>   (`infra/docker-compose.gpu.yml`, port 8100) or host-native on `127.0.0.1:8100`.
> - **LLM generation:** External OpenAI-compatible provider pointed at Groq
>   (`https://api.groq.com/openai/v1`); models are discovered live from `/v1/models`
>   and saved per workspace (`openai/gpt-oss-120b` in the main workspaces).
> - **Chunking:** 100% deterministic, method chosen manually after parsing:
>   `structure_v3` (default; target 220, max 500 tokens, `basic` context header,
>   parent expansion off, optional page-by-page toggle), plus `whole_page`,
>   `related_pages` and `tokenizer` (all table/figure aware). Parsing extracts
>   pages + LLM profile only — it does **not** auto-chunk. LLM only proposes
>   document metadata/scope/excluded pages/grade labels — never chunk boundaries
>   or text.
> - **Semantic enrichment:** optional async LLM summary job, **off by default**
>   (`CHUNK_SEMANTIC_ENABLED=false`); running jobs can be canceled from the
>   Documents page.
> - **Safety note:** the live local `.env` currently runs with
>   `VERIFIER_ENABLED=false` (research mode — deterministic quote verifier bypassed).
>   Set `VERIFIER_ENABLED=true` for real clinical use; see [Safety model](#safety-model).
> - **Drug knowledge (optional, separate DB):** `DRUG_KB_ENABLED=true` enables the
>   drug plane over `clinical_drugs` (entities, monographs/sections, DDI table,
>   5MCC checklists, calculators, local EG products, unreviewed seed dose rules).
>   Dual-plane retrieval adds typed drug evidence with `llmCalls: 0`; drug
>   evidence is always labelled as not guideline evidence. Deterministic
>   treatment-plan drafts (`POST .../treatment-plans`, always
>   `draft_requires_review`) and pharmacist dose-rule review (`.../drug-dose-rules`)
>   are exposed in the UI **Drugs** page. `/mcp` exposes 10 read-only tools with
>   JWT auth. `DRUG_KB_ALLOW_EXTERNAL_LLM=false` keeps proprietary text local.
>   See [`docs/DRUG_DB_PHASE0_PHASE1_REPORT.md`](docs/DRUG_DB_PHASE0_PHASE1_REPORT.md).
> - `.env.example` is kept in sync with the live configuration: every used variable
>   has a plain-English comment with its current value and code fallback.

---

## Stack

| Layer | Technology |
|---|---|
| Frontend | React 19, Vite, TypeScript, React Router 7, TanStack Query, Tailwind CSS 4, Radix/shadcn-style components |
| Backend | Python 3.12, FastAPI, Pydantic v2, PyMongo async |
| Database | MongoDB Atlas Local (dev) / Atlas or self-managed MongoDB + `mongot` (prod) |
| Jobs | ARQ + Redis (`parse`, `profile`, `chunk`, `chunk_qa`, `semantic` optional, `index`, `analyze`; jobs can be canceled) |
| PDF | PyMuPDF (parsing + deterministic repair + table/figure extraction) |
| Chunking | Deterministic methods selected after parsing: `structure_v3` (`rec`/`child`/`table`/`parent`), `whole_page`, `related_pages`, `tokenizer`; real embedder tokenizer sizing; table/figure aware |
| Auth | Backend JWT: Argon2id + rotating refresh cookie |
| Inference | Local/Colab inference server (`/embed`, `/rerank`, optional `/generate`); External OpenAI-compatible LLM (e.g. Groq) for generation, models discovered live from `/v1/models` |
| Tests | pytest, ruff, mypy, TypeScript, Vitest, Vite build |

---

## Architecture

```text
React SPA (apps/web)
  -> FastAPI (services/api)
       -> MongoDB clinical_rag
            users, workspaces, documents, document_pages, chunks + embeddings,
            configs, rules, tests, runs, jobs, audit_events
            chunks_vector ($vectorSearch, 1024-d) + chunks_search ($search)
       -> ARQ worker + Redis
            parse -> profile -> [user picks chunking method] -> chunk -> (semantic optional/off) -> index -> analyze
       -> Inference server (services/inference/server.py; GPU container via infra/docker-compose.gpu.yml, port 8100)
            /embed  (Qwen3-Embedding-0.6B, 1024-d)
            /rerank (bge-reranker-large, sigmoid scores)
            /health, /unload, optional /generate (only when USE_VLLM=true)
       -> External LLM provider (OpenAI-compatible; live: Groq)
            /chat/completions + live /models discovery (per-workspace model)
```

The inference server is a **stateless model server**. It has no MongoDB, no PDF parsing, no chunking and no business logic. If it is down, auth, uploads, review and browsing still work; only embedding, indexing and Ask degrade. If the LLM provider is down, retrieval and review still work; only generation degrades.

---

## Quick start

**What you need:** Docker Desktop (WSL2 backend), an API key for an OpenAI-compatible LLM provider (e.g. Groq), and — for local embeddings/reranking — an NVIDIA GPU. No GPU? Start the base stack and point it at a remote/Colab inference tunnel (see [Inference server options](#inference-server-options)).

### 1. Create `.env`

```powershell
Copy-Item .env.example .env
```

Set only the secrets:

- `JWT_SECRET` — random 48+ chars: `python -c "import secrets; print(secrets.token_urlsafe(48))"`
- `EXTERNAL_LLM_API_KEY` — your provider key
- `LOCAL_INFERENCE_TOKEN` — any random shared token (the same generator works)

Everything else in `.env.example` already matches the Finalist 2 setup (Qwen3-Embedding-0.6B 1024-d + bge-reranker-large, `RETRIEVAL_MODE=finalist2`, `VERIFIER_ENABLED=false` research mode), and every variable is documented there with its default.

### 2. Start the stack

**With an NVIDIA GPU** — the embedder + reranker run in one Docker container on the GPU; every other container stays CPU:

```powershell
docker compose --env-file .env -f infra/docker-compose.yml -f infra/docker-compose.gpu.yml up -d --build
```

**Without an NVIDIA GPU** — base stack only (no GPU container):

```powershell
docker compose --env-file .env -f infra/docker-compose.yml up -d --build
```

Then run an inference server on port 8100 (host-native CPU/CUDA server or a Colab tunnel — see [Inference server options](#inference-server-options)).

First start pulls images; the GPU path also downloads the embedding + reranker weights into the `model_cache` Docker volume (or set `HF_CACHE_DIR=<host cache path>` in `.env` to reuse an existing Hugging Face cache). The one-shot `bootstrap` service creates MongoDB indexes automatically; if `mongot` was not ready yet, run it again:

```powershell
docker compose --env-file .env -f infra/docker-compose.yml run --rm bootstrap
```

| URL | What |
|---|---|
| http://localhost:5173 | App (React) |
| http://localhost:8000/docs | API docs |
| http://localhost:8000/health | API health |
| http://localhost:8025 | Mailpit (verification/reset emails) |
| http://127.0.0.1:8100 | Embedder + reranker (GPU container or host server) |

### 3. Sign in and use it

Open http://localhost:5173 → **Create account** (local dev auto-verifies email). Then:

1. Workspace → **Settings** → provider **External** → **Refresh models** → pick a model (e.g. `openai/gpt-oss-120b`) → Save.
2. **Documents** → upload a PDF → **Parse document** (extracts pages + LLM profile, no auto-chunk) → **Choose chunking method** → pick `structure_v3` / `whole_page` / `related_pages` / `tokenizer` → **Chunk document** → **Review chunks** → accept → **Index accepted chunks**.
3. **Consultant** → ask a question or paste a case. Set **Max queries** (1–20, default 4) to cap how many search queries the LLM may write per problem; the LLM itself decides how many it needs (1..max). For a case, confirm the structured case snapshot first. Then **Generate plan** → **Validate search plan**: edit, remove or add the LLM's sub-queries per problem, click **Approve & retrieve chunks** to see the chunks retrieved for each sub-query (no LLM call yet), then **Continue to LLM answer**. Retrieval and drafting use exactly the approved queries (`plan_source=doctor_approved`; no second planning LLM call).

### Stop

```powershell
docker compose --env-file .env -f infra/docker-compose.yml -f infra/docker-compose.gpu.yml down
```

Add `-v` to also wipe MongoDB, Redis, uploads and the model cache. If you started without the GPU overlay, omit `-f infra/docker-compose.gpu.yml`.

> The live research `.env` runs `VERIFIER_ENABLED=false` (deterministic quote verifier bypassed). Set `VERIFIER_ENABLED=true` and restart `api` + `worker` for real clinical use; see [Safety model](#safety-model).

---

## Inference server options

The API always reaches the inference server through `COLAB_BASE_URL` + `COLAB_TOKEN`. Inside Docker Compose, `COLAB_BASE_URL` comes from `COLAB_DOCKER_BASE_URL` and `COLAB_TOKEN` from `LOCAL_INFERENCE_TOKEN`. Three ways to run it:

### A. Docker GPU container (recommended)

`infra/docker-compose.gpu.yml` is an optional overlay that adds one `inference` service — **embedder + reranker only** (`USE_VLLM=false`, no vLLM, no LLM) — with `gpus: all`, and automatically points `api`/`worker` at `http://inference:8000`:

```powershell
docker compose --env-file .env -f infra/docker-compose.yml -f infra/docker-compose.gpu.yml up -d --build
```

- Image: `services/inference/Dockerfile` (`pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime` + `sentence-transformers==4.1.0`, `transformers==4.57.6`), built from the repo root so it copies the canonical `embedder_profiles.py`.
- Token: the container's `INFERENCE_TOKEN` is set from `LOCAL_INFERENCE_TOKEN`, the same value `api`/`worker` send as `COLAB_TOKEN` — no extra wiring.
- Port `127.0.0.1:8100` is published for diagnostics; the healthcheck calls `GET /health` with the token.
- Models load lazily on first request (`MAX_LOADED_MODELS=2` → `qwen3_embedding_0_6b` + `bge_reranker_large` fit in 4 GB VRAM). Weights go into the `model_cache` volume unless `HF_CACHE_DIR` points at an existing cache.
- Verify from the host: `curl.exe -H "X-Inference-Token: <LOCAL_INFERENCE_TOKEN>" http://127.0.0.1:8100/health` → `"device":"cuda"`, `"use_vllm":false`.
- Do **not** run the host-native server at the same time (4 GB VRAM cannot hold two copies of the models).
- Requires an NVIDIA GPU with Docker Desktop WSL2 backend (or `nvidia-container-toolkit` on Linux).

### B. Host-native GPU server (alternative)

Run `services/inference/server.py` on the host with a CUDA Python venv and `USE_VLLM=false`, then start the base stack (without the GPU overlay) — containers reach it at `host.docker.internal:8100`:

```powershell
$env:INFERENCE_TOKEN = "<same value as LOCAL_INFERENCE_TOKEN>"
$env:USE_VLLM = "false"
$env:PORT = "8100"
$env:HF_HOME = "<your Hugging Face cache folder>"
python services\inference\server.py
```

On a 4 GB RTX 3050 Laptop GPU keep `USE_VLLM=false` so vLLM never competes with the embedder + reranker for VRAM.

### C. Colab notebook (remote GPU alternative)

Upload/clone the repo to Colab, open `services/inference/ClinicalRAG_Inference.ipynb`, set a strong `INFERENCE_TOKEN`, run the cells, then set `COLAB_DOCKER_BASE_URL=https://your-tunnel.trycloudflare.com` in `.env` (containers) or `COLAB_BASE_URL` (host-run API) with matching `LOCAL_INFERENCE_TOKEN` / `COLAB_TOKEN`.

### Endpoints

All endpoints require `X-Inference-Token`:

| Endpoint | Body | Returns |
|---|---|---|
| `GET /health` | — | `device`, `use_vllm`, `loaded_models`, `max_loaded_models`, `max_model_len`, `peak_vram_mb` |
| `POST /embed` | `{ "texts": [...], "mode": "query"|"document", "embedder_id": "qwen3_embedding_0_6b" }` | `{ vectors, dim, embedder_id, model, revision, mode, peak_vram_mb }` |
| `POST /rerank` | `{ "query": "...", "documents": [...], "reranker_id": "bge_reranker_large" }` | `{ scores, reranker_id, model, revision, score_activation, peak_vram_mb }` |
| `POST /unload` | `{ "kind": "embedder"|"reranker"|"all", "id": "..." }` | unloads models to free VRAM |
| `POST /generate` | `{ "prompt": "...", "max_new_tokens": ... }` | only with the vLLM image (`services/inference/Dockerfile.vllm`) and `USE_VLLM=true` |

- Profiles come from `services/api/app/rag/embedder_profiles.py` (embedders: `pubmedbert_msmarco` 768-d, `bge_large_en_v1_5`, `medembed_large_v0_1`, `medcpt` 768-d, `bge_m3`, `qwen3_embedding_0_6b` 1024-d, `bmretriever_410m`; rerankers: `bge_reranker_large` calibrated `0.30`, `medcpt_cross_encoder`, `bge_reranker_v2_m3`).
- Models load lazily on first request naming them; `MAX_LOADED_MODELS=2` keeps at most two resident (LRU eviction). Reranker scores are returned already activated (`sigmoid` for `bge_reranker_large`, single activation — not double sigmoid).

---

## LLM generation providers and live model discovery

Text generation is separate from retrieval: embeddings and reranking always stay on your local inference server. Three provider options exist; workspace Settings (or the Ask page) picks provider + model per workspace.

### External OpenAI-compatible provider (current live setup: Groq)

```env
LLM_PROVIDER=external
EXTERNAL_LLM_BASE_URL=https://api.groq.com/openai/v1
EXTERNAL_LLM_API_KEY=<your Groq API key>
EXTERNAL_LLM_TIMEOUT_SECONDS=420
EXTERNAL_LLM_MAX_TOKENS=4096
EXTERNAL_LLM_REASONING_EFFORT=low
EXTERNAL_LLM_DISABLE_THINKING=false
```

Restart `api` and `worker` after changing `.env`, then choose **External** and a model from **Refresh models** in workspace Settings. Notes:

- Groq rejects `chat_template_kwargs` with HTTP 400; keep `EXTERNAL_LLM_DISABLE_THINKING=false` for Groq. If a vLLM-style reasoning server needs thinking disabled (`true`), the provider automatically retries once without `chat_template_kwargs` when the server returns HTTP 400.
- Groq free tier enforces an 8K tokens/minute limit per organization. Back-to-back profile or Ask calls can hit HTTP 429 with a `try again in Xs` hint; the document profiler retries transient 429s up to 3 times honoring that hint, while Ask surfaces the 429 honestly.
- API keys never reach the browser.

### Direct Groq provider (optional)

Set `GROQ_BASE_URL=https://api.groq.com/openai/v1` and `GROQ_API_KEY=gsk_...`, restart `api`/`worker`, then choose **Groq** in Settings/Ask/assistant. In the current live setup `GROQ_API_KEY` is intentionally empty because Groq is used through the External provider above (`groqConfigured=false`).

### Local Colab LLM (optional)

Only when the inference server serves an LLM (`USE_VLLM=true`, sufficient VRAM): set `LLM_PROVIDER=colab`, `COLAB_LLM_MODEL`, `COLAB_CONTEXT_WINDOW`, `COLAB_MAX_OUTPUT`. The current host server runs with `USE_VLLM=false` (`llm_model="external"`), so `colab` generation is not available there.

### Model discovery rules

- Model lists come live from each provider's `GET /v1/models` (5-minute cache), with non-chat models (audio/TTS/guard/safety) filtered out. There is no static fallback model and no model-name env var.
- `INFERENCE_MODE=hybrid` allows External/Groq calls (live setting; prompts are PHI-redacted first when `PHI_REDACTION_ENABLED=true`). `INFERENCE_MODE=on_prem` blocks all external providers server-side and only permits local inference.

---

## Vector index from code

`chunks_vector` is created with PyMongo 4.7+:

```python
from pymongo.operations import SearchIndexModel

model = SearchIndexModel(
    name="chunks_vector",
    type="vectorSearch",
    definition={
        "fields": [
            {"type": "vector", "path": "embedding", "numDimensions": 1024, "similarity": "cosine"},
            {"type": "filter", "path": "workspaceId"},
            {"type": "filter", "path": "documentId"},
            {"type": "filter", "path": "indexStatus"},
            {"type": "filter", "path": "guidelineStatus"},
            {"type": "filter", "path": "society"},
            {"type": "filter", "path": "year"},
        ]
    },
)
chunks.create_search_index(model=model)
```

`create_index()` creates ordinary B-tree indexes only. Search/Vector indexes require `create_search_index` (or the Atlas Admin API / Atlas CLI / `mongosh`).

Bootstrap:

```powershell
docker compose -f infra/docker-compose.yml --env-file .env run --rm bootstrap
```

or:

```powershell
docker compose -f infra/docker-compose.yml --env-file .env exec api python -m app.bootstrap.indexes
```

Index building is asynchronous; the bootstrap waits until it is queryable. `numDimensions` must equal `EMBEDDING_DIM`, which must match the active `EMBEDDING_PROFILE` (`768` for `pubmedbert_msmarco`/`medcpt`, `1024` for `qwen3_embedding_0_6b`, `bge_large_en_v1_5`, `medembed_large_v0_1`, `bge_m3`, `bmretriever_410m`). The live index uses **1024** with `qwen3_embedding_0_6b`. If you change the embedding profile or dimension, update `EMBEDDING_PROFILE`, `EMBEDDING_MODEL` and `EMBEDDING_DIM`, recreate the vector index (`AUTO_CREATE_VECTOR_INDEX=true` / `app.db.indexes` handles dimension changes), and re-index all accepted chunks.

---

## How parsing and chunking work (technical)

This section describes what happens in code between uploading a PDF and having searchable vector chunks. Everything here is deterministic Python (PyMuPDF, regexes, tokenizer counts, typography heuristics). The LLM is used only for **document profiling** (metadata, scope, excluded pages, grade-system hint) and optionally for **post-chunk semantic summaries** (off by default). Paths below are relative to `services/api/app/`.

### Pipeline overview

```text
Upload PDF (POST /workspaces/{ws}/documents)
  -> ARQ parse_document_task
       1. parse_document()                         services/documents.py
          - PyMuPDF page extraction + pdf_repair (glyphs, ligatures, hyphenation, columns)
          - page.find_tables() + repair_rows(); page_figures() image coverage
          - store pages in document_pages (text, blocks/lines/styles, tables, figures, size)
       2. document_profile.profile_document()      services/document_profile.py
          - LLM proposes metadata/scope/excludePages/gradeSystem hint only (429 retry; deterministic fallback)
          - chunking plan fields are fixed deterministic defaults (structure_v3)
       3. chunking.chunk_document()                services/chunking.py
          -> chunker.chunk_pages() -> chunk_units.build_units()    rag/chunker.py, rag/chunk_units.py
          -> evidence_eligibility.annotate_units()                 rag/evidence_eligibility.py
          -> contextHeader + embeddingText + contentHash + carry-forward
          -> replace chunks in MongoDB, document status = review
       4. (optional, off by default) semantic_chunk_task via CHUNK_SEMANTIC_ENABLED=true
  -> Review / accept chunks (pending -> accepted)
  -> ARQ index_document_task -> indexing.index_document()   services/indexing.py
       - accepted, non-parent, evidence-eligible chunks only
       - /embed (Qwen3-Embedding-0.6B, mode=document, 1024-d) -> chunks_vector
  -> Ask: Finalist 2 retrieve (+ bge rerank + 3-zone gate when RERANKER_ENABLED=true) -> LLM draft -> verify
```

### 1. Parsing (`services/documents.py: parse_document` + `rag/pdf_repair.py`)

1. **Open and walk pages.** Uploaded bytes are opened with PyMuPDF (`pymupdf.open(stream=data, filetype="pdf")`). Pages are read one by one with `pdf.load_page(index)`.
2. **Document vocabulary.** `pdf_repair.document_vocabulary(pdf)` collects all lowercase words (≥2 letters) across the PDF so hyphenation repair can tell compounds (`extended-spectrum`) from words broken across lines (`infec-\ntion`).
3. **Span-level extraction (not plain `get_text("text")`).** `pdf_repair.page_content(page, vocab)` walks `page.get_text("dict")["blocks"]` → lines → spans, because the font name is required for glyph repair and heading detection:
   - **Symbol-font glyph repair** (`fix_span`, `SYMBOL_GLYPHS`): custom math fonts whose character codes do not match Unicode are mapped back to the rendered glyph — e.g. `MathTechnicalP01` `!`→`<`, `1`→`>`, `MathTechnicalP03` `p`→`(`, `MathTechnicalP12` `b`→`β`, `Universal-GreekwithMathPi` `\x01`→`≥`, `\x02`→`≤`, `\x03`→`–`, `LucidaMath-Symbol` `∼`→`~`.
   - **Typography repair** (`repair_text`): ligatures (`ﬀ ﬁ ﬂ ﬃ ﬄ ﬅ ﬆ` → `ff fi fl ffi ffl ft st`), NBSP/thin/narrow spaces → normal space, soft hyphen removed.
   - **Line-break hyphenation** (`_BREAK_HYPHEN` + `_join_break`): keeps the hyphen when the left token is an ALL-CAPS abbreviation (≥2 chars), a known compound prefix (`anti`, `non`, `post`, `pre`, `well`, `high`, `low`, …), the right side ends with a common word suffix (`-tion`, `-ing`, `-ly`, `-ed`, …), or the left token (≥4 chars) is itself in the document vocabulary; otherwise joins the word (`infec-\ntion` → `infection`). Remaining `-\n` before letters/digits becomes `-`. The repair never paraphrases — it only rewrites extraction noise.
   - **Line metadata kept** for every line: `text`, `bbox`, `size` (max span font size), `bold` (flag bit 16 or "bold" in font name), `font`.
   - **Two-column layout**: `_detect_column_layout(blocks, page_width)` checks block centers against the page midpoint (`< mid-20` left, `> mid+20` right). `two-column` (≥2 blocks each side) triggers `_sort_blocks_by_columns` — left column top-to-bottom, then right column top-to-bottom — and page text is rebuilt in that reading order.
4. **Tables.** For pages with text, `page.find_tables().tables` extracts tables; rows go through `pdf_repair.repair_rows(rows, vocab)` (same text repair plus `!(?=\d)` → `<` for table cells where font name is lost). Stored per table: `bbox`, `rows` (max 250), `rowCount`, `colCount`. A table extraction error is logged (`table_extraction_failed`) and never fails the parse.
5. **Figures.** `pdf_repair.page_figures(page)` uses `page.get_image_info()` to store `{imageCount, imageAreaRatio, largeImage}`; `largeImage` is true when one image or all images together cover ≥8% of the page area (used later for the `figureAdjacent` chunk flag).
6. **Persist pages.** Non-empty pages are written to `document_pages` (`content.replace_pages`) with `page`, `text`, `blocks` (lines + styles), `tables`, `figures`, `width`, `height`. Pages with no extractable text are skipped; if no page has text the job fails with `No selectable text was found in the PDF` (there is no OCR stage; empty pages are reported in profile `risks` as "OCR may be required").
7. **Then, in the same ARQ parse job**, document profiling runs (unless a saved `manual` plan exists) and `chunking.chunk_document` stores chunks; the document status ends at `review`.

### 2. Document profiling — the only LLM step at ingestion (`services/document_profile.py`)

- `_metadata(pages)` deterministically derives title candidates, TOC, empty pages, page count, layout hint and `hasTables`.
- `_sample_pages(pdf, metadata)` selects up to 6 pages: pages 1–2 as a 4,000-char title block, plus up to 4 spread pages (TOC pages and 25%/50%/75% positions, 900 chars each).
- The LLM prompt (`PROFILE_PROMPT`) asks for strict JSON with: suggested `title`/`society`/`year`, `documentScope`, `excludePages`, `gradeSystem` hint, `layout`, `hasTables`, `confidence`, `risks`. It **cannot** set chunk boundaries, sizes or the chunking method: `_coerce_plan` always returns deterministic defaults (`chunkerStrategy=structure_v3`, `targetTokens=220`, `maxTokens=500`, `embeddingHeaderContent=basic`, `parentExpansion=false`); only the manual profile/chunking-plan endpoints pass `chunkerStrategy` / `pageByPage`.
- Guardrails: placeholder/filename titles are rejected; titles capped at 500 chars; custom grade labels are preserved (`_clean_grade_system`, e.g. `IDSA (I/II)`); LLM-suggested `excludePages` pass `chunking.guard_exclude_pages` — a page with ≥2 recommendation matches is **not** excluded unless the plan is `manual` (human decision).
- Resilience: transient HTTP 429 rate limits retry up to 3 times honouring `retry-after` / `try again in Xs`; non-429 errors fall back immediately. If an earlier `llm` plan exists it is retained with `profileStale=true`; otherwise the document gets a deterministic fallback plan (`planSource="fallback"`, `planError` recorded, non-blocking — chunking still runs).

### 3. Chunking — deterministic methods (`services/chunking.py` + `rag/chunker.py` + `rag/chunk_units.py` + `rag/page_chunkers.py`)

**Workflow:** parsing (`parse_document`) extracts pages and runs the LLM profile, then stops with document status `parsed` — it does **not** chunk. The user picks the chunking method on *Profile & chunking* (or `PATCH .../profile` with `chunkerStrategy`) and clicks **Chunk document** (`POST .../chunk`), which runs `chunk_only` → `chunking.chunk_document`.

`chunking.chunk_document` applies plan defaults from settings (`chunkerStrategy=structure_v3`, `targetTokens=220`, `embeddingHeaderContent=basic`, `boilerplateBandRatio=0.12`, `boilerplateMinPages=3`, `boilerplatePageRatio=0.30`), clamps `maxTokens` to `100..500`, guards `excludePages`, then calls `chunker.chunk_pages(...)`, which dispatches by `chunkerStrategy`: `structure_v3` → `chunk_units.build_units(...)`; `whole_page` / `related_pages` / `tokenizer` → `page_chunkers.build_units(...)`. All four are tokenizer-sized against the embedder limit, produce `chunkerVersion="3"` units (`child` text / `table` units, no parent units for the page chunkers), and are annotated by the evidence-eligibility classifier. Chunk `metadata.planStrategy` records the method.

**Token sizing uses the real embedder tokenizer** (`rag/embed_tokens.py`): `get_token_counter(settings.embedding_model)` loads the model tokenizer (`transformers` — tokenizer only, no torch — is installed in the API image) and reads `max_seq_length` from `sentence_bert_config.json`, else `tokenizer.model_max_length` (accepted up to 131072; Qwen3 reports 131072), else the conservative `ceil(chars / 3)` estimate with 350 assumed. `chunking.chunk_document` caps the effective limit at the active embedder profile's declared `document_max_seq_length` (Qwen3 `qwen3_embedding_0_6b`: **32768**, dim 1024), which is also what the inference server sets as `model.max_seq_length`. Each unit's text budget is `embedder_limit − header reserve` (reserve = token count of the chunk's computed `contextHeader`; +24 tokens for `structured` headers), so header + chunk text never exceeds the embedder limit and is never silently truncated at embed time. The API/worker containers share the Hugging Face cache with the inference container (`HF_CACHE_DIR` or the `model_cache` volume), so the tokenizer loads without network access.

**Unit types**

| `unitType` | What it is | Embedded? |
|---|---|---|
| `rec` | One recommendation statement (number + grade/strength when present) | Yes (after accept) |
| `child` | Sentence-packed paragraph group for non-recommendation body text | Yes (after accept) |
| `table` | Table row group with repeated header (plus derived `tableContext`) | Yes (after accept) |
| `parent` | Full subsection text (heading + body, ≤800 tokens) or table text; context container | **No** (`embed=false`, `status=accepted`) |

**How `build_units` builds them**

1. **Page layout and boilerplate.** Excluded pages are skipped entirely. `_page_layout` removes table bounding boxes from body text when tables are preserved (tables are chunked separately) while keeping non-table blocks for font styles. `_detect_boilerplate` finds lines repeating in the top/bottom band of enough pages; each line is marked `boilerplate`. `_body_runs` excludes leading/trailing boilerplate lines from body runs while keeping interior boilerplate lines so character offsets stay contiguous.
2. **Line records and heading stack.** All page texts are concatenated into one `stream` with exact character offsets per line (`start`/`end`). `structure.align_page_styles` aligns font styles to lines; `structure.heading_level` classifies headings from font size relative to body size, bold, and numbering patterns (`1.`, `2.1`, `Recommendation 3`, `Chapter 2`); `structure.SectionStack` maintains the nested `sectionPath` across pages. Font/numbering disagreement is flagged (`headingFontDisagreement`). Headings open new subsections.
3. **Tables assigned to subsections.** Each preserved table (`chunker._table_has_content`) is attached to the nearest heading above it on the page (by bbox top) or the page-start subsection. `_table_context_for` derives `tableContext` deterministically: nearest caption block above (`Table/Box/Appendix N`) plus column-header row(s) — if PyMuPDF split a table into a header fragment and body-row fragments, header rows are copied from the nearest table fragment above on the same page.
4. **Recommendation detection (`rag/rec_adapters.py`).** `select_adapter` picks one deterministic adapter: the profile's `gradeSystem` suggestion is accepted only if that adapter finds ≥3 statements; otherwise the specific adapter with the most matches (≥3) wins; `generic` is the fallback. Adapters (`idsa`, `kdigo`, `ssc`, `esc`, `generic`) locate spans by regex and extract `number`, `grade`, `strength`, `evidenceQuality`, `gradeSystem`; they never author text — the unit builder slices `stream[start:end]` verbatim.
5. **`parent` units.** Per subsection, the full subsection text (heading + body, max 800 tokens, split on paragraph boundaries if larger) becomes a parent unit with a `parentKey`; subsections containing only tables use the table text. Parents get `status="accepted"`, `embed=false`, `embeddingText=""` and are never reviewed, embedded or directly retrieved. Every `rec`/`child`/`table` unit links to its parent via `parentId`. With `PARENT_EXPANSION=false` (live), parents are stored as context links only and are not injected into answers.
6. **`rec` units.** Each matched recommendation span is sliced verbatim; if it exceeds `recMaxTokens=200` (or the text cap) it is split at sentence boundaries and parts carry `recommendationPart`. Units carry `recommendation`, `grade`, `strength`, `evidenceQuality`, `gradeSystem`, `flags.gradeMissing`, `boundaryReason="recommendation"` (or `"size"` for split parts).
7. **`child` units (`_build_children`).** Residual non-recommendation segments are split into sentences (`rec_adapters.sentence_spans`) and packed greedily toward `target=220` tokens; groups over `childMaxTokens=300` are word-windowed, groups under `childMinTokens=150` are merged when the combination stays ≤300. One sentence of overlap with the previous child (`overlapSentences=1`) is prepended when it fits (never crossing pages/sections). `boundaryReason` is `"paragraph"` when a unit starts at a paragraph break, else `"size"`; `overlap=true` marks overlapped units.
8. **`table` units (`_build_table_units`).** Header = row 0; body rows are grouped greedily while `header + group` fits `text_limit − tableContext tokens`. Each group becomes a verbatim `Table (page N)` unit with the header repeated (`chunker._table_text`), `table=true`, `tableBBox`, `tableRows`, `tableContext`, `textSource="table_cells"`. Prose-like tables become `child` units split by word windows; an oversized single row is split with a `Table (page N) (continued)` + header prefix (or word windows if prose).
9. **Dedupe and ordering.** `_dedupe_units` drops exact duplicate content units; units are ordered parents first, then content units, with sequential `chunkIndex`.

**Verification and metadata**

- Every unit carries `unitType`, `page`, `pageStart`, `pageEnd`, `section`, `sectionPath`, `bboxes` (used for PDF highlighting), `boundaryReason`, `flags` (`figureAdjacent`, `headingFontDisagreement`, `gradeMissing`, `overLimit`), `contentHash`, `chunkerVersion="3"`.
- `chunker.is_verbatim(unit_text, stream)` checks each non-table unit is an exact normalized substring of the concatenated page stream; `chunking.chunk_document` rejects candidates where `verbatim` is false and drops duplicate non-parent chunks by `contentHash`.

**Page-by-page option (`pageByPage`, Option A)**

- Default `pageByPage=false` keeps the behavior above unchanged (units may span pages: `pageStart != pageEnd`).
- Toggle **Chunk page by page** on *Profile & chunking* (`PATCH /documents/{id}/profile` or `/chunking-plan` with `pageByPage: true`), then **Rebuild chunks**. It is a manual, deterministic choice; the LLM profiler never sets it.
- When enabled, `chunk_units.build_units(..., page_by_page=True)` cuts each non-excluded page independently with the same `structure_v3` rules: same `rec` / `child` / `table` / `parent` units, same heading detection and tables, same `chunkerVersion="3"` and retrieval/indexing pipeline. Document-wide boilerplate detection and the recommendation grade adapter are computed once over all pages and reused per page; section labels carry forward to continuation pages (labels only, never text); parent keys are remapped per page.
- Every unit has `pageStart == pageEnd == page`, `page` equals that page, and unit text is a verbatim substring of the page text. Long pages split at paragraph/sentence boundaries within the page. `excludePages` still applies. Chunk `metadata.planStrategy = "page_by_page"` and `metadata.pageByPage = true`; the plan keeps `chunkerStrategy="structure_v3"`.
- Rebuilding replaces all chunks of the document (status returns to `review`, chunks `pending` → accept → index).

**Alternative methods (`whole_page`, `related_pages`, `tokenizer` — `rag/page_chunkers.py`)**

All three are deterministic, table/figure aware and sized with the real tokenizer counter (`embedder_limit − 48-token header reserve`): tables are excluded from page text (when `preserveTables`) and emitted as their own `table` units with `tableBBox`/`tableRows`/`tableContext`; figure captions are never split (splitting is at sentence/paragraph boundaries) and figure pages set `flags.figureAdjacent`.

- **`whole_page`** — one chunk per page (page-local, `pageStart == pageEnd`), i.e. the whole page text in one chunk. With the profile limit (32768 tokens) a normal page is never split; only a page larger than `embedder_limit − 48` tokens is split within the page at sentence/paragraph boundaries. `boundaryReason="page"`.
- **`related_pages`** — consecutive pages that share the same heading/section are merged into one chunk while the combined text fits the token cap (with the 32768 profile limit this is the whole section / related pages); a new heading or the cap starts a new group. Multi-page chunks carry `pageStart..pageEnd` and `boundaryReason="section_group"`; oversized single pages are split within the page (`"size"`).
- **`tokenizer`** — sliding windows over the document text stream (cross-page allowed) packed at sentence boundaries toward `targetTokens` with optional `overlapTokens`; each unit records `pageStart`/`pageEnd` from its offsets and `boundaryReason="token_window"`.

**Context header**

- `chunker.context_header(document, chunk, content)` builds a short deterministic prefix: `Title | society | year | section | page` (`basic`), or additionally `sectionPath`, recommendation number and strength (`structured`). It is stored in `contextHeader`.
- `chunker.embedding_text(chunk)` builds the derived text used for reranking: `contextHeader + semantic + tableContext + verbatim text (boilerplate lines removed)`. Stored `text` is never modified.
- For vector embeddings, `chunker.embedding_input` includes `contextHeader` only when `EMBEDDING_INCLUDE_HEADER=true` (live: `false`), `semantic` only when `SEMANTIC_IN_VECTOR=true` (live: `false`), plus `tableContext` and the verbatim text minus boilerplate.

**Evidence-eligibility classifier (`rag/evidence_eligibility.py`)**

- Deterministic regex + line-statistics classifier (`classify_unit` / `annotate_units`) runs on every unit. **Tables are always evidence-eligible.**
- Non-table units are tested in order `index`, `abbreviations`, `toc`, `acknowledgements` (disclosures, committees, author lists, affiliations), `references`, `cover` (mastheads, copyright/DOI/correspondence blocks, preamble/disclaimer, page-1 title block). A match sets `evidenceEligible=false` and `nonEvidenceType`.
- Safety rules: running headers/footers are stripped before classification; recommendation prose (`we recommend`, `should be`, …) is protected from TOC/reference false positives; marker lines must dominate the unit so mixed clinical paragraphs stay eligible.
- `NON_EVIDENCE_POLICY=exclude` (live): non-evidence units stay stored and visible in review but are **never embedded or retrieved** (`indexing.py` also wipes stale embeddings if the policy changes). `index_but_filter` embeds them and filters at retrieval; `include` treats them as normal.

**Persistence and carry-forward (`chunking.chunk_document`)**

- Parent units get `status="accepted"`, `embed=false`; all other units start `status="pending"`, `embed=true`, `embeddingText=chunker.embedding_text(chunk)`.
- Existing chunks for the document are replaced with the new set; document status becomes `review`.
- `_carry_fields` preserves review decisions, embeddings (when embedding model/profile hash is unchanged) and `done` semantic summaries by `contentHash` when chunk text is unchanged, so re-chunking/rebuilding keeps prior work.
- The guideline glossary is rebuilt (`rebuild_document_glossary`).

**Optional semantic enrichment (`services/chunk_semantics.py`) — OFF by default**

- When `CHUNK_SEMANTIC_ENABLED=true`, parse/chunk enqueues a separate non-blocking ARQ `semantic` job. It batches evidence-eligible non-parent chunks (`SEMANTIC_BATCH_SIZE=12`) via the workspace provider, expects strict JSON keyed by `chunkId` (`semantic` ≤30 words + optional `population`), backs off on 429 (honouring `retry-after`), and records `semanticStatus` `pending|done|failed`. It never rewrites `text`; summaries are embedded only if `SEMANTIC_IN_VECTOR=true`.
- Running jobs can be canceled via `POST /api/v1/workspaces/{ws}/jobs/{job_id}/cancel` (or the Cancel button on the Documents page). Cancellation stops between batches and during backoff sleeps, keeps already-`done` summaries, clears leftover `pending` flags, and never marks remaining chunks `failed`. Worker updates are guarded by `only_if_active` so a late write cannot overwrite `canceled`.

**What the document-card counts mean (`repositories/content.py: chunk_stats`)**

| Card label | MongoDB filter |
|---|---|
| `N chunks` | `unitType != "parent"` and `status != "deleted"` (all reviewer-facing units) |
| `X indexed` | `unitType != "parent"` and `status == "accepted"` and `indexStatus == "indexed"` |
| `Y excluded/non-evidence` | `unitType != "parent"` and `status != "deleted"` and `evidenceEligible == false` |
| `Z parent units` | `unitType == "parent"` and `status != "deleted"` |
| `to index` | `unitType != "parent"`, `status == "accepted"`, `evidenceEligible == true`, `embed != false`, `indexStatus != "indexed"` |
| `awaiting review` | `unitType != "parent"` and `status == "pending"` |

All counts come from a MongoDB aggregation over deterministic fields, never from the LLM.

### 4. Indexing (`services/indexing.py`)

- `index_document` loads `accepted` chunks, drops `parent` units, and applies `NON_EVIDENCE_POLICY` (`exclude` skips `evidenceEligible=false` and clears any stale embedding on them).
- Embedding hash = SHA-256 of embedder identity (profile/model/revision/dim) + `chunker.embedding_input(...)` (header only if `EMBEDDING_INCLUDE_HEADER`, semantic only if `SEMANTIC_IN_VECTOR`, `tableContext`, verbatim text minus boilerplate). Chunks already `indexed` with the same hash are skipped.
- Batches call the local inference server `POST /embed` with `mode="document"` and `embedder_id=EMBEDDING_PROFILE` (live: `qwen3_embedding_0_6b`, **1024-d**). Each chunk stores `embedding`, `embeddingModel`, `embeddingDim`, `embeddingProfile`, `indexStatus="indexed"`, `embeddingHash`, `indexedAt`.
- Failures mark chunks `error` (retryable provider outages) or `failed` and record `indexError` on the document; **Retry indexing** re-embeds only chunks not yet indexed.

---

## Dev-only LLM prompt inspector (dry-run, zero LLM calls)

A development-only page that shows the exact text the app would send to the LLM at
every phase, without ever dispatching an LLM request. Use it to inspect prompts,
retrieved chunks, gate zones and outbound payloads while tuning retrieval or prompts.

**Gating.** The page and every backend route exist only when
`DEV_LLM_INSPECTOR_ENABLED=true` **and** `ENV` is non-production
(`development`/`dev`/`local`/`test`). Otherwise all routes under
`/api/v1/workspaces/{workspace_id}/dev/llm-inspector/*` return `404`, the sidebar
entry is hidden and the page shows "Dev LLM Inspector is disabled".

```bash
# .env (already default false in .env.example)
DEV_LLM_INSPECTOR_ENABLED=true
# restart the API/worker/web (keep --env-file .env so COLAB_TOKEN is interpolated)
docker compose --env-file .env -f infra/docker-compose.yml up -d api worker web
```

Open the workspace → **LLM Inspector** (DEV badge in the sidebar) or
`/w/<workspaceId>/dev/llm-inspector`.

**Zero-LLM guarantee.** Every endpoint runs inside `dry_run_scope()`
(`app/services/inference.py`): `InferenceService.generate()` redacts the prompt and
raises `DryRunBlocked` before any provider is dispatched (attempts are counted and
reported as `llm_attempts_blocked`), while local `POST /embed` and `POST /rerank`
calls are allowed for retrieval previews and counted. Every response carries
`llmCalls: 0` and `networkCalls: {llm: 0, llm_attempts_blocked, embed, rerank}`.

| Tab | Endpoint | What you see |
|---|---|---|
| Document profile | `POST .../profile-preview` (multipart PDF) and `POST .../documents/{id}/profile-prompt` | Upload preview parses the PDF, saves the document + pages + deterministic `structure_v3` chunks to the dev DB (status `review`, fallback plan, LLM profiling skipped), and renders sampled pages, metadata, TOC, the profiler prompt and outbound payload. Existing-document mode renders the same prompt from stored pages. |
| Semantic enrichment | `POST .../documents/{id}/semantic-prompts` | Eligible chunks, batch split (`SEMANTIC_BATCH_SIZE`), passages and one prompt per batch (preview only; works even when semantic enrichment is OFF). |
| Chunk QA | `POST .../documents/{id}/chunk-qa-prompt` | Deterministic QA stats, the 12-chunk sample, the QA prompt and the deterministic fallback issues. |
| Case snapshot | `POST .../snapshot-prompt` | Redacted case text, deterministic patient extraction, the snapshot prompt and payload. |
| Consultant | `POST .../consultant/dry-run` | Query-plan prompt, retrieval trace per problem (queries, facets, gate zone, gate/trace JSON, retrieved chunks, context text, parent-context flags), answer prompt, deterministic stub or pasted mock draft, verifier outcome, semantic-gate/summary/composer prompts. Supports `question`/`case` modes and optional mock plan JSON. |
| Assistant | `POST .../assistant/dry-run` | Tool-routing preview (never executed), query expansion, retrieval trace, answer prompt, general-fallback prompt, memory/pinned facts, compaction preview. |

Each prompt card switches between the raw prompt, the PHI-redacted text that would
actually be sent, and the outbound HTTP request (method, URL, masked headers, JSON
payload) built by `preview_outbound_call()`. Prompts come from the same pure builders
used in production (`document_profile.build_profile_prompt`,
`chunk_semantics.build_semantic_batch_prompt`, `chunk_qa.qa_stats_and_sample` /
`build_qa_prompt`, `case_snapshot.build_snapshot_prompt`,
`pipeline.build_plan_prompt` / `build_query_plan_prompt` / `build_answer_prompt` /
`build_composer_prompt` / `build_summary_prompt`, `semantic_gate.build_gate_payload` /
`build_gate_prompt`, `assistant.build_assistant_general_prompt` /
`build_compaction_prompt`).

Notes:
- The upload preview is the only inspector action that writes to the DB; delete the
  preview document from **Documents** when you are done (it has `planSource=fallback`).
- Consultant/Assistant dry-runs call the local embedding server (and the reranker when
  `RERANKER_ENABLED=true`) so retrieval is real; everything else is pure Python.
- Code: `services/api/app/api/v1/dev_llm_inspector.py`,
  `apps/web/src/pages/DevLlmInspectorPage.tsx`. Tests:
  `services/api/tests/test_dev_llm_inspector.py` (404 gating, `DryRunBlocked` guard,
  secret masking, every dry-run endpoint, profile upload path).

---

## Development without Docker

### Backend

```powershell
cd services/api
python -m venv .venv
.\.venv\Scripts\pip install -e ".[dev]"
.\.venv\Scripts\uvicorn app.main:app --reload --port 8000
```

Worker:

```powershell
cd services/api
.\.venv\Scripts\arq app.workers.settings.WorkerSettings
```

You still need MongoDB and Redis running. The standalone Atlas Local command:

```powershell
docker run -d --name clinical-rag-mongo -p 27017:27017 -e MONGODB_INITDB_ROOT_USERNAME=root -e MONGODB_INITDB_ROOT_PASSWORD=change-me -v clinical_rag_mongo_db:/data/db -v clinical_rag_mongo_config:/data/configdb -v clinical_rag_mongo_mongot:/data/mongot mongodb/mongodb-atlas-local:preview
```

### Frontend

```powershell
cd apps/web
npm install
npm run dev
```

The Vite dev server proxies `/api` to `http://localhost:8000`.

---

## Live test

A full live test guide is in [`docs/LIVE_TEST.md`](docs/LIVE_TEST.md). The repeatable script is:

```powershell
.\services\api\.venv\Scripts\python.exe scripts\live_test.py
.\services\api\.venv\Scripts\python.exe scripts\live_test.py --full-case
```

For GPU-less plumbing tests, `scripts/dev_fake_inference.py` implements the inference server contract deterministically. It is not a clinical model.

## Tests and checks

Backend (Python 3.12 venv or a disposable container; run with `VERIFIER_ENABLED=true ASSISTANT_ENABLED=false` and, if the repo `.env` uses Qwen3, `EMBEDDING_PROFILE=pubmedbert_msmarco` so baseline profile tests see their default):

```powershell
cd services/api
.\.venv\Scripts\python -m pytest
.\.venv\Scripts\python -m pytest tests\test_env_example.py tests\test_job_cancel.py tests\test_profile_rate_limit.py
.\.venv\Scripts\python -m ruff check app tests
.\.venv\Scripts\python -m mypy app
```

Frontend:

```powershell
cd apps/web
npm test          # Vitest (citations, answer parsing, utils)
npm run lint      # tsc --noEmit
npm run build     # tsc --noEmit && vite build
```

CI (`.github/workflows/ci.yml`) runs pytest, ruff, mypy, `tsc --noEmit`,
`vitest run`, `vite build`, plus an integration job with Atlas Local, Redis,
the API, the worker, fake inference and `scripts/live_test.py`.

Current status (last full local run): **559 passed, 12 xfailed**, plus 2 known
excluded cases — the intentional E5 dev-ratio invariant
(`test_split_assignment_is_deterministic_and_matches_committed_gold`: 153/187 =
0.818 vs 0.65–0.75) and one tokenizer test that needs `transformers` (not
installed in the API container image). Frontend: 11 Vitest tests pass and
`tsc --noEmit` is clean.

Backend suite covers:

- deterministic facts, derived scores, flags, drug normalisation
- rule evaluation from the database-shaped rule list
- verifier: fabricated quotes, altered numbers, scope/strength cases; the
  P0-2/P0-3/P0-6 synthetic misses are pinned as strict xfails for Phase 2
- deterministic chunking: `structure_v3` units, verbatim slices, parent/child
  links, non-evidence classifier, tokenizer limits
- semantic enrichment job (`test_chunking_semantic.py`), job cancellation and
  zombie-job prevention (`test_job_cancel.py`), profiler 429 retry
  (`test_profile_rate_limit.py`), env-example sync (`test_env_example.py`)
- live model discovery (`test_config_external_models.py`, `test_groq_models.py`)
- password hashing, JWT round-trip, tampered token rejection
- tenant scoping: required `workspace_id`, filter coverage, worker payload
  assertion, AST guard, and cross-tenant route tests
- fallback verification, composer sanitization, ellipsis policy, safety
  settings/floors, PHI egress redaction, audit coverage, protected retention
  summary, and semantic-gate degradation
- OpenAPI contract paths

Integration tests against Atlas Local and Playwright browser checks are done
separately; Docker is required for those.

---

## Configuration reference

[`.env.example`](.env.example) is the canonical reference: every used variable has a plain-English comment with the current live value (`Default:`) and the code fallback when unset (`Code fallback if unset:`). It is kept in exact sync with `Settings` by `services/api/tests/test_env_example.py`. Highlights:

| Variable(s) | Purpose / live value |
|---|---|
| `MONGODB_URI`, `MONGODB_DB` | Atlas Local/Atlas connection (Compose overrides containers to `mongo:27017`) |
| `REDIS_URL` | ARQ queue (host port 6380 mapped; containers use `redis://redis:6379/0`) |
| `JWT_SECRET` | Access token signing; use a strong random value |
| `ACCESS_TOKEN_MINUTES`, `REFRESH_TOKEN_DAYS` | Token lifetimes (`15`, `14`) |
| `REQUIRE_EMAIL_VERIFICATION`, `AUTO_VERIFY_EMAIL` | Local vs production verification policy (live local: `false`, `true`) |
| `SMTP_*` | Mailpit locally; Resend/Postmark/SES in production |
| `UPLOAD_DIR`, `MAX_UPLOAD_MB` | PDF storage (`./data/uploads`; Compose uses `/data/uploads` volume), `50` |
| `LLM_PROVIDER` | Fallback provider when a workspace has no saved choice: `colab`, `external` (live), or `groq` |
| `INFERENCE_MODE` | `hybrid` (external LLM allowed, live) or `on_prem` (external blocked) |
| `COLAB_BASE_URL`, `COLAB_TOKEN`, `COLAB_TIMEOUT_SECONDS` | Inference server URL/token/timeout (`http://127.0.0.1:8100`, `600`). In Compose, `COLAB_BASE_URL` comes from `COLAB_DOCKER_BASE_URL` (default `http://host.docker.internal:8100`; the GPU overlay sets `http://inference:8000`) and `COLAB_TOKEN` from `LOCAL_INFERENCE_TOKEN` |
| `EXTERNAL_LLM_*` | External OpenAI-compatible provider: live `EXTERNAL_LLM_BASE_URL=https://api.groq.com/openai/v1`, timeout `420`, max tokens `4096`, `EXTERNAL_LLM_DISABLE_THINKING=false` (auto-retries without `chat_template_kwargs` on HTTP 400) |
| `GROQ_BASE_URL`, `GROQ_API_KEY` | Optional direct Groq provider (live: `GROQ_API_KEY` empty; Groq is used through External) |
| `EMBEDDING_PROFILE`, `EMBEDDING_MODEL`, `EMBEDDING_DIM` | Live Finalist 2: `qwen3_embedding_0_6b`, `Qwen/Qwen3-Embedding-0.6B`, `1024` (must match `chunks_vector`) |
| `EMBEDDING_INCLUDE_HEADER`, `EMBEDDING_HEADER_CONTENT` | `false` (header stored, not embedded), `basic` |
| `RERANKER_PROFILE`, `RERANKER_ENABLED`, `MIN_RERANK` | `bge_reranker_large`; **`RERANKER_ENABLED=false` in live `.env`** (rerank call + gate skipped, RRF order used; default `true`); `0.30` |
| `SEMANTIC_IN_VECTOR`, `SEMANTIC_IN_TEXT_INDEX` | Both `false` (vectors/text index stay verbatim) |
| `RETRIEVAL_MODE`, `WEIGHTED_RRF_WEIGHT`, `WEIGHTED_RRF_K`, `RERANK_CANDIDATE_LIMIT` | Finalist 2: `finalist2`, `0.6`, `20`, `20` |
| `GATE_STAGE1_TOP_N`, `GATE_HARD_REJECT`, `GATE_PASS` | 3-zone top-5 bge gate (only when `RERANKER_ENABLED=true`): `5`, `0.15`, `0.80` |
| `HYBRID_SEARCH_ENABLED`, `VECTOR_INDEX_NAME`, `TEXT_INDEX_NAME` | `true`, `chunks_vector`, `chunks_search` |
| `MIN_RERANK`, `TOP_K`, `MAX_CHUNKS`, `QUERIES_PER_PROBLEM`, `MAX_QUERIES_PER_PROBLEM`, `MAX_TOTAL_QUERIES`, `MAX_PROBLEMS` | RAG defaults (live + published configs: `0.30`, `12`, `12`, `8`, `4`, `24`, `8`); published workspace config can override |
| `MMR_ENABLED`, `MMR_LAMBDA`, `SECTION_CAP`, `RERANK_MAX_CHARS` | Post-rerank diversity/truncation: `true`, `0.7`, `3`, `4000` |
| `PARENT_EXPANSION`, `PARENT_EXPANSION_BUDGET_TOKENS` | Parent context injection: `false` (Finalist 2), budget `800` |
| `CHUNKER_STRATEGY`, `CHUNK_TARGET_TOKENS`, `CHUNK_MAX_TOKENS` | Deterministic chunking: `structure_v3`, `220`, `500` |
| `NON_EVIDENCE_POLICY` | `exclude` (non-evidence stored for review, never embedded/retrieved) |
| `CHUNK_SEMANTIC_ENABLED`, `SEMANTIC_BATCH_SIZE` | Optional async LLM summary job: **off (`false`)**, batch `12` |
| `CHUNK_STRUCTURE_ENABLED`, `CHUNK_CONTEXT_HEADERS`, `CHUNK_BOILERPLATE_*` | `false`, `true`, boilerplate `0.12` / `3` / `0.30` |
| `VERIFIER_LOCKED`, `VERIFIER_ENABLED`, `MIN_QUOTE_MATCH` | `true`; **live local `.env` currently runs `VERIFIER_ENABLED=false` research mode** (set `true` for real use); floor `0.88` |
| `SEMANTIC_GATE_ENABLED`, `ALLOW_ELLIPSIS_QUOTES` | `true`, `false` |
| `PHI_REDACTION_ENABLED`, `PHI_NER_ENABLED` | Outbound identifier redaction: `true`, `false` |
| `ASSISTANT_ENABLED`, `ASSISTANT_WEB_SEARCH_ENABLED` | Live `true` (stores conversations), web search `false` |
| `RETENTION_RUNS_DAYS`, `RETENTION_JOBS_DAYS`, `RETENTION_CONVERSATIONS_DAYS`, `RETENTION_AUDIT_DAYS` | `365`, `90`, `365`, `2555` |
| `OTEL_ENABLED`, `OTEL_SERVICE_NAME`, `OTEL_OTLP_ENDPOINT` | `false`, `clinical-rag`, empty (needs the `otel` extra) |
| `DEV_LLM_INSPECTOR_ENABLED` | Dev-only LLM prompt inspector page (dry-run previews, zero LLM calls): `false` in `.env.example`; honored only when `ENV` is non-production |
| `INFERENCE_TOKEN`, `LOCAL_INFERENCE_TOKEN`, `COLAB_DOCKER_BASE_URL`, `HF_CACHE_DIR`, `USE_VLLM`, `MAX_LOADED_MODELS`, `GPU_MEMORY_UTILIZATION`, `MAX_MODEL_LEN` | Inference server / Compose wiring: token must match across API and server (`LOCAL_INFERENCE_TOKEN` is the shared one; the GPU overlay uses it for the container); `HF_CACHE_DIR` optionally bind-mounts an existing Hugging Face cache instead of the `model_cache` volume; server runs `USE_VLLM=false`, `MAX_LOADED_MODELS=2` |
| `DRUG_KB_ENABLED`, `DRUG_DB_NAME`, `DRUG_KB_PATH`, `DRUG_INDEX_EMBEDDINGS`, `DRUG_RULE_REVIEW_REQUIRED`, `DRUG_PLAN_MAX_CANDIDATES`, `DRUG_KB_ALLOW_EXTERNAL_LLM` | Drug plane: `false` default (`true` in the test `.env`), `clinical_drugs`, snapshot folder, `true`, `true` (unreviewed rules reference-only), `10`, `false` (proprietary text never sent to an external LLM) |
| `DRUG_SECTION_VECTOR_INDEX_NAME`, `DRUG_SECTION_TEXT_INDEX_NAME` | `drug_sections_vector`, `drug_sections_search` |
| `MCP_ENABLED`, `MCP_SERVER_URL`, `MCP_ISSUER`, `MCP_AUDIENCE`, `MCP_ALLOW_UNAUTHENTICATED_LOCAL`, `FASTAPI_PUBLIC_URL` | Native `/mcp` server: `true`, `http://127.0.0.1:8000/mcp`, empty (required for JWT), empty, `false`, `http://127.0.0.1:8000` |

---

## Drug knowledge and treatment plans

When `DRUG_KB_ENABLED=true`, the platform uses a **separate `clinical_drugs`
database** (same MongoDB instance, never `clinical_rag.chunks`):

- **Dual-plane retrieval:** `/analyze/plan` returns editable, route-tagged
  `subQueries` (`guideline_rag`, `drug_section_rag`, `drug_dosing`, `ddi_check`,
  `local_product`, `checklist`, `calculator`); `/analyze/retrieve` returns
  guideline chunks plus typed drug evidence (`drugSectionEvidence`,
  `drugSafetyChecks`, `checklistItems`, `calculatorResults`, `localProducts`)
  with `llmCalls: 0`. Drug-label and 5MCC evidence is never merged into
  guideline evidence.
- **Deterministic dose rules:** `app/rag/dose_rules.py` selects only
  `pharmacist_approved` rules (population, route, indication, renal band),
  computes weight-based doses, checks max dose and numeric provenance; range
  doses fail closed (`range_dose_requires_selection`).
- **Treatment-plan drafts:** `POST /api/v1/workspaces/{id}/treatment-plans` runs
  the 12-step orchestrator (`app/rag/treatment_plan.py`): patient facts →
  verified guideline evidence (not-covered problems are never filled from drug
  data) → 5MCC checklist-only → canonical candidates → approved dose rules →
  safety gates (allergy/cross-reactivity, pregnancy/lactation, hepatic, renal,
  weight, max dose, major/unknown interactions, missing medication list) →
  deterministic dose → ranking → `plan_verifier` → deterministic text. Status is
  always `draft_requires_review`.
- **Review workflow:** `GET /api/v1/workspaces/{id}/drug-dose-rules` lists rules
  with `verificationIssues`; `POST .../drug-dose-rules/{ruleId}/review`
  transitions `unreviewed → pharmacist_approved | rejected` (compare-and-set,
  reviewer/timestamp/note, audited `drug_dose_rule.reviewed`). Plan creation is
  audited `treatment_plan.created`.
- **MCP:** `/mcp` (native FastMCP, `MCP_ENABLED=true`) exposes 10 read-only
  tools; JWT auth uses `MCP_ISSUER`/`MCP_AUDIENCE`; unauthenticated local access
  is off by default.
- **Known limits:** DDI snapshot is incomplete (unknown is never "safe"); drug
  section embeddings cover a 12-drug subset; all seed dose rules start
  `unreviewed` and the parser is conservative.

---

## Safety model

This is the intended design. Status labels reflect Phase 1A plus the Phase 2
verifier hardening and Phase 3 drug/plan work. See
[`docs/safety-audit.md`](docs/safety-audit.md) (§1.1 is the finding-by-finding
status) and [Known gaps](#known-gaps).

> **Live research-mode note:** the local development `.env` currently sets
> `VERIFIER_ENABLED=false`, which bypasses the deterministic quote verifier,
> semantic gate and composer audit (raw LLM drafts are returned). This is a
> temporary RAG research switch, not the safety default: set
> `VERIFIER_ENABLED=true` in `.env` and restart `api` and `worker` for any real
> use. `VERIFIER_LOCKED=true`, `MIN_QUOTE_MATCH=0.88`,
> `PHI_REDACTION_ENABLED=true` and `SEMANTIC_GATE_ENABLED=true` remain set.

1. Every recommendation must cite a retrieved source. **ENFORCED** — targeted
   induction/empiric fallback candidates now go through the same verifier;
   rejected candidates are shown as unverified and a failed fallback becomes
   “not covered” (P0-4 fixed).
2. The quote must be a normalised verbatim substring of the cited source.
   **ENFORCED** — ellipsis-composite quotes are rejected by default; the opt-in
   path admits only a recommendation that is itself a contiguous source quote
   (P0-1 fixed).
3. Every number in the recommendation must appear in the source, or be an exact
   unit conversion of a source number (`2 g` ↔ `2000 mg`). Cross-dimension
   changes (`500 mg` vs `500 mL`) are rejected as unit mismatches. **ENFORCED** —
   support must reach `MIN_SUPPORT_RATIO=0.75`; drug, route, frequency, duration
   and population atoms are checked per item against the cited source and quote
   (`atoms` check); population/setting/severity/universal scope atoms are
   checked in `scope_issues` (P0-2 fixed in Phase 2).
4. Wording must not be stronger than the source (`suggest` cannot become
   `must`). **ENFORCED** — an ordered strength scale (`suggest/consider` <
   `recommended/should` < `must/always`) rejects any increase over the quote or
   the source metadata; weak source metadata caps the source level (P0-6 fixed).
5. Negations, populations, qualifiers and conditions must not be dropped or
   flipped (including pediatric-only quotes reused for adults and vice versa).
   **ENFORCED** — expanded negation vocabulary, restriction-atom and
   universal-widening checks, and condition rules (`only …`, `unless`, `except`,
   `provided that`, `within`, `despite`, `before`, `after`, `if`) reject the
   audit misses (P0-3 fixed).
6. Citation label, section, page, strength and draft status come from source
   metadata, never from the LLM. **ENFORCED.**
7. Rejected statements are shown separately; problems with no verified statement
   become “not covered”. **ENFORCED** — composer prose is checked against
   verified evidence; unsupported sentences are dropped and the prose is
   replaced by a deterministic degraded summary, and fallback items are no
   longer admitted without verification (P0-4, P0-5 fixed).
8. Draft guidelines are excluded by default and marked DRAFT when explicitly
   included. **ENFORCED, NOT TESTED** at the query-construction level (I7).
9. Superseded guideline versions are excluded from retrieval and cannot be
   indexed. **PARTIAL** — exclusion relies on `indexStatus`, not the document
   `superseded` flag alone (P2-6).
10. The verifier is code-only and cannot be changed by workspace or request
    config. **ENFORCED** — every answer path invokes it; `VERIFIER_ENABLED`
    (environment only, default true) is a documented research switch; thresholds
    are environment-only with the `0.88` quote-match floor enforced at startup.
11. A semantic (NLI/LLM) second gate may reject items the code verifier accepted;
    it can never admit an item the code rejected. Both decisions are logged
    (`verifier_decisions`, `semantic_gate_decisions`). **ENFORCED for
    visibility** — gate errors, timeouts, and items beyond the 30-item cap set
    `degraded` and add `semantic check not applied to N items`; judge accuracy
    is not yet validated (Phase 2).
12. Empiric therapy may only come from a `local_policy` document; it is labeled
    “Local protocol, not guideline evidence” and never presented as guideline
    evidence. **PARTIAL** — item selection is not semantic, so unrelated policy
    text can be admitted (P2-5).
13. When two verified sources take opposite positions on the same drug, the
    answer lists the conflict explicitly instead of choosing one silently. **Not
    covered by the Phase 0.6 audit.**
14. Drug-label and 5MCC content is never guideline evidence. **ENFORCED** —
    dual-plane fields are typed and labelled; `plan_verifier` rejects 5MCC
    checklist citations in guideline/drug fields; treatment plans keep
    `planChecklist` labelled `source=5MCC, use=checklist-only`.
15. Unreviewed dose rules never produce a calculated dose, and blocked safety
    gates cannot be dropped. **ENFORCED** — the orchestrator selects only
    `pharmacist_approved` rules, returns `dose: null` + reason otherwise,
    `plan_verifier` rejects unapproved/mismatched rules and dropped blocked
    gates, and every plan is `draft_requires_review`.

## Known gaps

Phase 1A closed the structural bypasses: fallback verification (P0-4), composer
entailment/sanitization (P0-5), ellipsis stitching (P0-1), quote-match floors and
environment-only verifier settings (P2-4), outbound PHI egress (P1-1), tenant
scoping (P1-2), audit coverage and the retention purge summary (P1-3), and
semantic-gate visibility (P2-3). Phase 2 closed verifier accuracy (P0-2 support
and atoms, P0-3 scope/negation/conditions, P0-6 strength scale). Remaining open
items:

- **Accuracy/quality:** non-claim-level citation assignment (P2-1), narrow
  non-blocking answer-consistency checks (P2-2), unrelated empiric text
  selection (P2-5), supersession via `indexStatus` (P2-6), assistant general
  fallback advice (P2-7), manual chunk merge boilerplate (P2-8).
- **Drug plane limits:** DDI snapshot is incomplete (1,729/3,153 item ids
  unresolved; known gaps such as warfarin–amiodarone; `unknown_not_found` is
  never "safe"); only 6,614/260,795 drug section chunks are embedded (12-drug
  subset); all seed dose rules are `unreviewed` and range doses fail closed
  until a pharmacist selects a single amount.
- **Privacy residual:** outbound calls are redacted, but raw conversation
  titles/messages, memory facts, run `inputText`, proposal payloads and audit
  details remain in MongoDB, and nested log fields are not scrubbed (I10
  residual).
- **Audit residual:** application writes are helper-only and the retention
  summary is protected, but `audit_events` is still mutable by an operator with
  database credentials (P1-3 residual).
- **Test debt:** retrieval query construction is not directly tested (I7);
  contract-path, index-retry, lifecycle-query and duplicate verifier tests
  remain weak (P3-4).

See [`docs/safety-audit.md`](docs/safety-audit.md) for evidence, synthetic
repros, query inventories, and the finding-by-finding status.

---

## Security notes

- Every workspace route checks membership and role; non-members receive 404 to avoid leaking existence. The data layer is scoped as well: tenant repository methods require `workspace_id`, filters include `workspaceId`, worker payloads must match the persisted workspace, and an AST guard rejects unscoped tenant-collection queries.
- Uploads are PDF-validated, size-limited and stored under a generated storage key. Filenames are reduced to a basename.
- Access tokens are short-lived and kept in memory; refresh tokens are HttpOnly, rotated and stored hashed.
- The inference server (`services/inference/server.py`) requires `X-Inference-Token` on every endpoint; it must never be exposed without it.
- External LLM keys are server-side only.
- Do not expose MongoDB or Redis publicly.
- `INFERENCE_MODE=on_prem` keeps every request (prompts and PHI) on local/Colab
  inference and rejects external-provider selection server-side.
- `PHI_REDACTION_ENABLED=true` (the default) redacts structured identifiers
  (EMAIL, URL, SSN, MRN, PHONE) in one outbound boundary
  (`services/egress.py`) before every embedding, rerank, LLM, and web-search
  call. `PHI_NER_ENABLED=true` adds Presidio PERSON detection (install the `phi`
  extra). Assistant mode is off by default; enable it with
  `ASSISTANT_ENABLED=true` and its web tool separately with
  `ASSISTANT_WEB_SEARCH_ENABLED=true`.
- Raw storage: conversation titles and message content, conversation memory
  facts, run `inputText`, proposal payloads, and audit details are stored
  unredacted in MongoDB; `runs.llmText` and every outbound payload are redacted.
  Retention applies to the stored records. Top-level structured log fields are
  scrubbed with `redact_identifiers` before rendering; nested lists/dicts are
  not traversed (I10 residual).
- Retention is enforced by a daily ARQ cron (03:15 UTC): terminal runs and jobs,
  stale conversations/messages/memory and old audit events are deleted according
  to `RETENTION_*_DAYS`. Before deleting old audit events, retention writes a
  content-free `retention.purged` summary marked `retentionProtected`; protected
  events are never purged. `audit_events` is still a normal collection, so an
  operator with database credentials can update or delete events (P1-3
  residual).
- Encryption at rest is a deployment responsibility: enable Atlas/Atlas Local
  encryption plus encrypted disks and encrypted backups. TLS is required between
  browser, API, MongoDB, Redis and inference in production.
- This project is **not** a HIPAA-certified product and makes no HIPAA claim.
  Using PHI requires a signed BAA with every processor (hosting, email, inference)
  and an appropriate deployment review.
- `REQUIRE_EMAIL_VERIFICATION` should be `true` outside local development.

---

## Troubleshooting

**`Index ... did not become queryable`**
`mongot` is still starting. Wait, then rerun the bootstrap. Ensure the `/data/mongot` volume is mounted.

**`Vector search failed`**
Check that `chunks_vector` exists, `EMBEDDING_DIM` matches the active `EMBEDDING_PROFILE` (live **1024** for `qwen3_embedding_0_6b`; 768 only for `pubmedbert_msmarco`/`medcpt`), and chunks have `indexStatus=indexed`.

**`Indexing failed`**
The document card shows the provider error. Outages (HTTP 429/5xx, timeout, connection error) are marked retryable; **Retry indexing** re-embeds only the chunks that are not indexed yet.

**Inference server 401 / `Invalid inference token`**
The token must match on all three sides: the inference server uses `INFERENCE_TOKEN`, containers send `COLAB_TOKEN`, and both are set from `LOCAL_INFERENCE_TOKEN` by Compose (the GPU overlay sets the `inference` container's `INFERENCE_TOKEN` from it; a host-native server needs `INFERENCE_TOKEN=<LOCAL_INFERENCE_TOKEN>`). A stale `COLAB_TOKEN` in `.env` is ignored inside Docker Compose. Run Compose from the repo root with `--env-file .env` (e.g. `docker compose --env-file .env -f infra/docker-compose.yml -f infra/docker-compose.gpu.yml up -d api worker inference`); without it `${LOCAL_INFERENCE_TOKEN}` interpolation falls back to `change-me` and every embed/rerank call returns 401. If you use the GPU overlay, also make sure the host-native server is stopped (it would hold the same port / VRAM).

**External LLM option disabled / model list empty**
Set `EXTERNAL_LLM_API_KEY` in `.env` and restart `api`/`worker`, then click **Refresh models** in workspace Settings. Model lists come from the provider's live `/v1/models`; there is no static fallback. The browser never sees the key.

**Groq option disabled**
Set `GROQ_API_KEY` in `.env` and restart `api`/`worker` (only needed if you choose provider **Groq** directly; the live setup uses **External** pointed at Groq with `EXTERNAL_LLM_API_KEY`).

**Groq HTTP 429 rate limit**
Groq free tier allows 8K tokens/minute per organization. The document profiler retries transient 429s up to 3 times using the `try again in Xs` hint; for Ask, wait the hinted seconds and retry. Back-to-back large calls in the same minute can still hit 429.

**`chat_template_kwargs` HTTP 400**
Groq does not support `chat_template_kwargs`; keep `EXTERNAL_LLM_DISABLE_THINKING=false` for Groq. The External provider also retries once without `chat_template_kwargs` automatically on HTTP 400.

**Semantic enrichment bar / how to stop it**
Semantic enrichment is off (`CHUNK_SEMANTIC_ENABLED=false`). If enabled and a job is running, click **Cancel** on the progress bar (or `POST /api/v1/workspaces/{ws}/jobs/{job_id}/cancel`); semantic jobs are non-blocking and never disable Review chunks / Metadata / Delete. Leftover `pending` semantic flags are cleared on cancel.

**Profile says `profile: fallback`**
The profiler fell back to the deterministic plan. Check `planError` (e.g. provider 429/413/404 or wrong model like a 4K-context model in workspace Settings). Click **Re-profile** after fixing the provider/model; Groq `openai/gpt-oss-120b` (131K context) works for profiling.

**Upload parses but Ask returns “not covered”**
Index accepted chunks first. Review chunks, accept them (or bulk accept), then click **Index accepted**.

**CORS / cookie issues**
Use the Vite proxy or deploy the SPA and API under the same site. `COOKIE_SECURE=false` only for localhost.

---

## Legacy code

The v1 Python/Colab implementation, the old SQL schema and an earlier duplicate
repository snapshot are in `legacy/` and are **not part of the runtime**. The
retired ASP.NET/Next.js trees are preserved in Git history. See
[`legacy/README.md`](legacy/README.md) for the path mapping.

The active v2 application is:

```text
apps/web           React SPA
services/api       FastAPI backend + ARQ worker
services/inference Local/Colab model server (embeddings + reranking; optional generation)
infra              Docker Compose topology
```

[`ACTIVE_RUNTIME.md`](ACTIVE_RUNTIME.md) is the canonical map of modules and
startup commands. The Git baseline commit `legacy baseline before v2 migration`
preserves the original state.

---

## Current limitations

- Case analyses can take up to several minutes on Groq free tier (8K tokens/minute); single questions are usually faster.
- No email invitations; an owner adds an existing registered user by email.
- SSE carries status, progress and the final message; it is not token-by-token streaming.
- Atlas Local is development-only; production needs Atlas or self-managed `mongot`.
- External generation providers receive case and guideline text. Use
  `INFERENCE_MODE=on_prem` when PHI cannot leave the environment.
- No OCR stage in parsing: scanned/image-only PDFs without selectable text fail parsing ("No selectable text was found in the PDF"); empty pages are flagged in profile risks.
- Semantic enrichment is off by default; when enabled it uses the workspace LLM provider and rate limits (e.g. Groq 8K TPM) can still mark batches failed non-blockingly.
- This project is not a validated medical device and makes no HIPAA claim.
  **Do not use it with patient data or for clinical decisions.**
