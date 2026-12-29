# Clinical RAG Platform — Project, Startup Flow & Test DB Report

_Generated: 2026-12-29 · Scope: `D:/clinical-rag-platform/python version latest/clinical-rag-platform` · Research prototype — not validated, do not use with patient data or for clinical decisions._

---

## 1. Executive summary

**What this project is.** A local-first, configurable clinical-guideline RAG assistant. The LLM only *plans and drafts*; deterministic Python is the sole admission path — every recommendation must be backed by a verbatim quote from a retrieved source chunk before it is shown. Stack: React 19 + Vite SPA (`apps/web`), FastAPI + PyMongo async API (`services/api`), ARQ + Redis workers, MongoDB Atlas Local with `mongot` vector/search indexes, a local GPU inference server for embeddings + reranking (Qwen3-Embedding-0.6B, 1024-d; bge-reranker-large), and an external OpenAI-compatible LLM (Groq) for generation and document profiling.

**What the shared conversation was.** The linked thread is titled _"Explain app startup flow and test DB"_, but its actual content is a planning discussion for the user request _"i want to have an option to chunk the document page by page give me a plan"_. The transcript was truncated mid-answer, no files were edited in it, and it contains **no** discussion of startup flow or the test DB. The plan it was drafting (Option A: page-scoped `structure_v3`) has **since been implemented end-to-end** in the current repo — schema, plan coercion, chunker, API endpoints, audit, frontend toggle, 10 unit tests, and a live verification recorded in `docs/STATE.md`.

**Startup in one line.** `docker compose --env-file .env -f infra/docker-compose.yml [-f infra/docker-compose.gpu.yml] up -d --build` → `mongo` + `redis` become healthy → `api` and `worker` start (each waits for Mongo, creates ordinary indexes, runs `ensure_schema`, API opens the Redis pool) → one-shot `bootstrap` creates Atlas vector/search indexes → optional GPU `inference` container serves `/embed` + `/rerank` on `:8100` → `web` on `:5173` proxies `/api` to the API.

**Test DB in one line.** The `pytest` unit suite uses **no database at all** (in-memory fake collections; `conftest.py` only sets dummy env vars). The only real test database is the CI integration job's **`clinical_rag_ci`** on Atlas Local, paired with the fake inference server and `scripts/live_test.py`; the dev database is **`clinical_rag`**.

**Current health signals.**
- Last recorded full backend run (`docs/STATE.md`): **600 passed, 12 xfailed, 1 failed** — the one failure is the known intentional E5 dev-ratio invariant (`153/187 = 0.818` vs expected 0.65–0.75). README's older snapshot says 559 passed / 12 xfailed / 2 known excluded. Frontend: 11 Vitest tests, `tsc --noEmit` clean.
- Live research config: `VERIFIER_ENABLED=false` (deterministic verifier bypassed — research mode only), `RERANKER_ENABLED=false`, `CHUNK_SEMANTIC_ENABLED=false`, `RETRIEVAL_MODE=finalist2`.
- Local environment issue found during this review: `services/api/.venv` is **stale/broken** — `pyvenv.cfg` points to `C:\Users\pc\AppData\Local\Programs\Python\Python312\python.exe` (Python 3.12.10), which does not exist on this machine (only Python 3.13.14 is installed). The venv's `pytest` cannot start until it is rebuilt. `pyproject.toml` requires `>=3.12`, so a fresh 3.13 venv is acceptable.

---

## 2. Shared conversation context → what exists now

### 2.1 What the thread contained

| Aspect | Finding |
|---|---|
| Thread title | "Explain app startup flow and test DB" |
| Actual user request | "i want to have an option to chunk the document page by page give me aplan" |
| Assistant work | Read-only investigation of chunking pipeline, version gating, schemas, endpoints, frontend; was drafting a 6-part plan when the transcript truncated |
| Options identified | **A (recommended): page-scoped `structure_v3`** — same rec/child/table/parent unit builder run independently per page, `pageStart == pageEnd == page`. **B: strict one chunk per page** |
| Unresolved at truncation | Whether `RETRIEVABLE_UNIT_TYPES` would accept a new `page` unit type (moot — Option A keeps existing unit types) |
| Files edited in thread | None |

### 2.2 Current implementation state (Option A, shipped)

The feature is implemented across the full stack:

| Layer | File | What it does |
|---|---|---|
| Schema | `services/api/app/models/schemas.py:169` | `ChunkingPlan.pageByPage: bool = False` |
| Schema | `services/api/app/models/schemas.py:271` | `DocumentProfileUpdate.pageByPage: bool | None = None` |
| Plan coercion | `services/api/app/services/document_profile.py:262-305` | `_coerce_plan(..., page_by_page=..., chunker_strategy=...)`; forces `pageByPage=bool(page_by_page) and method == "structure_v3"`; LLM profile parser can never set it; `_fallback_plan` has `pageByPage=False` |
| Chunker dispatch | `services/api/app/rag/chunker.py:1039` | `chunk_units.build_units(..., page_by_page=bool(plan.get("pageByPage")))` |
| Legacy path guard | `services/api/app/rag/chunker.py:1242` | Skips `_merge_cross_page_continuation` when `pageByPage` |
| Unit builder | `services/api/app/rag/chunk_units.py:491-519`, `_build_units_per_page` ~380-488 | Per-page loop: document-wide boilerplate + grade adapter computed once over all ordered pages, then each page built independently; parent keys remapped to unique `p0, p1, …`; `section`/`sectionPath` labels carry forward to continuation pages (labels only); every unit gets `page`, `pageStart`, `pageEnd` = page number and `planStrategy="page_by_page"`; `chunkIndex` renumbered |
| Chunk persistence | `services/api/app/services/chunking.py:145, 263-277` | `plan.setdefault("pageByPage", False)`; `metadata.planStrategy="page_by_page"` and `metadata.pageByPage=True` when enabled; `chunkerVersion` stays `"3"` |
| API — profile PATCH | `services/api/app/api/v1/documents.py:389-482` | Persists `pageByPage` (omitted keeps stored value), sets `planSource="manual"`, audits `document.profile_updated` with `pageByPage` + `chunkerStrategy` |
| API — chunking-plan PATCH | `services/api/app/api/v1/documents.py:485-548` | Persists `pageByPage` + strategy, audits `document.plan_updated` |
| Frontend | `apps/web/src/pages/DocumentPlanPage.tsx` (state at 69/117, payload at 169-179, toggle at 499-520, `chunkMutation` at 197-207) | Checkbox **"Chunk page by page"** shown only when `chunkerStrategy === "structure_v3"`; included in `profilePayload()`; "Chunk document / Rebuild chunks" does `PATCH /profile` then `POST /chunk` |
| Frontend types | `apps/web/src/lib/types.ts:65, 76` | `pageByPage?: boolean` on plan and profile-update types |
| Tests | `services/api/tests/test_page_by_page_chunking.py` (10 tests) | Default off is byte-identical; units never cross pages; structure units + carried section labels; unique resolvable parent keys; excluded pages skipped; long page split within page; `chunk_pages` dispatch + eligibility; `_coerce_plan` only accepts explicit human flag; PATCH profile persists + audits; PATCH chunking-plan persists |

**Semantics when `pageByPage=true`:**
- Each non-excluded page is cut independently with the normal `structure_v3` rules (same `rec` / `child` / `table` / `parent` unit types, heading detection, table handling, evidence-eligibility annotation).
- No unit can contain text from two pages; every unit has `pageStart == pageEnd == page`, and unit text is a verbatim substring of that page's text.
- Long pages split at paragraph/sentence boundaries within the page.
- `excludePages` still applies; boilerplate detection and recommendation-grade adapter selection are document-wide (computed once, reused per page).
- `chunkerVersion` remains `"3"`, so `activeChunkerVersion` gating in retrieval/indexing is unchanged.
- Rebuilding replaces all chunks of the document (status returns to `review`, chunks `pending` → accept → index). **Re-index is required after a rebuild.**
- Only valid for `structure_v3`; the other methods (`whole_page`, `related_pages`, `tokenizer`) already have their own page semantics.

**Live verification recorded in `docs/STATE.md`:** a temporary 3-page PDF produced 7 chunks with cross-page units in default mode → 9 page-local chunks with the toggle on → indexed 9/9 → retrieval gate pass, 0 LLM calls → toggling off restored cross-page output. Screenshot: `25_page_by_page_plan.png`.

---

## 3. Project architecture

### 3.1 Components

| Component | Path | Responsibility |
|---|---|---|
| Web | `apps/web` | React 19 + Vite + TypeScript SPA: auth, documents, profile & chunking plan, chunk review, PDF viewer with highlight overlay, Ask/Consultant, Assistant, rules, tests, settings, dev LLM inspector |
| API | `services/api` | FastAPI app (`app/main.py`), workspace RBAC, document/analysis/assistant APIs, SSE, JWT auth (Argon2id + rotating refresh cookie) |
| Worker | `services/api/app/workers` | ARQ jobs: `parse`, `profile`, `chunk`, `chunk_qa`, `semantic` (optional), `index`, `analyze`; retention cron at 03:15 UTC |
| Inference | `services/inference` (`server.py`, `Dockerfile`, `Dockerfile.vllm`) | Stateless model server: `/embed`, `/rerank`, `/health`, `/unload`, optional `/generate` (vLLM only); all endpoints require `X-Inference-Token`; lazy loading, `MAX_LOADED_MODELS=2` LRU |
| Infrastructure | `infra/docker-compose.yml`, `infra/docker-compose.gpu.yml` | MongoDB Atlas Local, Redis, API, worker, web, Mailpit, bootstrap, optional GPU inference |
| Docs / scripts | `docs/`, `scripts/` | Architecture, live test guide, safety audit, chunking experiment reports; live test, fake inference, chunk audit, reindex, bake-off scripts |
| Legacy (not runtime) | `legacy/` | v1 Python/Colab implementation and old SQL schema — never imported, built, or tested |

### 3.2 Data stores

- **MongoDB collections:** `users`, `refresh_tokens`, `email_tokens`, `workspaces`, `memberships`, `workspace_settings`, `documents`, `document_pages`, `chunks`, `document_glossaries`, `runs`, `jobs`, `configs`, `rules`, `test_cases`, `conversations`, `messages`, `conversation_memory`, `proposals`, `audit_events`, plus `schema_meta` (migration version).
- **Atlas Search indexes on `chunks`:** `chunks_vector` (vectorSearch, cosine, dimension = `EMBEDDING_DIM`, live **1024**; filter paths include `workspaceId`, `documentId`, `indexStatus`, `guidelineStatus`, `society`, `year`, `unitType`, `parentId`, `sectionPath`, `evidenceEligible`) and `chunks_search` (BM25 text index, created when `HYBRID_SEARCH_ENABLED=true`).
- **Redis:** ARQ queue, job results, cron.
- **Uploads:** `UPLOAD_DIR` (Compose volume `/data/uploads`).

### 3.3 Ingestion → retrieval pipeline

```text
Upload PDF (POST /workspaces/{ws}/documents)
  -> ARQ parse_document_task
       1. parse_document()                    services/documents.py
          PyMuPDF span extraction + pdf_repair (glyph/ligature/hyphenation/column repair),
          table extraction (find_tables + repair_rows), figure coverage; pages stored in document_pages
       2. document_profile.profile_document() services/document_profile.py
          LLM proposes metadata / documentScope / excludePages / gradeSystem hint only
          (429 retry; deterministic fallback plan). NEVER sets chunk boundaries, strategy, or pageByPage.
       3. status = parsed (no auto-chunk)
  -> User chooses method on Profile & chunking (structure_v3 / whole_page / related_pages / tokenizer,
     plus pageByPage for structure_v3) -> POST /documents/{id}/chunk
  -> ARQ chunk_document_task -> chunking.chunk_document()
       chunker.chunk_pages() -> chunk_units.build_units() or page_chunkers.build_units()
       -> evidence_eligibility.annotate_units()
       -> contextHeader + embeddingText + contentHash + carry-forward
       -> replace chunks; document status = review
  -> Review / accept chunks (pending -> accepted)
  -> ARQ index_document_task -> indexing.index_document()
       accepted, non-parent, evidence-eligible chunks only
       -> POST /embed (mode="document") -> embedding stored in chunks (chunks_vector)
  -> Ask: plan -> validate/approve queries -> retrieve (hybrid + weighted RRF; optional rerank + gate)
       -> LLM draft -> deterministic verifier -> answer
```

### 3.4 Chunking methods

| Method | Behaviour | Page boundary |
|---|---|---|
| `structure_v3` (default) | `rec` (recommendation statement), `child` (sentence-packed paragraph group), `table` (row group with repeated header + `tableContext`), `parent` (subsection context container, never embedded/retrieved) | May span pages unless `pageByPage=true` |
| `whole_page` | One chunk per page; split within the page only if it exceeds the tokenizer cap | Page-local |
| `related_pages` | Consecutive pages sharing the same section merged while under the token cap | Multi-page by section |
| `tokenizer` | Sentence-aligned sliding windows over the document stream with optional overlap | Cross-page |

All four are deterministic, table/figure aware, tokenizer-sized against the embedder limit (`embedder_limit − header reserve`), produce `chunkerVersion="3"`, and are annotated by the evidence-eligibility classifier.

### 3.5 Current live retrieval/generation configuration (per README, Dec 2026)

- **Embedding:** `qwen3_embedding_0_6b` (`Qwen/Qwen3-Embedding-0.6B`, 1024-d), `EMBEDDING_INCLUDE_HEADER=false`.
- **Retrieval:** Finalist 2 — weighted RRF (`w=0.6, k=20`), hybrid vector + text search, `RERANK_CANDIDATE_LIMIT=20`.
- **Reranker:** `bge_reranker_large` configured but **OFF live** (`RERANKER_ENABLED=false`); when enabled, 3-zone top-5 gate: `<0.15` reject, `0.15–0.80` gray, `≥0.80` pass.
- **LLM generation:** external OpenAI-compatible provider pointed at Groq (`https://api.groq.com/openai/v1`), models discovered live from `/v1/models`, saved per workspace (`openai/gpt-oss-120b` in main workspaces).
- **Verifier:** live `.env` runs `VERIFIER_ENABLED=false` (research mode). Safety defaults `VERIFIER_LOCKED=true`, `MIN_QUOTE_MATCH=0.88`, `PHI_REDACTION_ENABLED=true`, `SEMANTIC_GATE_ENABLED=true` remain set. Set `VERIFIER_ENABLED=true` for real use.
- **Semantic enrichment:** off (`CHUNK_SEMANTIC_ENABLED=false`).
- **Parent expansion:** off (`PARENT_EXPANSION=false`).

---

## 4. App startup flow (detailed)

### 4.1 Compose topology and ordering

```text
docker compose --env-file .env -f infra/docker-compose.yml \
  [-f infra/docker-compose.gpu.yml] up -d --build

  mongo (mongodb-atlas-local:preview, 127.0.0.1:27017)
    volumes: mongo_db:/data/db, mongo_config:/data/configdb, mongo_mongot:/data/mongot
    healthcheck: mongosh ping every 10s (12 retries)
        │
  redis (redis:7-alpine, 127.0.0.1:6380→6379)
    healthcheck: redis-cli ping every 5s
        │  (api + worker wait for BOTH healthy)
        ├── api    build ../services/api, 127.0.0.1:8000→8000
        │     env overrides: MONGODB_URI→mongo:27017, REDIS_URL→redis:6379/0,
        │     UPLOAD_DIR=/data/uploads, SMTP_HOST=mailpit, WEB_ORIGIN=http://localhost:5173,
        │     COLAB_BASE_URL=${COLAB_DOCKER_BASE_URL:-http://host.docker.internal:8100},
        │     COLAB_TOKEN=${LOCAL_INFERENCE_TOKEN:-change-me}
        │     healthcheck: urllib GET http://localhost:8000/health every 15s
        ├── worker  same image, command ["arq", "app.workers.settings.WorkerSettings"]
        │     same Mongo/Redis/upload/inference env, shares uploads volume
        ├── web     build ../apps/web, 127.0.0.1:5173→5173
        │     VITE_API_BASE=/api/v1, VITE_PROXY_TARGET=http://api:8000
        ├── mailpit (127.0.0.1:8025 UI, 1025 SMTP)
        └── bootstrap  one-shot ["python", "-m", "app.bootstrap.indexes"]
              depends_on mongo healthy, restart: "no"

  Optional overlay infra/docker-compose.gpu.yml:
    inference  build context=.. dockerfile=services/inference/Dockerfile, gpus: all
               USE_VLLM=false, MAX_LOADED_MODELS=${MAX_LOADED_MODELS:-2},
               INFERENCE_TOKEN=${LOCAL_INFERENCE_TOKEN:-change-me},
               HF_HOME=/root/.cache/huggingface, 127.0.0.1:8100→8000
               volume ${HF_CACHE_DIR:-model_cache}:/root/.cache/huggingface
               healthcheck: GET /health with X-Inference-Token, start_period 60s
    api / worker: COLAB_BASE_URL=http://inference:8000 + same HF cache mount
                  (so the transformers tokenizer loads offline for real token counts)
```

**Startup commands:**

```powershell
Copy-Item .env.example .env                       # set JWT_SECRET, EXTERNAL_LLM_API_KEY, LOCAL_INFERENCE_TOKEN
docker compose --env-file .env -f infra/docker-compose.yml -f infra/docker-compose.gpu.yml up -d --build
docker compose --env-file .env -f infra/docker-compose.yml run --rm bootstrap   # if mongot was not ready yet
```

**URLs:** app `http://localhost:5173` · API docs `http://localhost:8000/docs` · health `http://localhost:8000/health` · Mailpit `http://localhost:8025` · inference `http://127.0.0.1:8100`.

### 4.2 API process startup (`services/api/app/main.py` lifespan)

On first request / server start, the FastAPI `lifespan` runs in this exact order:

1. `configure_logging()` — structured logging setup.
2. `settings.validate_runtime()` — outside dev (`ENV` not in `dev/development/local/test`): requires strong `JWT_SECRET` (not `dev-…`, ≥32 chars), `SameSite=None` only with `COOKIE_SECURE=true`, `VERIFIER_LOCKED=true`, and a resolved `MIN_RERANK`. Always: `0.88 ≤ MIN_QUOTE_MATCH ≤ 1.0`, `EMBEDDING_DIM > 0`.
3. `setup_telemetry(app)` — optional OpenTelemetry (no-op when `OTEL_ENABLED=false`).
4. `await wait_for_mongo()` — admin `ping`, up to 10 attempts × 2 s; raises `RuntimeError` if unreachable.
5. `db = get_db()` — `AsyncMongoClient(settings.mongodb_uri)[settings.mongodb_db]`; DB name defaults to `clinical_rag`.
6. `await ensure_regular_indexes(db)` — creates all B-tree indexes (users email unique, memberships `(workspaceId,userId)` unique, refresh/email token TTL indexes, documents, document_pages `(documentId,page)` unique, chunks `(documentId,chunkIndex)` unique + workspace/indexStatus/documentId, configs `(workspaceId,version)` unique + one-published-config partial unique index, rules, test_cases, runs incl. sparse `idempotencyKey`, jobs, workspace_settings, audit_events, conversations, messages, proposals, document_glossaries, conversation_memory) and applies warn-only JSON-schema validators (`collMod`, `validationAction: "warn"`). It also archives duplicate published configs.
7. `await ensure_schema(db)` — idempotent data migrations guarded by `schema_meta._id="schema"`; `SCHEMA_VERSION = 2` backfills lifecycle defaults (`documentType`, `version`, `publicationDate`, `supersedes`, `supersededBy`, `superseded`) on documents and `documentType`/`superseded` on chunks.
8. `await init_pool()` — ARQ/Redis pool. **Redis may be unavailable; the API still starts and job enqueue returns 503 until Redis is reachable.**
9. Logs `api_started`.
10. Middleware/route setup (module import time, before lifespan): slowapi rate limiter + `RateLimitExceeded` handler, `install_error_handlers`, CORS (`settings.web_origin` + `http://localhost:5173` + `http://127.0.0.1:5173`, credentials allowed), HTTP middleware that adds `X-Request-ID` and security headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`), catch-all 500 handler, aggregate router at `settings.api_prefix` (`/api/v1`), and `/health` at root.

**Shutdown:** `close_pool()` → `close_client()` → logs `api_stopped`.

**`GET /health`:** pings Mongo (2 s timeout) and Redis (2 s timeout); returns `{status: "ok"|"degraded", mongo, redis, version}`.

**Important nuance:** API/worker startup creates only **ordinary** indexes. Atlas vector/search indexes (`chunks_vector`, `chunks_search`) are created by the one-shot `bootstrap` (`ensure_all_indexes` → `ensure_vector_index` + `ensure_text_index`, waiting until queryable, `VECTOR_INDEX_WAIT_SECONDS`). The vector index can also be created lazily by `indexing.index_document` when `AUTO_CREATE_VECTOR_INDEX=true` (default), and is recreated automatically if `numDimensions` changes.

### 4.3 Worker startup (`services/api/app/workers/settings.py` + `tasks.py:516-529`)

`WorkerSettings`:
- `functions`: `parse_document_task`, `profile_document_task`, `chunk_document_task`, `chunk_qa_task`, `semantic_chunk_task`, `index_document_task`, `analyze_run_task`
- `cron_jobs`: `retention_task` at 03:15 UTC daily
- `max_jobs=2`, `job_timeout=900`, `keep_result=3600`, `health_check_interval=30`, `max_tries=2`, `allow_abort_jobs=True` (enables cancel via `arq:abort`)
- `redis_settings = RedisSettings.from_dsn(settings.redis_url)`

`startup(ctx)`: `setup_telemetry()` → `wait_for_mongo()` → `get_db()` → `ensure_regular_indexes(db)` → `ensure_schema(db)` → stores `ctx["db"]` and `ctx["inference"]` → logs `worker_started`.
`shutdown(ctx)`: `close_client()`.

### 4.4 Bootstrap (`services/api/app/bootstrap/indexes.py`)

`python -m app.bootstrap.indexes`:
`configure_logging()` → `wait_for_mongo()` → `get_db()` → `ensure_all_indexes(db)` (regular indexes → vector index → text index) → `ensure_schema(db)` → prints "Indexes are ready."
If `mongot` is still starting, vector index creation may fail or the queryable wait may time out — rerun the bootstrap. (`Index ... did not become queryable` is the documented symptom.)

### 4.5 Frontend startup

- Dev: `cd apps/web && npm install && npm run dev` → Vite on `:5173`, proxy `/api` → `VITE_PROXY_TARGET` or `http://localhost:8000` (`changeOrigin: true`).
- Compose: web container builds and runs Vite with `VITE_PROXY_TARGET=http://api:8000`.
- Scripts: `dev`, `build` (`tsc --noEmit && vite build`), `preview`, `lint` (`tsc --noEmit`), `test` (`vitest run`).

### 4.6 Inference server startup

- **Option A — Docker GPU container (recommended):** `infra/docker-compose.gpu.yml` builds `services/inference/Dockerfile` (`pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime` + `sentence-transformers==4.1.0`, `transformers==4.57.6`), `gpus: all`, `USE_VLLM=false`, port `127.0.0.1:8100→8000`, healthcheck on `/health` with token. Models load lazily on first request; `MAX_LOADED_MODELS=2` keeps Qwen3-Embedding-0.6B + bge-reranker-large resident within 4 GB VRAM. Do **not** run the host-native server simultaneously.
- **Option B — host-native:** `INFERENCE_TOKEN=… USE_VLLM=false PORT=8100 HF_HOME=… python services/inference/server.py`; containers reach it at `host.docker.internal:8100`.
- **Option C — Colab notebook:** `services/inference/ClinicalRAG_Inference.ipynb` + tunnel URL in `COLAB_DOCKER_BASE_URL` / `COLAB_BASE_URL` with matching token.
- **No GPU at all:** `scripts/dev_fake_inference.py` implements the contract deterministically for plumbing tests (not a clinical model).

### 4.7 Host-native dev without Docker (API/worker/web)

```powershell
# API
cd services/api
python -m venv .venv
.\.venv\Scripts\pip install -e ".[dev]"
.\.venv\Scripts\uvicorn app.main:app --reload --port 8000
# Worker
.\.venv\Scripts\arq app.workers.settings.WorkerSettings
# Web
cd apps/web; npm install; npm run dev
```

Still requires MongoDB (standalone `mongodb/mongodb-atlas-local:preview` container shown in README) and Redis.

### 4.8 Startup failure modes (from README troubleshooting)

| Symptom | Cause / fix |
|---|---|
| `Index ... did not become queryable` | `mongot` still starting; wait and rerun `bootstrap`; ensure `/data/mongot` volume mounted |
| Inference 401 / `Invalid inference token` | Token mismatch: server `INFERENCE_TOKEN` must equal `LOCAL_INFERENCE_TOKEN`; run Compose from repo root with `--env-file .env` (otherwise `${LOCAL_INFERENCE_TOKEN}` falls back to `change-me`) |
| `Vector search failed` | `chunks_vector` missing, `EMBEDDING_DIM` ≠ active profile dimension (live 1024), or chunks not `indexed` |
| External LLM option disabled / empty model list | `EXTERNAL_LLM_API_KEY` missing; restart `api`/`worker`; click Refresh models (no static fallback list) |
| Groq HTTP 400 `chat_template_kwargs` | Keep `EXTERNAL_LLM_DISABLE_THINKING=false` for Groq; provider auto-retries once without it |
| Groq HTTP 429 | Free tier 8K TPM; profiler retries 3× honoring hint, Ask surfaces 429 |
| Profile `fallback` | Check `planError` (429/413/404, wrong model); fix provider/model, click Re-profile |
| Ask returns "not covered" | Accept chunks and click Index accepted |

---

## 5. Test DB and testing strategy (detailed)

### 5.1 Two layers — do not confuse them

| Layer | DB used | Command | What runs |
|---|---|---|---|
| **Unit / contract suite** | **None** — no Mongo, no Redis, no network | `python -m pytest` in `services/api` | ~84 test files; pure functions + in-memory fake collections; strict xfails pin verifier gaps |
| **Integration job (CI)** | **`clinical_rag_ci`** on real Atlas Local + Redis | `.github/workflows/ci.yml` job `integration` | Bootstrap → API → worker → fake inference → `scripts/live_test.py` → `scripts/atlas_evidence_integration.py` → `docker compose down -v` |
| **Dev database** | **`clinical_rag`** (default `MONGODB_DB`) | Compose stack / live test guide | Curated 6-guideline "ICU Guideline Corpus" workspace; dev inspector upload previews also land here (delete afterwards) |

### 5.2 Unit test setup — why no database is touched

`services/api/tests/conftest.py` only sets dummy environment variables so `Settings` imports cleanly:

```python
ENV=test
JWT_SECRET=test-secret-that-is-long-enough-for-tests-123456
MONGODB_URI=mongodb://localhost:27017
REDIS_URL=redis://localhost:6379/0
LLM_PROVIDER=colab
COLAB_BASE_URL=http://localhost:8100
COLAB_TOKEN=test-token
AUTO_VERIFY_EMAIL=true
SMTP_HOST=log
```

`MONGODB_DB` is not set (code default `clinical_rag`), **but no test file imports `get_db`, `AsyncMongoClient`, or `MongoClient`** (verified by grep across `tests/test_*.py`). Instead:
- Route/service tests inject in-memory fakes: `_DB` / `_Coll` (subclass of `_MemCollection`) from `tests/test_dev_llm_inspector.py` and `tests/test_job_cancel.py`; `test_indexes.py` uses a `FakeCursor`.
- Pure-Python tests cover chunking (`chunk_units`, `chunker`, `page_chunkers`, `page_by_page_chunking`), verifier, facts, pipeline prompts, PHI redaction, config/env sync (`test_env_example.py`), tenant-scoping AST guard, etc.

Therefore `pytest` runs on a laptop with no MongoDB, no Redis, and no GPU — provided dependencies are installed.

**Recommended env when running the suite (README):** `VERIFIER_ENABLED=true`, `ASSISTANT_ENABLED=false`, and if the repo `.env` uses Qwen3, `EMBEDDING_PROFILE=pubmedbert_msmarco` so baseline profile tests see their default. Note: the verifier is designed to be code-only; 12 strict xfails intentionally pin the known verifier gaps (P0-2/P0-3/P0-6) — do not edit tests or lower `MIN_QUOTE_MATCH` (floor 0.88).

### 5.3 Integration test DB (`clinical_rag_ci`) — CI job `integration`

```yaml
env:
  MONGODB_URI: mongodb://root:change-me@localhost:27017/?authSource=admin&directConnection=true
  MONGODB_DB: clinical_rag_ci
  REDIS_URL: redis://localhost:6379/0
  COLAB_BASE_URL: http://localhost:8100
  COLAB_TOKEN: local-test-token
  INFERENCE_TOKEN: local-test-token
  UPLOAD_DIR: ./data/uploads
  JWT_SECRET: ci-only-secret-not-for-production
  PHI_REDACTION_ENABLED: "true"
  REQUIRE_EMAIL_VERIFICATION: "false"
  VECTOR_INDEX_WAIT_SECONDS: "300"
  WEB_ORIGIN: http://localhost:5173
```

Steps:
1. `docker compose -f infra/docker-compose.yml up -d --wait mongo redis`
2. Start fake inference: `uvicorn scripts.dev_fake_inference:app --host 127.0.0.1 --port 8100`, wait for `/health` with token.
3. `python -m app.bootstrap.indexes` (creates regular + vector + text indexes in `clinical_rag_ci`).
4. Start API (`uvicorn app.main:app --port 8000`) and worker (`arq app.workers.settings.WorkerSettings`) in background; wait for `/health`.
5. `python scripts/live_test.py --base-url http://127.0.0.1:8000/api/v1`
6. `python scripts/atlas_evidence_integration.py`
7. `docker compose ... down -v` — wipes Mongo, Redis, uploads, model cache (test DB disappears with the volume).

`scripts/live_test.py` is self-contained: it registers/logs in a demo user (`demo@clinicalrag.app`), creates a workspace ("Live Verification Demo"), generates a synthetic PDF (`make_pdf`), uploads → parses → chunks → accepts → indexes, runs an analysis, and checks cross-tenant isolation with a second HTTP client. Options include `--base-url`, `--email`, `--password`, `--workspace`, `--full-case`, `--model`. It writes to whichever DB the API is pointed at — in CI that is `clinical_rag_ci`, never `clinical_rag`.

Other DB-pointing utilities:
- `MONGODB_DB` env var (all API/worker/scripts read it via `Settings` or `os.getenv`).
- `scripts/chunk_audit.py --db <name>` and `scripts/evidence_backfill.py --db <name>` (override `MONGODB_DB`).
- `scripts/reindex.py`, `scripts/rebuild_pipeline.py` default to `clinical_rag`.
- `scripts/atlas_evidence_integration.py` uses `settings.mongodb_db` directly.

### 5.4 Test/check commands

```powershell
# Backend
cd services/api
python -m pytest
python -m pytest tests\test_env_example.py tests\test_job_cancel.py tests\test_profile_rate_limit.py
python -m ruff check app tests
python -m mypy app

# Frontend
cd apps/web
npm test          # vitest run (11 tests)
npm run lint      # tsc --noEmit
npm run build     # tsc --noEmit && vite build
```

CI jobs: `backend` (ruff, mypy, pytest on Python 3.12), `frontend` (tsc, vitest, build on Node 22), `integration` (Atlas Local + Redis + fake inference + API + worker + live tests).

### 5.5 Local machine findings (this review)

- `services/api/.venv/pyvenv.cfg`:
  - `home = C:\Users\pc\AppData\Local\Programs\Python\Python312`
  - `version = 3.12.10`, created from `C:\Users\pc\Documents\Default Project\clinical-rag-platform\services\api\.venv`
  - That interpreter does **not** exist on this machine; running `.\.venv\Scripts\python.exe -m pytest` fails immediately with `No Python at '"C:\Users\pc\AppData\Local\Programs\Python\Python312\python.exe'`.
- Available on PATH: **Python 3.13.14** (`C:\Users\abdom\AppData\Local\Programs\Python\Python313\python.exe`). `pyproject.toml` declares `requires-python = ">=3.12"`, so 3.13 is permitted; CI still uses 3.12.
- Stale `__pycache__/*.cpython-313.pyc` files exist under `services/api/app/core`, suggesting a 3.13 run occurred previously.
- A separate working venv exists at `D:/clinical-rag-platform/.venvs/inference` (torch/sentence-transformers) for the local inference server — unrelated to the API test venv.
- **To run the backend suite locally:** create a fresh venv with 3.12 (preferred, matches CI) or 3.13, `pip install -e ".[dev]"`, then run pytest with the env overrides from §5.2. Docker Desktop is installed on this PC but the daemon was off in the prior session, so the CI-style integration path would need Docker running.

---

## 6. Current gaps, risks and inconsistencies

1. **Verifier accuracy (Phase 2, strict xfails).** P0-2: numbers are checked but drug/route/frequency/duration/population atoms are not checked per item (support as low as 50%). P0-3: scope/negation/condition lexicon is narrow. P0-6: strength escalation (`suggest` → `must`) not caught. Passing the gate is not proof of clinical correctness.
2. **Research-mode live config.** Live `.env` has `VERIFIER_ENABLED=false` (raw LLM drafts returned, semantic gate and composer audit bypassed). Must be set `true` + restart `api`/`worker` for any real use.
3. **Reranker disabled live.** `RERANKER_ENABLED=false` skips bge rerank + 3-zone gate; retrieval keeps RRF order. Speed-mode (Quick/Moderate/Thinker) has been removed.
4. **Intentional failing test.** `test_split_assignment_is_deterministic_and_matches_committed_gold` expects dev ratio 0.65–0.75 but E5 added 73 dev-only synthetic questions (`153/187 = 0.818`). Tests were intentionally not edited; needs an owner decision.
5. **Documentation drift.** `ACTIVE_RUNTIME.md` still describes inference as `services/Untitled11_enhanced.ipynb` and calls `services/inference/` "legacy", while README and `infra/docker-compose.gpu.yml` use `services/inference/server.py` + `Dockerfile` as the active GPU container (the Colab notebook under `services/inference/` is the Colab path). Also `ACTIVE_RUNTIME.md` bootstrap section omits `--env-file .env`. Worth reconciling so new operators are not misled.
6. **Broken local API venv.** See §5.5 — must be recreated before any local pytest/ruff/mypy run.
7. **Known product limits.** No OCR stage (image-only PDFs fail parsing); no email invitations; SSE is status/progress not token streaming; Atlas Local is dev-only; raw conversation titles/messages/memory/run `inputText`/audit details remain unredacted in MongoDB (egress is redacted); `audit_events` mutable by DB operators; not HIPAA-certified, no HIPAA claim.
8. **Page-by-page caveats.** Only applies to `structure_v3`; rebuild replaces chunks so re-indexing is required; default remains `false` (cross-page units still allowed by default); `chunkerVersion` stays `"3"` so retrieval cannot distinguish page-by-page units by version alone (metadata `pageByPage` / `planStrategy` carries the signal).

---

## 7. Recommended next steps

1. **Fix the local API venv** (fresh Python 3.12 or 3.13 venv + `pip install -e ".[dev]"`), then run `pytest`, `ruff`, `mypy` to confirm the 600/12/1 status locally.
2. **Reconcile `ACTIVE_RUNTIME.md` with README/compose** (inference path, bootstrap command, chunking methods list including `pageByPage`).
3. **Decide the E5 dev-ratio invariant** (test-owner decision; do not silently edit the test).
4. **For real clinical use:** set `VERIFIER_ENABLED=true`, consider `RERANKER_ENABLED=true`, and keep `INFERENCE_MODE=on_prem` if PHI must not leave the environment.
5. **Phase 2 verifier work** on P0-2/P0-3/P0-6 (atom-level support, scope/negation lexicon, strength escalation), then frozen 34-question test split with `--final` + explicit approval.
6. **If page-by-page becomes the default for some document types**, add a document-level indicator/badge on `DocumentsPage` and document the re-index step in the review UI (currently only the plan page explains it).

---

## 8. Quick reference

**Ports:** 5173 web · 8000 API · 27017 Mongo · 6380 host Redis (6379 in compose) · 8025/1025 Mailpit · 8100 inference.

**Key endpoints (prefix `/api/v1/workspaces/{ws}`):** `POST/GET/PATCH documents`, `POST /documents/{id}/parse|chunk|index|profile|chunk-qa`, `PATCH /documents/{id}/profile`, `PATCH /documents/{id}/chunking-plan`, `POST /analyze/plan`, `POST /analyze/retrieve`, `POST /analyze`, `POST /jobs/{id}/cancel`, dev inspector under `/dev/llm-inspector/*` (only when `DEV_LLM_INSPECTOR_ENABLED=true` and `ENV` non-production).

**Key files:** `services/api/app/main.py` · `app/core/config.py` · `app/db/{mongo,indexes,migrations}.py` · `app/bootstrap/indexes.py` · `app/workers/{settings,tasks}.py` · `app/rag/{chunker,chunk_units,page_chunkers,evidence_eligibility,pipeline}.py` · `app/services/{documents,document_profile,chunking,indexing,analysis,inference}.py` · `app/api/v1/documents.py` · `apps/web/src/pages/{DocumentsPage,DocumentPlanPage,ChunksPage,AskPage}.tsx` · `tests/conftest.py`, `tests/test_page_by_page_chunking.py`, `tests/test_dev_llm_inspector.py`.

**Reference docs:** `README.md` (full technical reference), `ACTIVE_RUNTIME.md` (runtime map — partly stale, see §6), `docs/STATE.md` (latest work log), `docs/LIVE_TEST.md`, `docs/safety-audit.md`, `docs/chunking/DECISION.md`.
