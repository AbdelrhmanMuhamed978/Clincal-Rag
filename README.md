# Clinical RAG Platform v2

> **Research prototype. Not validated. Do not use with patient data or for clinical decisions.**

A local-first, configurable clinical guideline assistant. The intended design is
**code-verified citations**; the Phase 0.6 audit found reachable paths where that
guarantee does not hold yet (see [Known gaps](#known-gaps)).

The LLM plans and drafts. Deterministic Python is meant to be the only admission
path: it checks each recommendation against a verbatim quote from a retrieved
source before it is shown. Where that gate runs, unsupported statements are
rejected and problems with no verified answer are reported as **not covered**.
The audit documents where the gate is bypassed or weakened; do not assume every
displayed statement has passed it.

---

## Stack

| Layer | Technology |
|---|---|
| Frontend | React 19, Vite, TypeScript, React Router 7, TanStack Query, Tailwind CSS 4, Radix/shadcn-style components |
| Backend | Python 3.12, FastAPI, Pydantic v2, PyMongo async |
| Database | MongoDB Atlas Local (dev) / Atlas or self-managed MongoDB + `mongot` (prod) |
| Jobs | ARQ + Redis |
| PDF | PyMuPDF |
| Auth | Backend JWT: Argon2id + rotating refresh cookie |
| Inference | Colab by default (`/embed`, `/rerank`, `/generate`); optional external OpenAI-compatible LLM for generation |
| Tests | pytest, ruff, mypy, TypeScript, Vite build |

---

## Architecture

```text
React SPA (apps/web)
  -> FastAPI (services/api)
       -> MongoDB clinical_rag
            users, workspaces, documents, pages, chunks + embeddings,
            configs, rules, tests, runs, jobs
            chunks_vector ($vectorSearch) + optional chunks_search ($search)
       -> ARQ worker + Redis
            parse, chunk, index, analyze
       -> Inference provider
            Colab (default): /embed, /rerank, /generate
            External LLM (optional): generation only
```

Colab is a **stateless model server**. It has no MongoDB, no PDF parsing, no chunking and no business logic. If Colab is down, auth, uploads, review and browsing still work; only AI features degrade.

---

## Quick start (Docker)

### Prerequisites

- Docker Desktop with the WSL2 backend on Windows
- A Cloudflare-tunnelled Colab notebook (or a local GPU/CPU inference option)

### 1. Configure

```powershell
Copy-Item .env.example .env
```

Generate a strong JWT secret and put it in `.env`:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

### 2. Pull MongoDB Atlas Local

```powershell
docker pull mongodb/mongodb-atlas-local:preview
```

The image contains `mongod` + `mongot`, so `$vectorSearch` and `createSearchIndex` work locally. It is for development/testing only (single node, no HA).

Connection string used by Compose:

```text
mongodb://root:change-me@mongo:27017/?authSource=admin&directConnection=true
```

### 3. Start the stack

```powershell
docker compose -f infra/docker-compose.yml --env-file .env up --build
```

Services:

| URL | Service |
|---|---|
| http://localhost:5173 | React app |
| http://localhost:8000/docs | FastAPI OpenAPI |
| http://localhost:8000/health | API health |
| http://localhost:8025 | Mailpit (verification/reset emails) |
| localhost:27017 | MongoDB Atlas Local |
| localhost:6380 | Redis (container; native Redis may already use 6379) |

The one-shot `bootstrap` service creates ordinary indexes and the `chunks_vector` index. If it fails because `mongot` is not ready yet, run it again:

```powershell
docker compose -f infra/docker-compose.yml --env-file .env run --rm bootstrap
```

### 4. Create an account

Open http://localhost:5173 and register. Locally `REQUIRE_EMAIL_VERIFICATION=false`, so writes are enabled immediately. If you set it to `true`, the verification link appears in Mailpit at http://localhost:8025.

### 5. Start Colab inference

1. Upload/clone this repository into Colab.
2. Open `services/inference/ClinicalRAG_Inference.ipynb`.
3. Set a strong `INFERENCE_TOKEN` in the notebook.
4. Run the cells. The notebook starts vLLM + PubMedBERT + the BGE reranker and prints a Cloudflare URL.
5. Put the URL and token in `.env`:

```env
LLM_PROVIDER=colab
COLAB_BASE_URL=https://your-tunnel.trycloudflare.com
COLAB_TOKEN=the-same-token
```

6. Restart the API and worker:

```powershell
docker compose -f infra/docker-compose.yml --env-file .env restart api worker
```

### 6. Use the workflow

```text
Upload PDF
  -> parse (PyMuPDF) + LLM chunking plan (kept across profiling outages)
  -> deterministic chunking + optional LLM semantics/population per chunk
  -> review / accept chunks
  -> index accepted chunks (PubMedBERT embeddings -> Atlas)
  -> Ask -> plan -> retrieve -> rerank -> draft -> verify
```

Metadata edited after upload (**Documents -> Metadata**, including profile suggestions) is copied to every chunk at once, so citation labels, draft/superseded handling and retrieval filters change without re-embedding. A failed indexing run records its error; provider outages (429/5xx/timeout) are marked retryable and can be retried from the document card.

The **Ask** screen shows:

- verified recommendations
- exact quotes
- source label, section, page and strength
- DRAFT badges when draft guidelines are explicitly enabled
- patient-specific rule notes
- rejected statements separately
- “not covered” problems
- warnings and disclaimer

---

## Local inference instead of Colab

### NVIDIA GPU (Docker/WSL2)

```powershell
docker compose -f infra/docker-compose.yml --env-file .env --profile gpu up --build
```

Set in `.env`:

```env
COLAB_BASE_URL=http://inference:8000
COLAB_TOKEN=the-same-INFERENCE_TOKEN
USE_VLLM=true
```

Requirements: NVIDIA driver, Docker Desktop WSL2 GPU support, 12–16 GB VRAM recommended. A T4 uses `GPU_MEMORY_UTILIZATION=0.8` in this repo (Qwen3-4B weights + KV cache); on smaller GPUs reduce `MAX_MODEL_LEN` or use a smaller reranker.

### CPU only (Ollama)

Run Ollama on the host and set in `.env`:

```env
USE_VLLM=false
OLLAMA_BASE_URL=http://host.docker.internal:11434
OLLAMA_MODEL=qwen3:4b
COLAB_BASE_URL=http://inference:8000
COLAB_TOKEN=the-same-INFERENCE_TOKEN
```

Start the inference profile. Embeddings and reranking run locally through sentence-transformers; generation goes to Ollama. CPU generation is slow; this is suitable for demos and single-user use.

---

## External LLM option

The external LLM is a **generation-only** provider. Retrieval still uses Colab embeddings and reranking so there is one vector index and one dimension.

Set on the server:

```env
EXTERNAL_LLM_BASE_URL=https://api.openai.com/v1
EXTERNAL_LLM_API_KEY=sk-...
EXTERNAL_LLM_MODEL=gpt-4.1-mini
EXTERNAL_LLM_MODELS=gpt-4.1-mini,gpt-4.1,gpt-4o-mini
```

Restart `api` and `worker`, then choose **External LLM** in workspace **Settings** or on the **Ask** screen. The provider and model are recorded on every run. API keys never reach the browser. If Colab is offline, external generation alone cannot retrieve sources.

---

## Groq option

Groq is a second generation-only provider that speaks the OpenAI chat-completions API. Retrieval still uses Colab embeddings and reranking.

Set on the server:

```env
GROQ_BASE_URL=https://api.groq.com/openai/v1
GROQ_API_KEY=gsk_...
GROQ_MODEL=openai/gpt-oss-120b
GROQ_MODELS=openai/gpt-oss-120b,openai/gpt-oss-20b,llama-3.3-70b-versatile
```

Restart `api` and `worker`, then choose **Groq** in workspace **Settings**, the **Ask** screen, or the assistant. The model list is read live from the provider's `GET /models` (cached five minutes); `GROQ_MODELS` only pins the preferred order and is the fallback when the provider is unreachable. `INFERENCE_MODE=on_prem` blocks Groq the same way it blocks the external LLM.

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
            {"type": "vector", "path": "embedding", "numDimensions": 768, "similarity": "cosine"},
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

Index building is asynchronous; the bootstrap waits until it is queryable. If you change the embedding model or dimension, update `EMBEDDING_MODEL`/`EMBEDDING_DIM`, create a new index, and re-index all chunks (`scripts/reindex.py`).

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

For GPU-less plumbing tests, `scripts/dev_fake_inference.py` implements the Colab contract deterministically. It is not a clinical model.

## Tests and checks

Backend:

```powershell
cd services/api
.\.venv\Scripts\python -m pytest
.\.venv\Scripts\python -m ruff check app tests
.\.venv\Scripts\python -m mypy app
```

Frontend:

```powershell
cd apps/web
npm run lint
npm run build
```

CI (`.github/workflows/ci.yml`) runs pytest, ruff, mypy, `tsc --noEmit`,
`vitest run`, `vite build`, plus an integration job with Atlas Local, Redis,
the API, the worker, fake inference and `scripts/live_test.py`.

Current backend suite covers:

- deterministic facts, derived scores, flags, drug normalisation
- rule evaluation from the database-shaped rule list
- verifier: fabricated quotes, altered numbers, and selected scope/strength
  cases; the audit lists 15 scope/condition misses and other synthetic repros
  the current suite does not catch
- deterministic chunking: verbatim slices, page boundaries, no cross-page merges
- password hashing, JWT round-trip, tampered token rejection
- role enforcement helpers; there is no repository-level tenant-isolation test
  yet (P1-2)
- OpenAPI contract paths

Integration tests against Atlas Local and Playwright E2E are the next layer; Docker is required for those.

---

## Configuration reference

| Variable | Purpose |
|---|---|
| `MONGODB_URI`, `MONGODB_DB` | Atlas Local/Atlas connection |
| `REDIS_URL` | ARQ queue |
| `JWT_SECRET` | Access token signing; use a strong random value |
| `ACCESS_TOKEN_MINUTES`, `REFRESH_TOKEN_DAYS` | Token lifetimes |
| `REQUIRE_EMAIL_VERIFICATION`, `AUTO_VERIFY_EMAIL` | Local vs production verification policy |
| `SMTP_*` | Mailpit locally; Resend/Postmark/SES in production |
| `UPLOAD_DIR`, `MAX_UPLOAD_MB` | PDF storage |
| `LLM_PROVIDER` | `colab` (default) or `external` |
| `COLAB_BASE_URL`, `COLAB_TOKEN` | Colab inference service |
| `EXTERNAL_LLM_*` | OpenAI-compatible generation provider |
| `EMBEDDING_MODEL`, `EMBEDDING_DIM` | Must match `chunks_vector` |
| `AUTO_CREATE_VECTOR_INDEX`, `VECTOR_INDEX_WAIT_SECONDS` | Vector index bootstrap |
| `HYBRID_SEARCH_ENABLED` | Adds Atlas Search + RRF; vector + rerank works without it |
| `MIN_RERANK`, `TOP_K`, `MAX_CHUNKS`, `QUERIES_PER_PROBLEM`, `MAX_PROBLEMS` | RAG defaults (published config can override) |
| `INCLUDE_DRAFT_DEFAULT` | Include draft guidelines by default |
| `CHUNK_MAX_TOKENS` | Deterministic chunk size |
| `CHUNK_SEMANTIC_ENABLED` | One-sentence LLM meaning + stated population per chunk (reranker only) |
| `INFERENCE_TOKEN`, `USE_VLLM`, `OLLAMA_BASE_URL` | Inference server |
| `INFERENCE_MODE` | `hybrid` (default) or `on_prem` (external LLM disabled) |
| `SEMANTIC_GATE_ENABLED` | NLI/LLM second gate (reject-only) |
| `VERIFIER_LOCKED` | Must be true outside development; verifier thresholds are environment-only and cannot be overridden per request or workspace |
| `MIN_QUOTE_MATCH` | Quote repair threshold; startup and verifier floor `0.88` |
| `ALLOW_ELLIPSIS_QUOTES` | Off by default. When on, an ellipsis quote is accepted only if the recommendation is itself a contiguous source quote |
| `ASSISTANT_ENABLED`, `ASSISTANT_WEB_SEARCH_ENABLED` | Assistant mode and its web-search tool; both off by default |
| `PHI_REDACTION_ENABLED`, `PHI_NER_ENABLED` | Identifier redaction before inference |
| `RETENTION_RUNS_DAYS`, `RETENTION_JOBS_DAYS`, `RETENTION_CONVERSATIONS_DAYS`, `RETENTION_AUDIT_DAYS` | Retention windows |
| `OTEL_ENABLED`, `OTEL_SERVICE_NAME`, `OTEL_OTLP_ENDPOINT` | OpenTelemetry traces/metrics (needs the `otel` extra) |

---

## Safety model

This is the intended design. The Phase 0.6 read-only audit marked most of these
`PARTIAL`; status labels below are its verdicts. See
[`docs/safety-audit.md`](docs/safety-audit.md) and [Known gaps](#known-gaps).

1. Every recommendation must cite a retrieved source. **PARTIAL** — the targeted
   induction/empiric fallback can append source sentences without verification
   (P0-4).
2. The quote must be a normalised verbatim substring of the cited source.
   **PARTIAL** — ellipsis-composite quotes pass (P0-1).
3. Every number in the recommendation must appear in the source, or be an exact
   unit conversion of a source number (`2 g` ↔ `2000 mg`). Cross-dimension
   changes (`500 mg` vs `500 mL`) are rejected as unit mismatches. **PARTIAL** —
   numbers are checked, but drug, route, frequency, duration and population
   atoms are not checked per item, and support may be as low as 50% (P0-2).
4. Wording must not be stronger than the source (`suggest` cannot become
   `must`). **PARTIAL** — the vocabulary misses `suggest` → `recommended` and
   `should` → `must` (P0-6).
5. Negations, populations, qualifiers and conditions must not be dropped or
   flipped (including pediatric-only quotes reused for adults and vice versa).
   **PARTIAL** — only a fixed lexicon is checked; the audit records 15 synthetic
   misses (P0-3).
6. Citation label, section, page, strength and draft status come from source
   metadata, never from the LLM. **ENFORCED.**
7. Rejected statements are shown separately; problems with no verified statement
   become “not covered”. **PARTIAL** — composer prose and fallback items are not
   entailment-checked before display (P0-4, P0-5).
8. Draft guidelines are excluded by default and marked DRAFT when explicitly
   included. **ENFORCED, NOT TESTED** at the query-construction level (I7).
9. Superseded guideline versions are excluded from retrieval and cannot be
   indexed. **PARTIAL** — exclusion relies on `indexStatus`, not the document
   `superseded` flag alone (P2-6).
10. The verifier is code-only and cannot be disabled by config. **PARTIAL** — it
    cannot be disabled, but not every answer path invokes it (P0-4).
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

## Known gaps

The Phase 0.6 audit found these open at the time of writing:

- **P0:** fallback verifier bypass (P0-4), composer prose without entailment
  checks (P0-5), 50% support with missing atom checks (P0-2), ellipsis-composite
  quotes (P0-1), narrow scope/condition lexicon (P0-3), strength escalation
  (P0-6).
- **P1:** assistant raw message/memory storage and nested log fields (outbound
  egress is redacted, I10 residual), 21 repository/worker
  queries lacking `workspaceId` (P1-2), incomplete audit coverage and an
  unaudited retention purge (P1-3).
- **P2:** unused `MIN_QUOTE_MATCH` / `VERIFIER_LOCKED` (P2-4), fail-open semantic
  gate capped at 30 items (P2-3), non-claim-level citation assignment (P2-1).

See [`docs/safety-audit.md`](docs/safety-audit.md) for evidence, synthetic
repros, query inventories, and the status after Phase 1A.

---

## Security notes

- Every workspace route checks membership and role; non-members receive 404 to avoid leaking existence. This is an API-layer check only: 21 repository/worker queries are not scoped by `workspaceId` (P1-2).
- Uploads are PDF-validated, size-limited and stored under a generated storage key. Filenames are reduced to a basename.
- Access tokens are short-lived and kept in memory; refresh tokens are HttpOnly, rotated and stored hashed.
- Colab requires `X-Inference-Token`; it must never be exposed without it.
- External LLM keys are server-side only.
- Do not expose MongoDB or Redis publicly.
- `INFERENCE_MODE=on_prem` keeps every request (prompts and PHI) on Colab/local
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
  to `RETENTION_*_DAYS`. Retention deletes old audit events without writing a
  purge event (P1-3).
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
Check that `chunks_vector` exists, `EMBEDDING_DIM` matches the model (768), and chunks have `indexStatus=indexed`.

**`Indexing failed`**
The document card shows the provider error. Outages (HTTP 429/5xx, timeout, connection error) are marked retryable; **Retry indexing** re-embeds only the chunks that are not indexed yet.

**Colab 401**
`COLAB_TOKEN` must match `INFERENCE_TOKEN` in the notebook.

**External LLM option disabled**
Set `EXTERNAL_LLM_API_KEY` on the server and restart the API. The browser never sees the key.

**Groq option disabled**
Set `GROQ_API_KEY` on the server and restart the API. The browser never sees the key.

**Upload parses but Ask returns “not covered”**
Index accepted chunks first. Review chunks, accept them, then click **Index accepted**.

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
services/inference Colab/local model server
infra              Docker Compose topology
```

[`ACTIVE_RUNTIME.md`](ACTIVE_RUNTIME.md) is the canonical map of modules and
startup commands. The Git baseline commit `legacy baseline before v2 migration`
preserves the original state.

---

## Current limitations

- Case analyses can take several minutes; single questions are usually under a minute.
- No email invitations; an owner adds an existing registered user by email.
- SSE carries status, progress and the final message; it is not token-by-token streaming.
- Atlas Local is development-only; production needs Atlas or self-managed `mongot`.
- External generation providers receive case and guideline text. Use
  `INFERENCE_MODE=on_prem` when PHI cannot leave the environment.
- This project is not a validated medical device and makes no HIPAA claim.
  **Do not use it with patient data or for clinical decisions.**
