# Architecture — Clinical RAG Platform v2

## Runtime components

```text
apps/web (React SPA)
  │  Bearer access token + HttpOnly refresh cookie
  ▼
services/api (FastAPI, port 8000)
  ├─ /api/v1/auth/*            register, login, refresh, verify, reset
  ├─ /api/v1/workspaces/*      documents, chunks, config, rules, tests
  ├─ /api/v1/workspaces/*/analyze
  ├─ /api/v1/workspaces/*/jobs/*
  ├─ ARQ enqueue + Mongo persistence
  ▼
MongoDB Atlas Local / Atlas
  ├─ users, workspaces, memberships, refresh_tokens, email_tokens
  ├─ documents, document_pages, chunks (+ embedding)
  ├─ configs, rules, test_cases, runs, jobs, workspace_settings
  ├─ chunks_vector  ($vectorSearch, 768 dims, cosine)
  └─ chunks_search  (optional Atlas Search for hybrid retrieval)
  ▲
  │  parse/chunk/index/analyze jobs
services/api worker (ARQ + Redis)
  │
  ▼
services/inference (Colab or local GPU/CPU)
  ├─ POST /embed      PubMedBERT
  ├─ POST /rerank     BGE reranker
  ├─ POST /generate   Qwen3-4B via vLLM or Ollama
  └─ GET  /health
```

## Ingestion flow

1. A user uploads a PDF to a workspace. The API validates the PDF signature and size, generates a storage key, writes the file to the upload volume, and creates a `documents` record with `status=uploaded`.
2. `POST /documents/{id}/parse` creates a Mongo `jobs` record and enqueues `parse_document_task`.
3. The worker extracts text page by page with PyMuPDF into `document_pages`. Page numbers are preserved for citations.
4. The deterministic chunker splits by headings and sentences, never rewrites text, validates each chunk against its page, and stores `chunks` as `pending`.
5. The user accepts, rejects, edits or merges chunks. Editing text resets `indexStatus` to `not_indexed`.
6. `POST /documents/{id}/index` enqueues `index_document_task`.
7. The worker ensures `chunks_vector` exists, batches accepted chunk text to `/embed`, and stores `embedding`, `embeddingModel`, `embeddingDim`, `contentHash`, `indexStatus=indexed` and `indexedAt`.
8. The document becomes `indexed`.

## Query flow

1. `POST /workspaces/{id}/analyze` creates a `runs` record and an ARQ job; it returns `{runId, jobId}`.
2. The worker loads the published config, workspace inference settings, reviewed rules, and the input text.
3. `facts.py` extracts values, derived scores, flags and medication classes deterministically.
4. The LLM plans problems and queries. Rule-detected problems are merged in so none are silently dropped. Plans that are not grounded in the case are discarded.
5. For each problem:
   - embed the query with Colab `/embed`
   - `$vectorSearch` on `chunks` with filters: `workspaceId`, `indexStatus=indexed`, and `guidelineStatus=final` unless drafts are explicitly enabled
   - optional Atlas Search lexical retrieval + reciprocal rank fusion
   - Colab `/rerank`
   - draft with the selected generation provider
6. `pipeline.py` verifies: verbatim quote, numbers, support ratio, strength escalation, qualifiers/negation/conditions, topic match.
7. Verified items, rejected items, not-covered problems, warnings and timings are persisted in `runs.result`.
8. The UI polls `GET /analyze/{runId}` (or consumes SSE at `/events`) and renders citations.

## Inference provider abstraction

- `InferenceService` owns two providers:
  - `ColabProvider` — generation + embeddings + reranking, protected by `X-Inference-Token`.
  - `ExternalLLMProvider` — generation only, OpenAI-compatible `/chat/completions`, server-side key.
- Embeddings and reranking always use Colab so there is one embedding dimension and one vector index.
- Workspace settings store `llm.provider` and `llm.model`.
- Every run records provider and model; a run never changes provider mid-flight.
- If Colab is offline, retrieval fails with a clear 503/error; the UI shows it. There is no silent fallback.

## Vector index

`chunks_vector` is created from code with PyMongo `SearchIndexModel` and `create_search_index`, not `create_index`. The definition declares:

- vector: `embedding`, 768 dimensions, cosine
- filters: `workspaceId`, `documentId`, `indexStatus`, `guidelineStatus`, `society`, `year`

Index creation is asynchronous. The bootstrap polls `list_search_indexes()` until `queryable`/`READY`. `AUTO_CREATE_VECTOR_INDEX` also makes the index job idempotently ensure it.

If the embedding model changes, create a new index with a new path/dimension, re-embed all chunks, and only then switch. Never mix dimensions in one index.

## Data model

| Collection | Purpose |
|---|---|
| `users` | Email, Argon2id hash, display name, verification |
| `workspaces` | Tenant boundary |
| `memberships` | `owner` / `editor` / `viewer` per workspace |
| `refresh_tokens` | Hashed rotating refresh tokens, TTL |
| `email_tokens` | Hashed verification/reset tokens, TTL |
| `documents` | Upload metadata, status, society, year, final/draft |
| `document_pages` | Page text, unique `(documentId, page)` |
| `chunks` | Verbatim text, review status, metadata, embedding, index status |
| `configs` | Versioned prompts/retrieval; draft → published → archived |
| `rules` | Deterministic patient rules |
| `test_cases` | Evaluation inputs and expected problem titles |
| `runs` | Input hash, provider/model, config version, result, timings |
| `jobs` | Durable job status/progress/error |
| `workspace_settings` | Inference provider/model |

## Safety and privacy

- Verification is code-only and locked. Configuration cannot disable it.
- Citation metadata comes from `chunks` metadata, not model output.
- Draft guidelines are excluded by default.
- Tenant filters are mandatory on every workspace query and vector search.
- Runs store the case text so queued analysis can execute. Treat the database as PHI-bearing in a real deployment.
- Do not log full case text or quotes in production logs.
- Local inference keeps data on the machine. Colab does not; de-identify or use an approved environment.
- Production requires TLS, backups, disk encryption, audit logging and an email/inference provider appropriate for the data.

## Failure behavior

| Failure | Behavior |
|---|---|
| Redis/ARQ down | Upload/review still work; parse/chunk/index/analyze return 503 |
| Colab down | Auth/upload/review/config work; retrieval/AI features fail with a clear message |
| External LLM down | Generation fails; retrieval still depends on Colab |
| Vector index missing | Index job fails with an instruction to run bootstrap |
| Mongo down | API startup fails fast; Docker healthcheck restarts |
| Embedding model mismatch | `index` fails with a dimension error; re-embed required |

## Local vs production

- **Local:** `mongodb/mongodb-atlas-local:preview` in Docker, Redis, FastAPI, ARQ, Vite, Mailpit. Atlas Local is single-node and development-only.
- **Production:** Atlas or MongoDB Community/Enterprise with `mongot`; managed Redis; object storage; TLS reverse proxy; GPU host (Modal/RunPod/on-prem) or a contracted inference provider. Colab is not a production SLA.
