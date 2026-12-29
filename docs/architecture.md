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
  ├─ /api/v1/workspaces/*/treatment-plans, /drug-dose-rules, /drugs/*
  ├─ /mcp                      native FastMCP server (10 read-only tools, JWT)
  ├─ ARQ enqueue + Mongo persistence
  ▼
MongoDB Atlas Local / Atlas
  ├─ clinical_rag: users, workspaces, memberships, refresh_tokens, email_tokens
  │    documents, document_pages, chunks (+ embedding)
  │    configs, rules, test_cases, runs, jobs, workspace_settings
  │    conversations, messages, conversation_memory, proposals, audit_events,
  │    treatment_plans
  │    chunks_vector  ($vectorSearch, EMBEDDING_DIM dims, cosine; 1024 for qwen3_embedding_0_6b)
  │    chunks_search  (Atlas Search BM25 for hybrid retrieval)
  └─ clinical_drugs (separate DB, DRUG_KB_ENABLED):
       drug_entities, drug_products, drug_monographs, drug_section_chunks,
       drug_dose_rules, drug_interactions, disease_plans, drug_calculators_meta,
       drug_ingest_manifest
       drug_sections_vector (1024-d) + drug_sections_search (BM25)
  ▲
  │  parse/chunk/index/analyze jobs
services/api worker (ARQ + Redis)
  │
  ▼
services/inference/server.py (local GPU) or Colab notebook
  ├─ POST /embed      qwen3_embedding_0_6b (1024-d) or PubMedBERT (768-d) profile
  ├─ POST /rerank     bge_reranker_large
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
5. For each problem (dual plane when `DRUG_KB_ENABLED=true`):
   - the plan carries editable `subQueries`, each tagged with a route:
     `guideline_rag`, `drug_section_rag`, `drug_dosing`, `ddi_check`,
     `local_product`, `checklist`, `calculator`;
   - guideline route: embed the query, `$vectorSearch` on `chunks` with filters
     `workspaceId`, `indexStatus=indexed`, `guidelineStatus=final` unless drafts
     are explicitly enabled, optional Atlas Search BM25, weighted RRF, `/rerank`;
   - drug routes: hybrid search on `clinical_drugs.drug_section_chunks`
     (weighted RRF 0.6/0.4), approved-dose-rule profile, DDI pair table + LXP
     cross-check, local products, 5MCC checklist, deterministic calculators;
     results are typed fields (`guidelineEvidence`, `drugSectionEvidence`,
     `drugSafetyChecks`, `checklistItems`, `calculatorResults`, `localProducts`)
     and are never merged into guideline evidence;
   - draft with the selected generation provider.
6. `pipeline.py` verifies: verbatim quote, numbers/units, support ratio ≥ 0.75,
   drug/route/frequency/duration atoms, scope/negation/condition rules, ordered
   strength scale, topic match. `plan_verifier.py` separately verifies drug/plan
   outputs (canonical entity ids, dose provenance, interactions, 5MCC
   separation, blocked safety gates, rule review state).
7. Verified items, rejected items, not-covered problems, typed drug fields,
   `gateStatus` (e.g. `reranker_disabled_uncalibrated` when reranking is off),
   warnings and timings are persisted in `runs.result`.
8. The UI polls `GET /analyze/{runId}` (or consumes SSE at `/events`) and renders citations.
9. `POST /workspaces/{id}/treatment-plans` runs the deterministic 12-step
   orchestrator (`app/rag/treatment_plan.py`) over supplied verified guideline
   items and the drug DB, verifies with `plan_verifier`, stores the draft in
   `treatment_plans`, and audits `treatment_plan.created`. The plan is always
   `draft_requires_review`.
10. `POST /workspaces/{id}/drug-dose-rules/{ruleId}/review` performs the audited
    `unreviewed → pharmacist_approved | rejected` transition (compare-and-set).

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

- vector: `embedding`, `EMBEDDING_DIM` dimensions (matches `EMBEDDING_PROFILE`: 768 for `pubmedbert_msmarco`, 1024 for `qwen3_embedding_0_6b`), cosine
- filters: `workspaceId`, `documentId`, `indexStatus`, `guidelineStatus`, `society`, `year`

The drug database has its own indexes created by `python -m app.bootstrap.drug_indexes`:
`drug_sections_vector` (1024-d, filters `drugId`, `source`, `sectionLabel`, `population`)
and `drug_sections_search` (BM25 over `text`, `canonicalName`, `conditionName`; filter
fields `drugId`, `source`, `sectionLabel`, `population`, `evidenceClass`,
`reviewStatus` mapped as `token` so `equals` filters work).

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
| `conversations`, `messages`, `conversation_memory` | Assistant conversations, messages and pinned facts |
| `proposals` | Reviewable corpus-change proposals |
| `audit_events` | Append-only audit log (helper-only writes; retention-protected summaries) |
| `treatment_plans` | Workspace-scoped deterministic plan drafts (`_id = planId`, always `draft_requires_review`) |

Separate drug database `clinical_drugs` (never written by guideline flows):
`drug_entities`, `drug_products`, `drug_monographs`, `drug_section_chunks`,
`drug_dose_rules`, `drug_interactions`, `disease_plans`, `drug_calculators_meta`,
`drug_ingest_manifest`.

## Safety and privacy

- Verification is code-only. `VERIFIER_ENABLED` (environment-only deployment switch, default true) can turn the deterministic verifier off for research runs; workspace/frontend settings cannot change verifier thresholds (`MIN_QUOTE_MATCH` floor `0.88` is enforced at startup).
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
