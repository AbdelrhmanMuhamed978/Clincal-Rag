# Active runtime map

> **Research prototype. Not validated. Do not use with patient data or for clinical decisions.**

This is the canonical map of what actually runs. `legacy/` is reference-only.
Settings are defined in `services/api/app/core/config.py`; `.env.example` is kept
in sync by `services/api/tests/test_env_example.py`.

## Components

| Component | Path | Responsibility |
|---|---|---|
| Web | `apps/web` | React 19 + Vite SPA: auth, documents, chunk review, plan, PDF viewer, Ask, Assistant, rules, tests, settings |
| API | `services/api` | FastAPI application, workspace RBAC, document/analysis/assistant APIs, SSE |
| Worker | `services/api/app/workers` | ARQ jobs: parse, profile, chunk, chunk QA, index, analyze; retention cron |
| Inference | `services/inference` | Stateless `/embed`, `/rerank`, `/generate`; vLLM or Ollama generation |
| Infrastructure | `infra/docker-compose.yml` | MongoDB Atlas Local, Redis, API, worker, web, Mailpit, bootstrap, optional GPU inference |

## Start locally

```powershell
# Full stack (API + worker + web + Mongo + Redis + Mailpit)
docker compose -f infra/docker-compose.yml up -d --build

# Apply indexes/schema and seed rules once
docker compose -f infra/docker-compose.yml run --rm bootstrap

# Open the app
# web:    http://localhost:5173
# API:    http://localhost:8000/docs
# health: http://localhost:8000/health
```

For backend-only development use Python 3.12+:

```powershell
cd services/api
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev]"
.\.venv\Scripts\python -m uvicorn app.main:app --reload --port 8000
.\.venv\Scripts\python -m arq app.workers.settings.WorkerSettings
```

For the frontend:

```powershell
cd apps/web
npm ci
npm run dev
```

Without a GPU, point inference at the deterministic fake server:

```powershell
$env:INFERENCE_TOKEN = "local-test-token"
python scripts/dev_fake_inference.py
```

## Important modules

### API and infrastructure

| Path | Purpose |
|---|---|
| `services/api/app/main.py` | Lifespan, indexes/schema, CORS, security headers, routers |
| `services/api/app/core/config.py` | Source of truth for all settings and runtime validation |
| `services/api/app/core/deps.py` | Authentication, workspace access, role checks |
| `services/api/app/core/security.py` | Argon2 passwords, JWT access tokens, opaque refresh tokens |
| `services/api/app/db/` | Mongo client, indexes, schema bootstrap/migrations |
| `services/api/app/workers/tasks.py` | ARQ task entry points and progress/status handling |
| `services/api/app/workers/settings.py` | ARQ queue, retries, cron (retention at 03:15 UTC) |
| `services/api/app/api/v1/` | REST and SSE endpoints; aggregate router in `router.py` |

### RAG and clinical safety

| Path | Purpose |
|---|---|
| `services/api/app/rag/pipeline.py` | Plan → retrieve → draft → deterministic verify → compose; the admission gate |
| `services/api/app/services/analysis.py` | `AtlasRetriever`, `AnalysisBackend`, run orchestration |
| `services/api/app/rag/chunker.py` | Deterministic, verbatim, page-bounded chunking |
| `services/api/app/services/chunking.py` | Chunk job, context headers, optional semantic summaries, glossary rebuild |
| `services/api/app/services/document_profile.py` | LLM-assisted document metadata + chunking plan (never rewrites text) |
| `services/api/app/services/indexing.py` | Embedding/index lifecycle for accepted chunks |
| `services/api/app/rag/units.py` | Unit-aware number checks for the verifier |
| `services/api/app/rag/case_snapshot.py` | Structured case extraction and confirmation |
| `services/api/app/rag/facts.py` | Deterministic vitals, labs, drug and rule extraction |
| `services/api/app/rag/semantic_gate.py` | Reject-only second entailment gate |
| `services/api/app/rag/phi.py` | PHI identifier redaction |
| `services/api/app/rag/guidelines.py` | Guideline-derived abbreviations and glossary |
| `services/api/app/rag/memory.py` | Pinned assistant conversation facts |
| `services/api/app/rag/model_registry.py` | Live model catalogue, reasoning levels, pricing |
| `services/api/app/rag/evaluation.py` | Retrieval evaluation metrics |

### Assistant and governance

| Path | Purpose |
|---|---|
| `services/api/app/services/assistant.py` | Streaming chat, conversation memory, tools, general-answer fallback |
| `services/api/app/services/proposals.py` | Reviewable corpus-change proposals; no direct mutations |
| `services/api/app/services/retention.py` | Retention enforcement for runs, jobs, conversations, audit events |
| `services/api/app/services/audit.py` | Append-only audit events |
| `services/api/app/services/inference.py` | Colab, external OpenAI-compatible, and Groq providers |

### Frontend

| Path | Purpose |
|---|---|
| `apps/web/src/App.tsx` | Routes |
| `apps/web/src/lib/api.ts` | Fetch wrapper, token refresh, SSE parser |
| `apps/web/src/pages/AskPage.tsx` | Case extraction/confirmation and analysis streaming |
| `apps/web/src/pages/AssistantPage.tsx` | Conversation UI, tool timeline, proposals |
| `apps/web/src/pages/DocumentsPage.tsx` | Upload, workflow status, jobs, metadata |
| `apps/web/src/pages/ChunksPage.tsx` | Chunk review, QA fixes, accept/index |
| `apps/web/src/components/PdfViewer.tsx` | PDF page rendering and highlight overlay |

## Data stores

- MongoDB collections: `users`, `refresh_tokens`, `email_tokens`, `workspaces`,
  `memberships`, `workspace_settings`, `documents`, `document_pages`, `chunks`,
  `document_glossaries`, `runs`, `jobs`, `configs`, `rules`, `test_cases`,
  `conversations`, `messages`, `conversation_memory`, `proposals`, `audit_events`.
- Redis: ARQ queue and cron.
- Uploads: `UPLOAD_DIR` (Compose volume).
- Atlas Vector Search index: `chunks_vector`; Atlas Search index: `chunks_search`.

## Safety invariants

These are the intended invariants. The Phase 0.6 read-only audit
([`docs/safety-audit.md`](docs/safety-audit.md)) found that several are only
partially enforced on reachable paths. Status labels below are the audit
verdicts, not aspirations.

1. The LLM drafts; deterministic code admits. **PARTIAL** — the main answer
   path calls the verifier, but the targeted induction/empiric fallback appends
   source sentences without `verify_item` (P0-4).
2. The semantic gate may only reject an already-verified item. **ENFORCED for
   visibility** — it can never admit; errors, timeouts, and items beyond the
   30-item cap mark the answer degraded and add `semantic check not applied to N
   items`. Judge accuracy is Phase 2 work.
3. Chunk text is always verbatim; chunk boundaries may change, text may not.
   **ENFORCED.**
4. Every admitted recommendation carries a verbatim quote and a run-scoped
   citation. **PARTIAL** — ellipsis-composite quotes pass, and fallback items
   bypass verification (P0-1, P0-4).
5. “Not covered” is a valid, first-class outcome. **ENFORCED.**
6. Mutating assistant tools create proposals; a human approves them. **Not
   covered by the Phase 0.6 audit.**
7. PHI is redacted at one outbound boundary when enabled; the database remains
   PHI-bearing. **PARTIAL** — embedding, rerank, LLM, and web-search payloads
   are redacted and assistant mode is off by default, but raw messages/facts
   remain in MongoDB and nested log fields are not scrubbed (I10 residual).
8. `INFERENCE_MODE=on_prem` blocks external generation providers server-side.
   **ENFORCED.**

## Known gaps

The Phase 0.6 audit found these open at the time of writing:

- **P0 (unverified or wrong clinical text can appear verified):** fallback
  bypass, composer prose without entailment checks, 50% support threshold with
  no per-item drug/route/frequency/duration/population checks, ellipsis-composite
  quotes, narrow scope/negation/condition lexicon, and strength escalation.
- **P1 (privacy/tenant/audit):** assistant raw message/memory storage and nested
  log fields (outbound egress is redacted), 21 repository/worker queries without
  `workspaceId`, incomplete audit coverage, and retention purging audit events
  without a purge event.
- **P2 (quality/defense-in-depth):** `MIN_QUOTE_MATCH` and `VERIFIER_LOCKED` are
  unused, the semantic gate is fail-open and capped at 30 items, and citation
  assignment is not claim-level.

See [`docs/safety-audit.md`](docs/safety-audit.md) for findings, synthetic repro
evidence, inventories, and the status after Phase 1A.

## Inference providers

- **colab / local inference service** — embeddings, reranking, and generation.
- **external** — any OpenAI-compatible chat endpoint; generation only.
- **groq** — OpenAI-compatible chat endpoint; generation only.

Selecting an external generation provider does not replace retrieval: embeddings
and reranking still go through the inference service, and `on_prem` blocks the
external providers. Model IDs, context limits, reasoning levels and prices come
from the provider catalogue (cached five minutes), with static fallbacks.

## Tests and CI

```powershell
cd services/api
python -m ruff check app tests
python -m mypy app
python -m pytest
```

```powershell
cd apps/web
npx tsc --noEmit
npx vitest run
npm run build
```

`.github/workflows/ci.yml` also runs an integration job with Atlas Local, Redis,
the API, the worker, fake inference and `scripts/live_test.py`.

## Not part of the runtime

`legacy/` contains the v1 Python/Colab implementation, the old SQL schema, and
an earlier duplicate snapshot (`legacy/project/`). It is not imported, built or
tested. See `legacy/README.md`.

## Production hardening (P4)

- Production web image: static build, TLS termination, security headers.
