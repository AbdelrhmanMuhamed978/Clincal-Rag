# Active runtime map

> **Research prototype. Not validated. Do not use with patient data or for clinical decisions.**

This is the canonical map of what actually runs. `legacy/` is reference-only.
Settings are defined in `services/api/app/core/config.py`; `.env.example` is kept
in sync by `services/api/tests/test_env_example.py`.

## Components

| Component | Path | Responsibility |
|---|---|---|
| Web | `apps/web` | React 19 + Vite SPA: auth, documents, chunk review, plan, PDF viewer, Ask, Assistant, rules, tests, drugs/dose-rule review, settings |
| API | `services/api` | FastAPI application, workspace RBAC, document/analysis/assistant/drug-plan APIs, SSE, native MCP server at `/mcp` (10 read-only tools) |
| Worker | `services/api/app/workers` | ARQ jobs: parse, profile, chunk, chunk QA, index, analyze; retention cron |
| Inference | `services/inference/server.py` (local GPU) or `services/Untitled11_enhanced.ipynb` (Colab) | Embed/rerank server (profiles from `services/api/app/rag/embedder_profiles.py`; `EMBEDDING_PROFILE=qwen3_embedding_0_6b`, 1024-d, plus `bge_reranker_large`); generation via separate MedGemma OpenAI-compatible endpoint |
| Drug knowledge | `clinical_drugs` DB in the same MongoDB Atlas Local instance | Separate drug database ingested from the 7 decrypted SQLite snapshots (see `docs/DRUG_DB_PHASE0_PHASE1_REPORT.md`); never mixes with `clinical_rag.chunks` |
| Infrastructure | `infra/docker-compose.yml` | MongoDB Atlas Local (with `mongot`), Redis, API, worker, web, Mailpit, bootstrap, optional GPU inference |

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
| `services/api/app/rag/pipeline.py` | Plan → retrieve → draft → deterministic verify → compose; the admission gate (`MIN_SUPPORT_RATIO=0.75`, `MIN_QUOTE_MATCH` floor `0.88`, atom/scope/strength checks) |
| `services/api/app/services/analysis.py` | `AtlasRetriever`, `AnalysisBackend`, run orchestration, dual-plane `preview_plan`/`preview_retrieval` |
| `services/api/app/rag/chunker.py` | Deterministic, verbatim, page-bounded chunking (`structure_v3`, optional `pageByPage`) |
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
| `services/api/app/rag/drugs.py` | Canonical drug entity resolver (exact-first, fuzzy flagged for human confirmation) |
| `services/api/app/rag/drug_knowledge.py` | Read-only drug knowledge facade (profile/dosing, DDI screen, hybrid section search, products, 5MCC checklist) |
| `services/api/app/rag/drug_plane.py` | Deterministic drug-plane router + typed evidence (`drugSectionEvidence`, `drugSafetyChecks`, `checklistItems`, `calculatorResults`, `localProducts`) |
| `services/api/app/rag/drug_generation.py` | Drug-aware context builder with external-LLM egress gate (`DRUG_KB_ALLOW_EXTERNAL_LLM=false` default) |
| `services/api/app/rag/drug_etl.py`, `drug_html.py` | Snapshot ETL + table-aware HTML cleaning/chunking (`scripts/ingest_drug_dbs.py`) |
| `services/api/app/rag/dose_rules.py` | Deterministic approved-rule selection + dose calculation (weight-based, renal bands, max dose; range doses fail closed) |
| `services/api/app/rag/treatment_plan.py` | Deterministic 12-step treatment-plan orchestrator (always `draft_requires_review`) |
| `services/api/app/rag/plan_verifier.py` | Separate drug/plan atom verifier (entity IDs, dose provenance, interactions, 5MCC separation, blocked gates, rule review state) |
| `services/api/app/rag/calculators.py` | Deterministic clinical calculators (CrCl, CURB-65, CHA2DS2-VASc, HAS-BLED, IBW/ABW, BSA, unit conversion) |
| `services/api/app/mcp_tools.py` | Native FastMCP server at `/mcp` with 10 read-only tools and JWT auth |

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
| `apps/web/src/pages/DocumentsPage.tsx` | Upload, workflow status, jobs, metadata, chunker/`page-by-page` badges |
| `apps/web/src/pages/ChunksPage.tsx` | Chunk review, QA fixes, accept/index |
| `apps/web/src/pages/DrugReviewPage.tsx` | Drug lookup/resolve + dose-rule review queue (approve/reject) |
| `apps/web/src/components/PdfViewer.tsx` | PDF page rendering and highlight overlay |

## Data stores

- MongoDB collections (`MONGODB_DB=clinical_rag`): `users`, `refresh_tokens`, `email_tokens`, `workspaces`,
  `memberships`, `workspace_settings`, `documents`, `document_pages`, `chunks`,
  `document_glossaries`, `runs`, `jobs`, `configs`, `rules`, `test_cases`,
  `conversations`, `messages`, `conversation_memory`, `proposals`, `audit_events`,
  `treatment_plans` (workspace-scoped plan drafts).
- Separate drug database (`DRUG_DB_NAME=clinical_drugs`, `DRUG_KB_ENABLED=true`):
  `drug_entities`, `drug_products`, `drug_monographs`, `drug_section_chunks`,
  `drug_dose_rules`, `drug_interactions`, `disease_plans`,
  `drug_calculators_meta`, `drug_ingest_manifest`. Nothing in this database ever
  writes to `clinical_rag`.
- Redis: ARQ queue and cron.
- Uploads: `UPLOAD_DIR` (Compose volume).
- Atlas Vector Search index: `chunks_vector`; Atlas Search index: `chunks_search`
  (guideline corpus). Drug DB indexes: `drug_sections_vector` (1024-d) and
  `drug_sections_search` (BM25; filter fields mapped as `token`).
- MCP endpoint: `/mcp` (stateless Streamable HTTP, JWT `MCP_ISSUER`/`MCP_AUDIENCE`,
  10 read-only tools; `MCP_ALLOW_UNAUTHENTICATED_LOCAL=false` default).

## Safety invariants

These are the intended invariants. Status labels reflect Phase 1A plus the
Phase 2 verifier hardening and the Phase 3 drug/plan work; the Phase 0.6
read-only audit ([`docs/safety-audit.md`](docs/safety-audit.md)) records the
pre-fix verdicts, and §1.1 of that document is the current finding-by-finding
status.

1. The LLM drafts; deterministic code admits. **ENFORCED** — the main answer path
   and the targeted induction/empiric fallback both call the verifier; a failed
   fallback becomes “not covered” (P0-4 fixed). The verifier now requires
   support ≥ 0.75 and checks drug/route/frequency/duration/population atoms,
   scope/negation/condition rules and an ordered strength scale (P0-2/P0-3/P0-6
   fixed in Phase 2).
2. The semantic gate may only reject an already-verified item. **ENFORCED for
   visibility** — it can never admit; errors, timeouts, and items beyond the
   30-item cap mark the answer degraded and add `semantic check not applied to N
   items`. Judge accuracy is Phase 2 work.
3. Chunk text is always verbatim; chunk boundaries may change, text may not.
   **ENFORCED.**
4. Every admitted recommendation carries a verbatim quote and a run-scoped
   citation. **ENFORCED** — ellipsis-composite quotes are rejected by default
   (P0-1) and fallback items are verified (P0-4).
5. “Not covered” is a valid, first-class outcome. **ENFORCED.**
6. Mutating assistant tools create proposals; a human approves them. **Not
   covered by the Phase 0.6 audit.**
7. PHI is redacted at one outbound boundary when enabled; the database remains
   PHI-bearing. **ENFORCED at egress, PARTIAL at rest** — embedding, rerank, LLM
   and web-search payloads are redacted and assistant mode is off by default,
   but raw messages/facts remain in MongoDB and nested log fields are not
   scrubbed (I10 residual).
8. `INFERENCE_MODE=on_prem` blocks external generation providers server-side.
   **ENFORCED.**
9. Drug-label / 5MCC evidence is never presented as guideline evidence, and
   unreviewed dose rules never produce a calculated dose. **ENFORCED** — the
   dual-plane fields are typed and labelled separately; `plan_verifier` rejects
   5MCC citations in guideline/drug fields; the orchestrator only selects
   `pharmacist_approved` rules; treatment plans are always
   `draft_requires_review`; blocked safety gates cannot be dropped.

## Known gaps

Phase 1A closed fallback verification (P0-4), composer sanitization (P0-5),
ellipsis stitching (P0-1), quote-match floors/settings (P2-4), outbound PHI
egress (P1-1), tenant scoping (P1-2), audit coverage and the retention purge
summary (P1-3), and semantic-gate visibility (P2-3). Phase 2 closed verifier
accuracy (P0-2 support/atoms, P0-3 scope/negation/conditions, P0-6 strength).
Remaining:

- **Accuracy/quality:** non-claim-level citation assignment (P2-1), narrow
  non-blocking answer-consistency checks (P2-2), unrelated empiric text
  selection (P2-5), supersession via `indexStatus` (P2-6), assistant general
  fallback advice (P2-7), manual chunk merge boilerplate (P2-8).
- **Drug plane limits:** DDI snapshot is incomplete (1,729/3,153 item ids
  unresolved; known gaps such as warfarin–amiodarone; `unknown_not_found` is
  never "safe"); only 6,614/260,795 drug section chunks are embedded (12-drug
  subset); seed dose rules (2,156 rows, 61 drugs) are all `unreviewed` and
  range doses fail closed until a pharmacist selects a single amount; the
  deterministic dose parser is intentionally conservative.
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
