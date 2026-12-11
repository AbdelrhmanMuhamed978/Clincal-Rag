# Migration notes — v1 to v2

## What moved

| v1 | v2 |
|---|---|
| Next.js 16 frontend | `apps/web` Vite React SPA |
| ASP.NET Core + EF Core + SQL Server | `services/api` FastAPI + MongoDB |
| Firebase client auth | Backend JWT + Argon2id + rotating refresh cookie |
| Colab `/retrieve` with Mongo URI in request | Backend-owned Atlas retrieval |
| Colab PDF parse + chunker | Backend PyMuPDF + deterministic chunker |
| Colab `/generate` | Colab inference service `/generate` (default) |
| No indexing path | `index` job → embeddings → `chunks_vector` |
| Orphaned `pipeline.py` | `app/rag/pipeline.py` called by ARQ `analyze_run_task` |
| `AnalysisController` stub | Real `/analyze` job + run persistence |
| Local `rules.json` only | Workspace rules seeded from `rules.json` and loaded from Mongo |
| `config.py` env-only prompts | Published config versions loaded per run |
| Confidence-based bulk accept (always null) | Explicit accept/reject; no misleading threshold |
| Duplicate Colab routes | One inference server, one app |
| Colab unauthenticated | `X-Inference-Token` required |

## Reused code

- `pipeline.py` verification functions (quote, numbers, strength, qualifiers, negation, conditions, not covered)
- `facts.py` deterministic values/scores/flags/drug normalisation
- Chunking principles (verbatim, page-bounded) with a deterministic implementation
- `rules.json` seed rule
- Prompts and result shape
- React page structure and clinical visual language

## Removed from the active app

- `backend/` ASP.NET API, EF Core, SQL schema
- `frontend/` Next.js app and Firebase SDK
- `colab/colab_server.py` and the duplicate chunker
- `app.py`, `config.py`, root `pipeline.py` (superseded by `services/api/app/rag/`)
- SQL Server and Firebase dependencies

The old code now lives under `legacy/` for reference only (see
`legacy/README.md`) and remains available in the
`legacy baseline before v2 migration` Git commit. Nothing in the active runtime
imports it.

## Data migration

The v1 prototype stores data in SQL Server and Firebase. The v2 app starts with a fresh MongoDB database.

- Users cannot be migrated with passwords because Firebase hashes are not exportable. Re-register or force a password reset.
- Documents/chunks/configs/rules can be exported from SQL and imported into Mongo with a one-off script if real data exists.
- Uploaded PDFs remain on disk; copy them into the v2 upload volume and create matching `documents` records.
- Re-parse and re-chunk migrated documents so they follow the v2 page and metadata model.
- Re-embed all migrated chunks. v1 has no usable embedding ingestion path.

## Bugs fixed in v2

1. No end-to-end indexing path.
2. Orphaned RAG pipeline and stub analyze endpoint.
3. Missing workspace/role isolation.
4. Upload path traversal and missing PDF validation.
5. Full parsed text and storage paths returned in document lists.
6. Duplicate Colab routes shadowing the chunker.
7. Chunk confidence null while the UI filtered by confidence.
8. Cross-page merges failing verbatim validation.
9. `SPLIT` critic decisions ignored.
10. Config/rules/tests stored but not used by the pipeline.
11. Unauthenticated inference endpoint.
12. Mongo URI accepted from request bodies.
13. Frontend `asChild`/TypeScript build errors.
14. `app.py` broken import path.
15. Misleading unconditional E2E “passed” output.

## Verification

```powershell
cd services/api
.\.venv\Scripts\python -m pytest
.\.venv\Scripts\python -m ruff check app tests
.\.venv\Scripts\python -m mypy app

cd ..\..\apps\web
npm run lint
npm run build
```

Runtime verification requires Docker (Mongo Atlas Local + Redis) and a Colab/local inference service. Docker was not available in the environment where this migration was authored, so container startup and live RAG were not executed there.
