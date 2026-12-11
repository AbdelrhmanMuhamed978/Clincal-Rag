# Legacy code — not part of the runtime

Everything under this directory is retained for historical reference and
migration context only. **No file in `legacy/` is imported, built, tested or
deployed by the active application.**

The active runtime is documented in [`../ACTIVE_RUNTIME.md`](../ACTIVE_RUNTIME.md):

- `apps/web` — React SPA
- `services/api` — FastAPI API and ARQ worker
- `services/inference` — stateless embedding/rerank/generation server
- `infra` — Docker Compose topology

## What moved here

| Legacy path | Original role | Active replacement |
|---|---|---|
| `app.py` | v1 Streamlit/prototype entry point | `services/api/app/main.py` |
| `pipeline.py` | v1 RAG pipeline | `services/api/app/rag/pipeline.py` |
| `chunker.py` | v1 chunker | `services/api/app/rag/chunker.py` |
| `facts.py` | v1 deterministic extraction | `services/api/app/rag/facts.py` |
| `config.py` | v1 environment configuration | `services/api/app/core/config.py` |
| `colab/` | v1 Colab server/notebook | `services/inference/server.py` |
| `requirements.txt` | v1 Python dependencies | `services/api/pyproject.toml` |
| `rules.json` | v1 seed rules | `services/api/app/rag/rules.json` |
| `schema.sql` | v1 SQL Server schema | MongoDB collections bootstrapped by `services/api/app/db/` |
| `test_v32.py` | v1 pipeline test | `services/api/tests/` |
| `test_e2e.ps1` | v1 end-to-end script | `scripts/live_test.py` |
| `project/` | earlier unzipped copy of this repository | current working tree |

`project/` is deliberately ignored by Git because it is a full duplicate of an
older snapshot and can contain its own local `.env` and generated files. Do not
run tools from it or copy code out of it without checking the active tree first.

## Rules

1. Do not add imports from `legacy/` to the active runtime.
2. Do not “fix” legacy files; make changes in `services/`, `apps/` or `infra/`.
3. If an old behaviour is still needed, port it with a test against the active
   module, then document the replacement here.
