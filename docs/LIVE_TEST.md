# Live test guide

This is the repeatable end-to-end test for the v2 stack:

```text
register/login
  -> workspace
  -> PDF upload
  -> PyMuPDF parse
  -> deterministic chunking (structure_v3, optional page-by-page)
  -> chunk acceptance
  -> embedding + Atlas Vector Search index (profile-dependent dims)
  -> RAG planner (editable route-tagged sub-queries)
  -> retrieval/rerank/draft
  -> code verification + citation
  -> run persistence
  -> tenant isolation
```

Optional drug plane (`DRUG_KB_ENABLED=true`): the same retrieval preview also
returns typed drug evidence (`drugSectionEvidence`, `drugSafetyChecks`,
`checklistItems`, `calculatorResults`, `localProducts`) from the separate
`clinical_drugs` database, with `llmCalls: 0`; `/mcp` exposes 10 read-only
tools. Treatment-plan drafts and dose-rule review are covered by the
`treatment_plans` / `drug-dose-rules` endpoints (see `docs/OPERATIONS.md`).

The script creates a synthetic two-page sepsis guideline, so it does not depend on an external corpus.

---

## 1. Prerequisites

- Docker Desktop with WSL2 backend (running)
- Python 3.12 for the test script
- Ports free: `5173`, `8000`, `8025`, `27017`, `6380`, and `8100` if using the dev inference stub
- Repository at:

```text
C:\Users\pc\Documents\Default Project\clinical-rag-platform
```

The user’s local Redis already uses `6379`; the Compose Redis is mapped to **6380** to avoid a conflict. API/worker talk to `redis:6379` inside the Compose network.

---

## 2. Start the stack

```powershell
cd "C:\Users\pc\Documents\Default Project\clinical-rag-platform"
Copy-Item .env.example .env   # only the first time
docker pull mongodb/mongodb-atlas-local:preview
docker compose -f infra/docker-compose.yml --env-file .env up -d --build
```

Check:

```powershell
docker compose -f infra/docker-compose.yml --env-file .env ps
Invoke-RestMethod http://localhost:8000/health
Invoke-WebRequest -UseBasicParsing http://localhost:5173 | Select-Object StatusCode
```

Expected API health:

```json
{"status":"ok","mongo":true,"redis":true,"version":"2.0.0"}
```

Create/check the vector index:

```powershell
docker compose -f infra/docker-compose.yml --env-file .env run --rm bootstrap
```

Expected:

```text
Indexes are ready.
```

Verify the index:

```powershell
docker exec clinical-rag-mongo-1 mongosh "mongodb://root:change-me@localhost:27017/?authSource=admin" --quiet --eval "const d=db.getSiblingDB('clinical_rag'); d.chunks.getSearchIndexes().forEach(i=>printjson({name:i.name,status:i.status,queryable:i.queryable}))"
```

Expected:

```text
{ name: 'chunks_vector', status: 'READY', queryable: true }
```

URLs:

| URL | Service |
|---|---|
| http://localhost:5173 | React app |
| http://localhost:8000/docs | OpenAPI |
| http://localhost:8000/health | API health |
| http://localhost:8025 | Mailpit |
| http://localhost:27017 | MongoDB Atlas Local |
| http://localhost:6380 | Compose Redis (host mapping) |

---

## 3. Inference: choose one

### A. Real Colab models (recommended)

1. Upload/clone this repo into Colab.
2. Open `services/inference/ClinicalRAG_Inference.ipynb`.
3. Set a strong `INFERENCE_TOKEN` in the notebook.
4. Run the cells. It starts vLLM + PubMedBERT + BGE and prints a Cloudflare URL.
5. Update `.env`:

```env
LLM_PROVIDER=colab
COLAB_BASE_URL=https://your-tunnel.trycloudflare.com
COLAB_TOKEN=the-same-token
```

6. Restart the API and worker:

```powershell
docker compose -f infra/docker-compose.yml --env-file .env up -d api worker
```

7. Check provider health from the UI **Settings** page, or via the API after login.

### B. Dev-only deterministic stub (no GPU)

This exercises the full plumbing but **not** real model quality.

```powershell
cd "C:\Users\pc\Documents\Default Project\clinical-rag-platform"
$env:INFERENCE_TOKEN="local-test-token"
.\services\api\.venv\Scripts\python.exe scripts\dev_fake_inference.py
```

In `.env`:

```env
LLM_PROVIDER=colab
COLAB_BASE_URL=http://host.docker.internal:8100
COLAB_TOKEN=local-test-token
```

Restart:

```powershell
docker compose -f infra/docker-compose.yml --env-file .env up -d api worker
```

The stub is explicitly marked `fake: true` in `/health` and returns deterministic embeddings/answers. Do not use it for clinical evaluation.

---

## 4. Run the automated live test

The script is in `scripts/live_test.py`. It uses the API venv’s `httpx` and `pymupdf`:

```powershell
cd "C:\Users\pc\Documents\Default Project\clinical-rag-platform"
.\services\api\.venv\Scripts\python.exe scripts\live_test.py
```

It will:

1. Register `demo@clinicalrag.app` / `DemoPass123!` (or log in if it exists).
2. Create/reuse **Live Verification Demo**.
3. Generate `data/live-sepsis-guideline.pdf`.
4. Upload it, parse it, accept chunks, embed/index it.
5. Ask “vasopressors in septic shock”.
6. Assert a verified final citation.
7. Register a second user and assert `404` on the first workspace.

Expected tail:

```text
OK   document status=indexed
OK   list indexed chunks
     chunks indexed=2
OK   start analysis
OK   run status=done provider=colab ...
     problems=1 verified=1 not_covered=0
     citation: Live Test Society 2026 (FINAL) Septic Shock p.1 draft=False
OK   tenant isolation (404 for non-member)

LIVE TEST PASSED
UI login: demo@clinicalrag.app / DemoPass123!
```

### Full case mode

This exercises deterministic facts, rules, planner merge, multiple problems and “not covered”:

```powershell
.\services\api\.venv\Scripts\python.exe scripts\live_test.py --full-case
```

Expected in the summary: `plan_source=llm+rules`, facts flags (hypotension, thrombocytopenia, AKI, etc.), multiple problems, at least one verified item and a non-empty `not_covered` list when the synthetic corpus does not cover every topic.

### External LLM mode

Set the server-side external provider in `.env`, restart API/worker, then:

```powershell
.\services\api\.venv\Scripts\python.exe scripts\live_test.py --provider external --model fake-model
```

Use a real allowed model (for example `gpt-4.1-mini`) when a real external key is configured. Retrieval still uses the Colab embedding/rerank contract.

---

## 5. Manual UI walkthrough

1. Open http://localhost:5173.
2. Sign in with `demo@clinicalrag.app` / `DemoPass123!` or register.
3. Open **Live Verification Demo**.
4. **Documents** → upload a guideline PDF.
5. Click **Parse & chunk**; wait for status `review`.
6. Click **Review chunks**; accept/edit/reject.
7. Click **Index accepted chunks**; wait for `indexed`.
8. Open **Ask**; paste a case or click **Load sample case**; click **Analyze**.
9. Inspect:
   - verified recommendation
   - exact quote
   - label/section/page/strength
   - DRAFT badge only if drafts are enabled
   - rejected statements
   - not covered
   - warnings/disclaimer
10. Open **Settings** to see Colab/external health and workspace members.
11. Open **Workflow** to edit prompts/retrieval and publish a config version.
12. Open **Rules**, **Tests** for rule CRUD and real test runs.

---

## 6. What was verified in this environment

Using Atlas Local + Redis + API + worker + Vite and the deterministic inference stub:

- API/worker health `200`
- `chunks_vector` `READY` and queryable
- 2 chunks embedded with 768-dimensional vectors
- Full PDF → parse → review → index → retrieve → verify flow
- Verified final citation from the uploaded guideline
- Case mode: `plan_source=llm+rules`, facts flags, 10 problems, verified + not-covered split
- External LLM provider switch completed and recorded on the run
- Refresh-token rotation: old token replayed → `401`
- Tenant isolation: second user → `404`
- Vite proxy `/api/v1/health` → `200`
- Mailpit reachable
- Bootstrap retry fix: transient `mongot` gRPC cancellation no longer kills the bootstrap

Real Qwen/PubMedBERT/BGE quality was **not** evaluated because Colab/GPU was not connected during the live test.

---

## 7. Troubleshooting

**Bootstrap exits early**

```powershell
docker compose -f infra/docker-compose.yml --env-file .env run --rm bootstrap
```

The code now retries transient `mongot` gRPC errors; if it still fails, wait 30 seconds and rerun.

**`Vector search failed`**

```powershell
docker exec clinical-rag-mongo-1 mongosh "mongodb://root:change-me@localhost:27017/?authSource=admin" --quiet --eval "const d=db.getSiblingDB('clinical_rag'); printjson(d.chunks.getSearchIndexes())"
```

The index must be `READY` and chunks must be `indexStatus=indexed`.

**Colab 401**

`COLAB_TOKEN` must match `INFERENCE_TOKEN` in the notebook. Restart API/worker after changing `.env`.

**External LLM option disabled**

Set `EXTERNAL_LLM_API_KEY` server-side and restart. The browser never receives the key.

**Groq option disabled**

Set `GROQ_API_KEY` server-side and restart. The browser never receives the key.

**Port 6379 conflict**

The Compose Redis uses host port `6380`. Native API can keep using the existing local Redis on `6379`; the Compose API uses `redis://redis:6379/0` internally.

**Port 8100 already in use**

Stop the dev stub before starting local GPU inference:

```powershell
Get-NetTCPConnection -LocalPort 8100 -State Listen |
  Select-Object -First 1 |
  ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }
```

---

## 8. Stop and reset

Stop services, keep data:

```powershell
docker compose -f infra/docker-compose.yml --env-file .env stop
```

Start again:

```powershell
docker compose -f infra/docker-compose.yml --env-file .env start
```

Remove containers but keep Mongo/uploads volumes:

```powershell
docker compose -f infra/docker-compose.yml --env-file .env down
```

**Destructive reset** — deletes Mongo data, uploads and Redis:

```powershell
docker compose -f infra/docker-compose.yml --env-file .env down -v
```

Then rerun bootstrap.

---

## 9. Production warnings

- Change `MONGO_ROOT_PASSWORD`, `COLAB_TOKEN`, `JWT_SECRET` and the demo password.
- Set `REQUIRE_EMAIL_VERIFICATION=true` outside local development.
- Replace `scripts/dev_fake_inference.py` with the real Colab/GPU service.
- Use TLS, backups, disk encryption, audit logs and an approved inference/email provider for real patient data.
- Colab is not a production SLA or a HIPAA-covered service.
- The synthetic PDF and demo user are test fixtures, not clinical content.
