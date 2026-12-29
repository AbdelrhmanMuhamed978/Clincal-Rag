# Operations

Day-two procedures for the clinical RAG platform: deployment, backups, audit,
PHI handling, corpus changes and evaluation.

## Deploying code

The stack runs from `infra/docker-compose.yml` in the repository root.

```powershell
cd clinical-rag-platform
docker compose -f infra/docker-compose.yml up -d --build api worker web
docker compose -f infra/docker-compose.yml ps
```

The API image contains `app`, the worker uses the same image with the ARQ
command. The web image runs the Vite development server on port 5173; Vite
proxies `/api` to the API service. Compose is a local-development topology, not
a production web server.
After changing `.env`, recreate the API and worker:

```powershell
docker compose -f infra/docker-compose.yml up -d --force-recreate api worker
```

Drug knowledge is a separate database (`clinical_drugs`) in the same MongoDB
instance. Seed it once from the decrypted snapshots and build its indexes:

```powershell
cd services/api
python ../../scripts/ingest_drug_dbs.py --i-confirm-local-license --index-embeddings
python -m app.bootstrap.drug_indexes
```

`DRUG_KB_ENABLED=false` (default) keeps the drug plane off; `DRUG_RULE_REVIEW_REQUIRED=true`
(default) keeps every dose rule reference-only until a pharmacist approves it via
`POST /api/v1/workspaces/{id}/drug-dose-rules/{ruleId}/review` (UI: **Drugs** page).
Treatment-plan drafts are created with `POST /api/v1/workspaces/{id}/treatment-plans`
and are always `draft_requires_review`. `DRUG_KB_ALLOW_EXTERNAL_LLM=false` (default)
prevents proprietary monograph/5MCC text from being sent to an external LLM.

Research switches (environment only): `VERIFIER_ENABLED=false` skips the
deterministic verifier (the run records this); `RERANKER_ENABLED=false` skips
reranking and the retrieval gate reports `reranker_disabled_uncalibrated`
instead of `pass`; `MCP_ENABLED` mounts `/mcp` (JWT via `MCP_ISSUER`/`MCP_AUDIENCE`;
`MCP_ALLOW_UNAUTHENTICATED_LOCAL=false` default).

Mongo and Redis keep named volumes. Do not run `down -v` unless you intend to
delete the corpus.

## Health checks

| Check | URL / command |
| --- | --- |
| API + Mongo | `http://localhost:8000/health` |
| Inference tunnel | `http://localhost:8100/health` (or the Colab URL in `.env`) |
| Workspace data health | `GET /api/v1/workspaces/{id}/admin/data-health` |
| Search index state | the `vectorIndex` / `textIndex` fields from data health |
| Queue depth | the `redis.queueLength` field from data health |
| MCP endpoint | `POST http://localhost:8000/mcp` (requires JWT unless local unauth explicitly enabled) |
| Drug plane | `GET /api/v1/workspaces/{id}/drug-dose-rules` (counts by `status=unreviewed`) |

`data-health` also returns document/chunk counts, index counts and the current
`hybridSearch` flag. Use the UI's Data health card or curl with an access
token.

## Backups

`scripts/backup.ps1` dumps MongoDB with `mongodump` and copies the uploads
volume out of the API container. Each backup gets a SHA-256 manifest and the
script prunes directories older than `-KeepDays` (default 14).

```powershell
.\scripts\backup.ps1
.\scripts\backup.ps1 -OutDir D:\clinical-rag-backups -KeepDays 30
```

Run it before every corpus change (re-parse, re-chunk, bulk accept, document
delete).

Restore a backup into the running stack:

```powershell
$archive = "C:\path\to\clinical-rag-20261123-120000\mongo-20261123-120000.gz"
docker cp $archive clinical-rag-mongo-1:/tmp/restore.gz
docker exec clinical-rag-mongo-1 mongorestore `
  --username root --password <MONGO_ROOT_PASSWORD> `
  --authenticationDatabase admin --gzip --archive=/tmp/restore.gz --drop
```

Uploads are inside the backup directory. Copy them back with
`docker cp .\uploads clinical-rag-api-1:/data/uploads` while the API is
stopped, or copy into the `clinical-rag_uploads` volume.

Backups contain PHI-bearing case text if users submitted real cases. Store
them encrypted and apply the same retention policy as the database.

## Case-aware analysis

For a full case (40+ words), the Ask page first calls
`POST /workspaces/{id}/analyze/extract` and shows the structured
`CaseSnapshot` for clinician confirmation. The confirmed snapshot is sent with
`POST /analyze` as `caseSnapshot`. The worker uses it before planning and
never invents missing values.

The planner returns 1–N queries per problem, chosen by the LLM from the
clinical facets. `MAX_QUERIES_PER_PROBLEM` and `MAX_TOTAL_QUERIES` are hard
caps, not fixed counts. Each problem records its facets, missing facets and an
evidence status:

- `ok` — verified recommendation(s) with complete required facets.
- `partial` — verified recommendation(s), but at least one required facet was
  not retrieved.
- `unverified` — evidence was retrieved, but no verifiable recommendation.
- `no_evidence` — no relevant passage was retrieved.
- `error` — retrieval failed.

The answer is structured as bottom line, patient application, clinical
rationale, uncertainty, missing data and next steps. A citation such as `C3`
is run-scoped; clicking it offers “In this answer”, “Open indexed chunk” and
“Open PDF page”.



Security-relevant actions append to the `audit_events` collection:

| Action | Entity |
| --- | --- |
| `document.uploaded`, `document.updated`, `document.deleted`, `document.plan_updated` | document |
| `document.parse_queued`, `document.profile_queued`, `document.chunk_queued`, `document.chunk_qa_queued`, `document.index_queued` | document |
| `chunk.updated`, `chunk.archived`, `chunk.bulk_accepted`, `chunk.merged` | chunk |
| `config.drafted`, `config.published` | config |

Each event stores `workspaceId`, `userId`, `action`, `entity`, `entityId`,
`details`, `createdAt`. Query the latest activity in Compass or mongosh:

```javascript
db.audit_events.find({ workspaceId: "<id>" }).sort({ createdAt: -1 }).limit(50)
db.audit_events.find({ action: "chunk.bulk_accepted" }).sort({ createdAt: -1 })
```

The collection is append-only from application code. Do not edit events during
normal operations; use the database audit trail when investigating changes.

## Assistant mode

`/w/{workspace}/assistant` is the conversational mode. It stores conversations
and messages in Mongo, includes a rolling conversation summary in the prompt,
and streams status, tool activity and the final message over SSE.

Supported assistant tools:

- `rag_search`, `open_chunk`, `data_health`, `web_search` (read-only)
- `archive`, `merge`, `split`, `chunk_edit`, `reparse`, `rechunk` (proposal only)

Mutating tools never change the corpus directly. They create a proposal in the
Pending proposals panel; an owner/editor must approve or reject it. Approval
writes an audit event and the resulting chunk change/index reset.

Assistant answers label guideline-verified content separately from general
medical information and external web results. A general answer is never cited
as guideline evidence.

## Models, reasoning and speed

`GET /workspaces/{id}/models` fetches the provider's `/models` endpoint and
returns the live catalogue: model IDs and display names, context window,
maximum output, supported reasoning efforts, tool/structured-output support,
input/output/cache pricing and the provider API base. The result is cached for
five minutes. If the provider is unreachable, a conservative fallback profile
is used.

`EXTERNAL_LLM_MODELS` is optional. Leave it empty to expose every chat model the
provider advertises; set a comma-separated list only when you want a smaller
allowlist. `EXTERNAL_MODEL_PROFILES` is only a fallback override and is not
needed when the provider catalogue is available.

Selectors exist in both Ask (consultant) and Assistant. The selected model ID
is validated against the live catalogue before a run is queued. Reasoning
levels are shown exactly as advertised by the selected model; unsupported
levels are not offered, and a rejected level falls back to the closest
supported level. Context usage, token counts and estimated cost are recorded
per run/message.

Speed modes (Quick / Moderate / Thinker) were removed. A run always uses the
published retrieval config and the selected reasoning effort; workspace
retrieval config (`maxQueriesPerProblem`, `maxProblems`, `maxTotalQueries`,
`topK`) remains the hard ceiling. With `RERANKER_ENABLED=false` the retrieval
gate reports `reranker_disabled_uncalibrated` and never `pass`.

## Lab interpretation

`CaseSnapshot` labs are normalised for common unit variants (platelets/WBC per
µL vs ×10³/µL, haemoglobin g/L vs g/dL, creatinine µmol/L vs mg/dL, bilirubin
µmol/L vs mg/dL, glucose mmol/L vs mg/dL). `interpret_labs` flags low/high and
critical values, calculates albumin-corrected calcium and anion gap, and links
drugs to relevant labs (for example amphotericin B → potassium, magnesium and
creatinine).

The Ask page shows a Lab interpretation table. Reference ranges are adult
ranges; confirm pediatric, pregnancy and local laboratory ranges before use.

## PHI controls

- Treat the Mongo database, uploads, runs and backups as PHI-bearing.
- Use de-identified cases unless the deployment has a signed BAA and an
  approved inference provider. The Ask page shows this notice.
- Structured identifiers (email, phone, SSN, MRN, URL) are redacted before
  inference when `PHI_REDACTION_ENABLED=true` (default). Original case text is
  retained in the run record for audit, so the database remains PHI-bearing.
- Free-text names and rare identifiers are not detected. Do not rely on the
  redactor as a de-identification system.
- External LLM providers receive case text and retrieved guideline text.
  Prefer the Colab provider or a self-hosted model when PHI cannot leave the
  environment. Colab is not a production HIPAA service.
- Logs contain ids, actions and errors, not case text. Keep `LOG_LEVEL=INFO`.
- Set a retention period for `runs`, `cases` and `audit_events`, and delete
  old backups on the same schedule.

## Corpus change checklist

1. Run `.\scripts\backup.ps1`.
2. Deploy the current code (the parser and chunker change behavior).
3. Re-parse the document so pages contain `blocks` and `tables`.
4. Review or edit the chunking plan. Manual plans survive re-parses.
5. Chunk the document. Table chunks carry `metadata.table`, `tableBBox` and
   `tableRows`.
6. Run chunk QA and review tiny/oversized chunks.
7. Accept good chunks and index them. Only accepted chunks are searchable.
8. Ask a covered question; check that the summary cites verified items and the
   evidence panel shows the source chunks. Ask a not-covered question and check
   that no recommendation is invented.
9. Delete superseded documents only after the replacement is indexed.

## Evaluation and tuning

`docs/gold-set.json` holds the single-question gold questions; `docs/gold-set-cases.json` holds case vignettes that test case understanding, multi-patient extraction, facet planning and structured answers. `scripts/evaluate.py` runs them through the live API and scores problem coverage, answer content, forbidden topics, case-snapshot depth, verified evidence and indexed citation provenance.

```powershell
# Baseline with the current published config
.\.venv\Scripts\python.exe scripts\evaluate.py --output eval-baseline.json

# One tag only
.\.venv\Scripts\python.exe scripts\evaluate.py --tag malaria

# Case-based gate: exits non-zero below 80%
.\.venv\Scripts\python.exe scripts\evaluate.py `
  --gold docs\gold-set-cases.json --fail-under 0.8 --output data\eval-cases.json
```

The case gate intentionally includes realistic multi-patient and ambiguous
vignettes. A failure means the system could not support an answer from the
loaded corpus; it does not automatically mean the guideline is silent.

To compare hybrid retrieval:

1. Set `HYBRID_SEARCH_ENABLED=false` and recreate the API container.
2. Run `scripts/evaluate.py --output eval-vector.json`.
3. Set `HYBRID_SEARCH_ENABLED=true` and recreate the API container.
4. Run `scripts/evaluate.py --output eval-hybrid.json`.
5. Compare `passRate` and the per-case failed checks. Keep the better setting
   in `.env`.

Retrieval knobs live in two places:

- `.env`: `MIN_RERANK`, `TOP_K`, `MAX_CHUNKS`, `QUERIES_PER_PROBLEM`,
  `MAX_PROBLEMS`, `VECTOR_NUM_CANDIDATES`, `VECTOR_CANDIDATE_LIMIT`, `RRF_K`,
  `RERANK_MAX_CHARS`. These are defaults.
- Published workspace config: overrides the retrieval defaults above for that
  workspace and is versioned (draft → publish). Use the Configuration page.

Tune one change at a time and keep the evaluation output with the config
version that produced it.

### Baseline (2026-11-23)

- Malaria (B09879): 1,657 chunks, 452 table chunks, 0 oversized, average 244
  tokens, 158 tiny chunks after the table-aware re-chunk.
- Advanced HIV: 216 chunks, 208 accepted, 8 rejected, 35 table chunks, average
  241 tokens, 0 oversized.
- HPV: 93 chunks, 93 accepted and indexed, manual section-aware plan with
  front matter excluded.
- Hybrid search ON: 7/7 gold cases passed (all six covered questions returned
  verified citations and an LLM summary; the stroke question returned a
  deterministic not-covered summary).
- Vector-only (hybrid OFF): also 7/7. Both modes retrieved eight sources for
  every covered question, and top rerank scores were within 0.01 on all six.
  Hybrid ON found four verified items instead of three for HIV ART initiation
  and returned more summary citations for ART and cryptococcal meningitis, so
  it stays enabled. No retrieval defaults were changed.
- Case-based gate (`docs/gold-set-cases.json`): 5/5 after adding structured
  case review, suspected-diagnosis planning, facet queries, evidence status and
  conditional-applicability checks. The multi-patient ART case returns a
  patient-by-patient deferral answer; the cryptococcal meningitis case returns
  the induction regimen and toxicity monitoring; the sixth-nerve-palsy case
  correctly treats the palsy as not excluding lumbar puncture.
- Case analyses are slower than single questions (about 2–7 minutes depending
  on the number of problems and model latency). The UI shows live stages and
  progress. Single questions remain under about a minute in the same setup.
- Known corpus gap: the loaded advanced-HIV PDF does not contain a
  cotrimoxazole recommendation. The pediatric answer therefore describes the
  generic opportunistic-infection prophylaxis package and does not invent the
  drug. Add a guideline that covers it before expecting a specific
  cotrimoxazole answer.
- The gold-set runs use the live external LLM and the Colab embedding tunnel.
  If the tunnel drops mid-run, fix the tunnel and re-run; failed runs are not
  evidence about retrieval quality.

### Model and assistant baseline (2026-11-24)

- The provider catalogue returned 31 chat models. For
  `deepseek-v4.1-flash`: 1,000,000 context, 384,000 max output, reasoning
  `low/high/max`, $0.15/$0.60 per 1M input/output tokens. The UI reads these
  values from the provider; there is no hard-coded model list.
- Assistant quick mode returned a verified induction answer in about 60–110
  seconds with one LLM call; consultant quick for a multi-problem case took
  about 3–4 minutes. Moderate/thinker modes take longer because they add
  planning, extraction and composition passes.
- Lab interpretation was verified with potassium, phosphate, calcium,
  albumin, magnesium, creatinine and platelet values; unit normalization now
  converts `85,000/uL` platelets to `85 ×10³/uL` and flags it low.
- Empiric therapy is reported as not covered unless a verified guideline item
  or a local protocol explicitly contains it. No local empiric protocol is
  loaded in this deployment.

## Incident notes

- **Vector index not queryable**: wait for the Atlas Local `mongot` process;
  check data health. The API reports a clear error instead of silently
  returning no chunks.
- **Text index missing**: hybrid search falls back to vector-only and logs
  `atlas_text_search_failed`. Check `chunks_search` in data health.
- **Embedding dimension mismatch**: the Colab embedder and `EMBEDDING_DIM`
  must agree; re-index after changing embedding models.
- **Colab tunnel changed**: update `COLAB_BASE_URL`, recreate the API and
  worker, and re-run a covered question before trusting results.
- **Stale accepted chunks**: archiving a chunk clears its index fields, so it
  stops appearing in retrieval even before the background unindex completes.
