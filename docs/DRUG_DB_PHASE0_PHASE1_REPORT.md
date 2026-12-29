# Drug DB Integration — Phase 0 & Phase 1 Report

_Generated: 2026-12-29 · Repository: `D:/clinical-rag-platform/python version latest/clinical-rag-platform` · Scope: Phase 0 inspection + Phase 1 (core track) of "Add all 7 decrypted drug DBs". Phase 2–5 are queued and **not started**._

---

## 1. Status summary

| Area | Status |
|---|---|
| Phase 0 — inspection, venv, read-only DB manifest, guardrails | **Done** (this report) |
| Phase 1.1 — config, `.env.example`, drug indexes (separate `clinical_drugs` DB) | **Done** |
| Phase 1.2 — HTML/table chunking, idempotent ETL of all 7 DBs, seed dose rules | **Done** (ETL executed against the running MongoDB) |
| Phase 1.3 — entity resolution, facts, `drug_knowledge`, dual-plane retrieval wiring, honest gate | **Done** |
| Phase 1.4 — native FastAPI MCP server (`app.mcp()`), 10 read-only tools | **Done** (verified live on host API and on the rebuilt Docker API at `/mcp` on :8000) |
| Phase 1.5 — drug-aware generation context + egress gate | **Done** (`drug_generation.py`, wired into `run_analysis`; deterministic summary when external LLM text is not allowed) |
| Phase 2–5 — verifier hardening, treatment-plan orchestrator, frontend, doc cleanup | **Queued (not started)** |

Nothing was written to `clinical_rag` by the drug ETL or drug retrieval: `clinical_rag.chunks` stayed at **7,325 chunks / 13 documents** before and after (verified).

---

## 2. Phase 0 — inspection results

### 2.1 Environment

- `services/api/.venv`: **working** Python 3.13.6 venv (pyvenv.cfg now points to the installed Python 3.13; the stale `C:\Users\pc\...\Python312` path from the earlier report is gone). FastAPI **0.170.2** with native `app.mcp()`; `fastmcp 4.2.12`; `transformers`, `pymongo` (async), `httpx` present.
- `D:/clinical-rag-platform/.venvs/inference` was not touched.
- Docker Desktop running: `clinical-rag-mongo-1`, `clinical-rag-redis-1`, `clinical-rag-api-1`, `clinical-rag-worker-1`, `clinical-rag-web-1`, `clinical-rag-inference-1`, `clinical-rag-mailpit-1` (3 h uptime at inspection).
- The Docker API/worker images were built before the drug-DB code existed, so live verification was done with a host API on `127.0.0.1:8001` (same Mongo, same `.env`, same inference container) while the images were rebuilt.

### 2.2 Source-of-truth documents read

`README.md`, `.env.example`, `docs/STATE.md`, `docs/PROJECT_STARTUP_AND_TEST_DB_REPORT.md`, `docs/drug-database-integration-plan.md`, `services/api/app/core/config.py`, `db/{mongo,indexes}.py`, `services/api/app/rag/{chunker,chunk_units,drugs,facts,pipeline}.py`, `services/api/app/services/{analysis,indexing,inference}.py`, `main.py`, `tests/test_env_example.py`, `test_contract.py`, `test_retrieval_units.py`.

The linked shared conversation (`Explain app startup flow and test DB`) is a truncated planning thread for the already-shipped page-by-page chunking feature (summarised in `docs/PROJECT_STARTUP_AND_TEST_DB_REPORT.md`); it contained no code edits and no drug-DB content.

### 2.3 Read-only DB snapshot manifest

All 7 files opened with `sqlite3.connect(f"file:{path}?mode=ro", uri=True)`; SHA-256 over full file.

| File | SHA-256 | Size (bytes) | mtime | Key row counts |
|---|---|---|---|---|
| `gbx2102.db` | `6115ce4444375ba863dfa3e9baf3fe0d23089ddfed54e7c1cc4ab9db7841ecdb` | 5,103,616 | 2026-12-12 15:10:58 | ActiveIngredient 2,253; Medicine 16,644; Medicine_ActiveIngredient 41,282 (16,305 distinct medicines); persons 16,507; favorites 0; history 0 |
| `lxp2102.db` | `18473553633e802da79a5bf0c9a5bb9a0a7e7b75056c18b2bb2e5330ef9b7412` | 155,351,040 | 2026-12-12 15:10:57 | Lexi_Document 5,375 (chapter 2: 2,504 docs / 2,503 globalids; chapter 1: 1,604); Lexi_Field 150,977; view 22731 = 117 labels; `version` = `1_patch_f`, version_id 17, build 0 |
| `npd2102.db` | `ff2cc9d7711446182030d46ef4f9070468154bcf944a024cfb62b0dc86263030` | 93,654,016 | 2026-12-12 15:37:53 | pdh_document 1,355; pdh_field 50,598; view 22891 = 76 labels |
| `mrd2102.db` | `5213810f0d493b4619d2ff65fd5c3e3d1d90be0212b17f8dee4e915e3833c636` | 45,459,456 | 2026-12-12 15:37:55 | mart_document_shortened 1,610; mart_field 18,915; views 26751/26752/26753 = 23+7+8 = 38 labels |
| `ddi2102.db` | `5f4f362644ded5296add49988bbd3dda166d152cad4bac88ea434f89196e0ad9` | 33,090,560 | 2026-12-12 15:10:54 | monograph 8,066; item 13,403; severity 4 (`1 Major, 2 Moderate, 3 Minor, 4 N/A`) |
| `cco2102.db` | `360abacb73336bd12a84a7c98a9ebcf998868999f88814bfd146131dd2218020` | 160,223,232 | 2026-12-12 15:37:58 | f5cc_field 7,010; 733 distinct documents; field labels 18 |
| `clc2102.db` | `1370a4367c366999c77b4286df0d3040862b701b1de724bdb164e33d97c233c6` | 4,200,448 | 2026-12-12 15:38:00 | clc_document 217; clc_field 1,754; clc_viewfield 44 |

Schema checks confirmed the joins required by the task: `mart_field.document_id = mart_document_shortened.mart_id`; `monograph.object_id/precipitant_id → item.item_id`; `Lexi_Field_Label.view_id = 22731`; `pdh_viewfield.view_id = 22891`.

### 2.4 Guardrails verified

- `.gitignore` already ignores `*.db` and `*.sqlite`; `D:\craftanything\...` is outside the repo.
- `services/api/Dockerfile` copies only `requirements.txt`, `app/`, `pyproject.toml`; `services/inference/Dockerfile` copies only `server.py` + `embedder_profiles.py` — no `.db` can enter a build context.
- Drug ETL refuses to run if `DRUG_DB_NAME == MONGODB_DB`.
- All drug knowledge is stored in the separate database `clinical_drugs` (`DRUG_DB_NAME`), with its own indexes (`drug_sections_vector`, `drug_sections_search`) — `clinical_rag.chunks`, `chunks_vector`, `chunks_search` untouched.
- `pageByPage` chunking, `ANSWER_COMPOSER_PROMPT`, and `pipeline.verify_item` were not modified.

---

## 3. Phase 1 — what was built / finished

The previous session had already written the first draft of most modules (uncommitted). This session completed, fixed and verified them end to end.

### 3.1 Config & indexes (Phase 1.1)

- `Settings` fields + `.env.example` entries: `DRUG_KB_ENABLED`, `DRUG_KB_PATH`, `DRUG_DB_NAME`, `DRUG_INDEX_EMBEDDINGS`, `DRUG_RULE_REVIEW_REQUIRED`, `DRUG_PLAN_MAX_CANDIDATES`, `DRUG_KB_ALLOW_EXTERNAL_LLM`, `DRUG_SECTION_VECTOR_INDEX_NAME`, `DRUG_SECTION_TEXT_INDEX_NAME`, `MCP_ENABLED`, `MCP_SERVER_URL`, `MCP_ISSUER`, `MCP_AUDIENCE`, `MCP_ALLOW_UNAUTHENTICATED_LOCAL`, `FASTAPI_PUBLIC_URL`. `test_env_example.py` green.
- `.env` (test stack): `DRUG_KB_ENABLED=true`, `DRUG_DB_NAME=clinical_drugs`, `MCP_ENABLED=true`, `MCP_ALLOW_UNAUTHENTICATED_LOCAL=false` added.
- `app/repositories/drugs.py` (separate `get_drug_db()` handle on the shared async client).
- `app/db/indexes.py`: regular/unique indexes for all drug collections; `drug_sections_vector` (vectorSearch, cosine, `numDimensions = settings.embedding_dim` = 1024, filters `source, drugId, population, sectionLabel, evidenceClass, reviewStatus`); `drug_sections_search` (BM25, `dynamic:false`; text/canonicalName/conditionName as `string`, filter fields as `token` so `drug:warfarin`-style ids match exact filters); `ensure_all_drug_indexes`; `python -m app.bootstrap.drug_indexes`.

### 3.2 ETL + HTML/table chunking + seed dose rules (Phase 1.2)

`scripts/ingest_drug_dbs.py --i-confirm-local-license` (idempotent, read-only SQLite, SHA-256 manifest in `clinical_drugs.drug_ingest_manifest`), with `app/rag/drug_etl.py` + `app/rag/drug_html.py`:

| Source | Result |
|---|---|
| GBX | 2,249 canonical ingredient entities (2,253 rows; 4 exact duplicate names skipped), 16,019 linked products (16,305 linked medicine rows; 286 links referenced duplicate/skipped ingredients). `persons`, `favorites`, `history` never queried. Prices EGP with `priceNote="catalog snapshot, not a quote"`. |
| LXP | 4,106 monographs (chapter 2 preferred over chapter 1 for shared `globalid`; 2,801 name-fallback ids), 157,109 section chunks |
| NPD | 1,355 monographs, 74,368 section chunks (population `pediatric/neonatal`) |
| MRD | 1,576 monographs (duplicate `mart_id` rows deduped; join on `mart_id`), 29,318 section chunks (population `international/off-label`) |
| Seed dose rules | **2,156** candidate rules across **61** drugs (exact formulary match; editorial preamble blocks skipped; every numeric token verified against `source.quote` via `units.number_issues`; **all `review.status="unreviewed"`**; 1,174 carry an indication; 2 carry renal bands) |
| DDI | 8,066 monograph rows; **3,224 fully resolved pairs** after adding 2,015 lexicon-only entities for DDI generic names not in GBX (entities total 4,264); unresolved sides kept as `unresolved:<itemId>` |
| 5MCC | 733 condition plans (`use="plan-checklist-only"`, ICD codes + names, sections parsed from Basics/Diagnosis/Treatment/Follow-up) |
| CLC | 217 calculator metadata rows (`executable:false`; embedded JS never executed) |

Total `drug_section_chunks`: **260,795**; `drug_monographs`: **7,037**; `drug_products`: **16,019**; `drug_entities`: **4,264**; `drug_interactions`: **8,066**; `drug_dose_rules`: **2,156**; `disease_plans`: **733**; `drug_calculators_meta`: **217**.

ETL fixes made this session:
- `drug_html.split_section_text` was O(n²) (backtracking regex over whole sections) and stalled on large Martindale sections — rewritten to linear block/sentence/table splitting with exact `charStart/charEnd` spans.
- GBX `drugId`/`normalizedName` collisions (salt stripping collapsed `calcium/sodium hydroxide → hydroxide`, `lysine - l lysine → "- l"`) broke the unique indexes — collision-safe ids + full-name fallback keys; `normalizedName` unique across all 4,264 entities.
- Entity synonyms enriched from canonical-name parts, the static brand map and GBX product brand prefixes (e.g. `warfarin → coumadin/haemofarin/marevan`, `bisoprolol → concor`, `clavulanate` part synonyms); strength suffixes stripped before exact match (`coumadin 5 mg → drug:warfarin`).
- DDI resolution widened with lexicon-only entities for DDI generic names; `in_formulary` exact match; dose-rule extraction skips editorial blocks and route-only headings and requires a dosing context.

### 3.3 Entity resolution, facts, drug knowledge, dual-plane retrieval (Phase 1.3)

- `app/rag/drugs.py`: DB-backed `EntityResolver` (with static fallback), salt/country stripping, strength-suffix stripping, combination splitting (never collapsed, `requires_human_confirmation=True`), fuzzy candidates flagged.
- `app/rag/facts.py`: weight, height, eGFR, CKD stage, BMI, Cockcroft-Gault (via calculators), allergies with class cross-reactivity, pregnancy/lactation, hepatic status (with negation handling), structured active medication list with dose text, `missing[]` + contradiction `warnings[]` derived from final values only.
- `app/rag/case_snapshot.py`: `reconcile_snapshot` clears stale "missing X" entries / absence warnings when X is populated (e.g. `labs.creatinine` present → "creatinine not recorded" removed).
- `app/rag/drug_knowledge.py`: `resolve_drug_entities`, `get_drug_profile_and_dosing`, `check_drug_interactions` (DDI pair table + LXP cross-check filtered to sections that mention the partner drug; empty active list → `blocked_missing_medications`; absent pair → `unknown_not_found` + snapshot-incompleteness warning), `search_drug_sections` (hybrid vector+BM25 weighted RRF, token-typed filter fields, query embedding via inference), `lookup_local_products`, `get_disease_plan_checklist`; all outputs JSON-safe (`ObjectId` → str).
- `app/rag/drug_plane.py`: deterministic hybrid query router (`guideline_rag`, `drug_section_rag`, `drug_dosing`, `ddi_check`, `local_product`, `checklist`, `calculator`), editable sub-query tags, typed evidence (`guidelineEvidence`, `drugSectionEvidence`, `drugSafetyChecks`, `checklistItems`, `calculatorResults`, `localProducts`), `drugContext` built through `drug_generation`. Resolves the **drug** DB handle explicitly (`resolve_drug_db`) so the guideline DB is never queried for drug data.
- `app/services/analysis.py`:
  - `preview_plan` returns per-problem `subQueries` (route-tagged) when `DRUG_KB_ENABLED=true`; `preview_retrieval` executes each tag (guideline chunks + `drugPlane` typed fields), keeping `llmCalls: 0`; `ApprovedProblem.subQueries` added to schemas (backward compatible).
  - `run_analysis` runs the drug plane after the guideline pipeline and persists the typed fields + `drugContext` + warnings in `runs.result` (zero extra LLM calls).
  - Honest gate: `honest_gate_status` → when `RERANKER_ENABLED=false` the status is `reranker_disabled_uncalibrated` (never `pass`); `gateStatus` added to retrieval results and preview.
- `app/rag/calculators.py`: pure-Python CrCl, CURB-65, CHA2DS2-VASc, HAS-BLED, IBW, AdjBW, BSA, unit conversion; `compute()` now fills missing inputs with `None` so missing data returns `status="incomplete"` + exact `missing_fields` (never 0).

### 3.4 Native FastAPI MCP server (Phase 1.4)

- `pyproject.toml` + `requirements.txt`: `fastapi[standard,mcp]>=0.169.0,<1`.
- `app/mcp_tools.py`: `mount_mcp` called from `app/main.py`; stateless Streamable HTTP at `/mcp`; HS256 `JWTVerifier` (issuer/audience enforced when configured, fail-closed 401), `MCP_ALLOW_UNAUTHENTICATED_LOCAL` only in dev; `FASTAPI_PUBLIC_URL` + `FASTMCP_HTTP_ALLOWED_HOSTS` for Docker host headers.
- 10 read-only tools: `search_guidelines`, `open_chunk`, `workspace_data_health`, `resolve_drug_entities`, `get_drug_monograph_and_dosing`, `search_drug_sections`, `check_drug_interactions`, `lookup_local_products`, `get_disease_plan_checklist`, `compute_clinical_score`. Every response carries `source_class`, `source_name`, `record_id`, `snapshot_date`, `stale_warning`, `research_flags`. Workspace tools re-check membership and deny non-members without leaking existence.

### 3.5 Generation grounding (Phase 1.5)

- `app/rag/drug_generation.py`: labelled blocks `[GUIDELINE VERIFIED]`, `[DRUG LABEL — UNREVIEWED/APPROVED]`, `[DDI SCREEN — DDI/LXP/UNKNOWN]`, `[LOCAL PRODUCT (EG) — AVAILABILITY ONLY]`, `[5MCC CHECKLIST — NOT GUIDELINE]`, `[CALCULATOR — DETERMINISTIC]`; `DRUG_KB_ALLOW_EXTERNAL_LLM=false` (or `INFERENCE_MODE=on_prem`) → `promptText` carries only the deterministic summary, `proprietaryTextIncluded=false`; `drugContext` attached to `runs.result` when drug evidence exists; the guideline-only composer path is unchanged.

---

## 4. Verification (exact results)

### 4.1 Static checks & unit suite (DB-free)

```
cd services/api
python -m ruff check app tests            -> All checks passed!
python -m mypy app                        -> Success: no issues found
VERIFIER_ENABLED=true EMBEDDING_PROFILE=pubmedbert_msmarco ASSISTANT_ENABLED=false DRUG_KB_ENABLED=false python -m pytest
  -> 1 failed, 670 passed, 12 xfailed in 43.45s
```
- The single failure is the pre-existing intentional E5 dev-ratio invariant (`test_split_assignment_is_deterministic_and_matches_committed_gold`: 153/187 = 0.818 vs 0.65–0.75), left for owner decision as instructed.
- New test files: `test_drug_etl.py` (in-memory SQLite: GBX exclusions, LXP view/chapter rules, NPD view, MRD `mart_id` join, DDI `item.item_id` join + generic preference, 5MCC, CLC, dose-rule provenance, exact spans), `test_drug_html.py`, `test_drug_entities.py` (now a **300-name golden fixture**: generics, brands, salts, country suffixes, case, combos, negatives, typos; ≥99% precision, 0 silent wrong mappings, strength-suffix stripping), `test_calculators.py`, `test_drug_knowledge.py` (DDI states, LXP partner filter, dosing view, hybrid filter clauses, RRF), `test_drug_plane.py` (router tags, typed fields, egress-gated context, preview routing with 0 LLM calls), `test_mcp_tools.py` (10 tools only, no write tools, 401 matrix incl. audience/issuer, non-member denial, envelope), `test_facts.py` extended (new facts + reconciliation).

### 4.2 Live verification — clinical_drugs + MCP + dual-plane retrieval (test data)

```
resolve_drug_entities(["warfarin","concor","coumadin 5 mg","amoxicillin and clavulanate","notarealdrug"])
  -> warfarin resolved drug:warfarin | concor resolved drug:bisoprolol | coumadin 5 mg resolved drug:warfarin
     combo ['drug:amoxicillin','drug:clavulanic_acid_-_potassium_clavulanate'] (confirm=True) | notarealdrug unresolved
get_drug_monograph_and_dosing("drug:warfarin", population="adult")
  -> sources [lexicomp, lexicomp_pediatric, martindale]; 38 dosing sections; 26 safety sections; 22 dose rules (0 approved);
     reviewStatus unreviewed; renal_function_unknown true + warning; snapshot 2026-12-29
check_drug_interactions(["drug:warfarin"], ["drug:clopidogrel","drug:amiodarone"])
  -> clopidogrel: found_ddi (Major, risk 3); amiodarone: unknown_not_found + snapshot-incompleteness warning
check_drug_interactions(["drug:simvastatin"], ["drug:clarithromycin"]) -> found_ddi_and_lxp (Major, risk 5)
check_drug_interactions(["drug:warfarin"], []) -> blocked_missing_medications
search_drug_sections("warfarin bleeding reversal vitamin K", drug_ids=["drug:warfarin"], sources=["lexicomp"])
  -> 5 hits, origins ['vector','text'] on every hit (e.g. Dietary Considerations, Dosing: Adult, ALERT: US Boxed Warning)
lookup_local_products("drug:warfarin") -> 14 products (e.g. coumadin 5mg 28t, 86.0 EGP), priceNote "catalog snapshot, not a quote"
get_disease_plan_checklist("atrial fibrillation") -> cco:5356331 "427.31 Atrial fibrillation", use plan-checklist-only
```
Known gaps in the **DDI pair table** confirmed absent: warfarin+amiodarone, warfarin+fluconazole, warfarin+ketoconazole, warfarin+amoxicillin, apixaban+ketoconazole. Closing audit (2026-12-29): `LXP_INTERACTION_LABELS` used unprefixed labels for two of three sections, so the LXP cross-check only read `Drug Interactions: Avoid Concomitant Use`; after fixing the labels to `Drug Interactions: Increased Effect/Toxicity` / `Drug Interactions: Decreased Effect`, the live screen returns `found_lxp_only` for warfarin+amiodarone, warfarin+fluconazole and warfarin+ketoconazole (raw warfarin LXP snippets: amiodarone 1, fluconazole 1, ketoconazole 1, amoxicillin 0, all in `Drug Interactions: Increased Effect/Toxicity`), while warfarin+amoxicillin and apixaban+ketoconazole remain `unknown_not_found`. Required hits confirmed: warfarin+clopidogrel (Major, risk 3), simvastatin+clarithromycin (Major, risk 5).

MCP over HTTP (`fastmcp` CLI + client against `http://127.0.0.1:8001/mcp`):
```
fastmcp list http://127.0.0.1:8001/mcp --auth <valid HS256 JWT>  -> 10 tools (exact READ_ONLY_TOOL_NAMES)
fastmcp list ... --auth none                                     -> exit 1 (HTTP 401)
no token / wrong secret / expired token / wrong audience / missing issuer -> HTTP 401
valid token (iss=clinical-rag-auth, aud=clinical-rag-mcp)       -> HTTP 200
non-member call workspace_data_health(ws)                        -> ToolError (denied, no workspace leak)
member call workspace_data_health(ws)                            -> counts + envelope + research_flags
compute_clinical_score(cockcroft_gault_crcl, 68/70/1.2/M)        -> status ok, value 58.33, envelope/flags
compute_clinical_score with missing inputs                       -> status incomplete, score null, missing_fields exact
```

Dual-plane preview retrieval against the real guideline DB + `clinical_drugs` + inference (0 LLM calls):
```
llmCalls: 0 | drugKbEnabled: True
guideline: ('warfarin dosing atrial fibrillation', 12 chunks, gateZone 'uncalibrated', gateStatus 'reranker_disabled_uncalibrated')
drugSectionEvidence: 70 hits (Dosing: Adult, Dosing: Renal/Hepatic, ALERT: US Boxed Warning, Contraindications, Monitoring, ...;
                     evidenceClass 'drug_label', reviewStatus 'unreviewed')
drugSafetyChecks: warfarin+amiodarone unknown_not_found; warfarin+clopidogrel found_ddi (Major, 3)
checklistItems: cco:5356331 427.31 Atrial fibrillation
calculatorResults: cockcroft_gault_crcl ok 58.33
localProducts: 1 bundle / 14 warfarin products | errors: []
```

Embeddings: **6,614 / 260,795** drug section chunks embedded (12 target drugs + related combos) with `qwen3_embedding_0_6b` (1024-d) through the local inference container; the remaining chunks are not embedded yet (full embedding is slow on the 4 GB RTX 3050, see limitations). BM25 works for all chunks; vector search works for the embedded subset.

`clinical_rag.chunks` unchanged: 7,325 chunks / 13 documents before and after the ETL and live checks.

### 4.3 Note on the `not-covered-stroke-aspirin` exit check

That case id does not exist in this repository (it came from an external evaluation set). The underlying invariant is enforced and tested: with `RERANKER_ENABLED=false` the gate status is `reranker_disabled_uncalibrated` (unit test `test_retrieval_units.py::test_reranker_disabled_skips_rerank_and_gate`, and live above); with reranker enabled, zero-chunk results are `insufficient_evidence` and hard-reject zones are `reject`.

---

## 5. Known limitations / remaining work

1. **Phases 2–5 are complete** (verifier hardening P0-2/P0-3/P0-6 + drug/plan atom verifier; dose rules + 12-step treatment-plan orchestrator + pharmacist review endpoints; frontend route badges/evidence cards/drug review page; doc-drift cleanup). Closing audit 2026-12-29 fixed LXP interaction labels, added `renal_bands_unparsed` signalling, hardened `plan_verifier` (GBX/5MCC citations, "safe" claims over unknown screens, GFR unit basis), recorded `workspaceId` in dose-rule review metadata/audit, and fixed GRADE certainty/hyphenation false positives in the verifier (real-data re-check: 13/13 items admitted).
2. **Drug embeddings are a subset** (6,614 / 260,795 chunks). Full embedding via `scripts/ingest_drug_dbs.py --i-confirm-local-license --embed-only` (optionally `--only-drugs ...`) is available but slow on the 4 GB laptop GPU (the inference container processed ~1 batch of 32 long chunks per ~2 minutes under memory pressure). BM25-only retrieval works for non-embedded drugs (e.g. `drug:fentanyl`: 5 hits, `origins: ['text']`, no embedding).
3. **DDI snapshot reconciliation (8,066 rows)**: 3,224 fully resolved (39.97%) and 4,842 unresolved. Unresolved breakdown: 4,329 rows have at least one dangling `item_id` (object side 1,729; precipitant side 3,153; both 553 → 4,329 rows), and 513 rows have both `item_id`s mapped but at least one generic name not uniquely resolvable (526 refs: 337 ambiguous exact matches such as Alcohol (Ethyl)→alcohol/isopropanol 148, PHENobarbital 58, hydroxide salts 30, Aspirin 29, haloperidol 20; 186 unresolved names; 3 combo names). The earlier `1,729 / 3,153` figure was the count of dangling **object / precipitant item ids**, not resolved rows. `item` has 3,468 generic (`brand_id IS NULL`) and 9,935 brand rows; resolution prefers the generic row. 1,848 resolved rows touch a lexicon-only entity. `unknown_not_found` + the snapshot warning cover the remainder honestly.
4. **Seed dose rules are a starting set** (61 drugs, 2,156 unreviewed rows, 2 with renal bands). The parser is deliberately conservative; all rows are `unreviewed` and `DRUG_RULE_REVIEW_REQUIRED=true` keeps them reference-only. 67 rules mention renal dosing/dialysis in `source.quote` but have no parsed band; they now emit `renal_bands_unparsed` (blocked when renal function is undocumented, warning otherwise; never "no adjustment required").
5. **Monographs outside the GBX catalog** (1,373 LXP titles such as amphetamine/bismuth) use `drug:<normalized>` fallback ids; DDI lexicon entities share that scheme, so most line up, but GBX product links do not exist for them.
6. **Docker images**: `api`/`worker` were rebuilt and recreated (`docker compose --env-file .env -f infra/docker-compose.yml up -d api worker`); the rebuilt API on :8000 mounts `/mcp` and lists the 10 tools (`fastmcp list http://127.0.0.1:8000/mcp --auth <token>`), and `check_drug_interactions` / `search_drug_sections` work against `clinical_drugs` (`drug_kb_enabled: true`).
7. **MCP auth**: `.env` leaves `MCP_ISSUER`/`MCP_AUDIENCE` empty, so tokens are verified by HS256 signature/expiry only (the app's own access tokens); set both to enforce issuer/audience. `MCP_ALLOW_UNAUTHENTICATED_LOCAL` stays `false`.
8. **Pre-existing intentional test failure** (`test_split_assignment_is_deterministic_and_matches_committed_gold`) untouched.
9. Local research-mode overrides used for the unit suite (`VERIFIER_ENABLED=true EMBEDDING_PROFILE=pubmedbert_msmarco ASSISTANT_ENABLED=false DRUG_KB_ENABLED=false`) because the repo `.env` is in research mode and uses Qwen3 embeddings.
