# UI, profiling, highlighting, model-discovery verification (2026-12-27)

Live stack verified: web `http://localhost:5173`, API `:8000`, inference `:8100`.
`DECISION.md` retrieval config and the 34-question test split were not changed.

## (a) Before / after per item

| Item | Before | After | Commit |
|---|---|---|---|
| 1. "to index" count | `meningitis IDSA.pdf`: `166 chunks · 130 indexed · 36 to index` — `toIndex` included 36 non-evidence chunks excluded by policy | `166 chunks · 130 indexed · 36 excluded/non-evidence · 33 parent units`; `toIndex` counts only `accepted && evidenceEligible && embed != false && !indexed`; Index button hidden/badge `All evidence chunks indexed` when 0; parent units counted separately | `8f1d88c` |
| 2. Chunker vs profile UI | "Chunking plan" page exposed editable LLM-ish strategy/max/min/overlap/headings/tables; card showed `plan: llm` | Read-only **Chunker — deterministic (fixed)**: `structure_v3`, target 220, max 500, header basic, parent off, table-row context on, verbatim text, LLM chunking control None. Editable **Document profile — scope & exclusions**: metadata title/society/year, grade system, `documentScope`, `excludePages` with guardrail note, notes. Cards show `chunker: structure_v3` + `profile: llm/fallback/manual`; semantic + population + status shown beside verbatim text; dead workspace `chunking.llmEnabled` config removed | `38ad993` |
| 3. Metadata profiling | `PROFILE_PROMPT`/fallback already slimmed; live profiles were stale (scope missing, titles not displayed, 2 fallbacks from Groq 413/429, meningitis year 2025 wrong, KDIGO title "Topic", ARDS title truncated) | Page 1–2 sent as full 5,000-char title block; max profile tokens 1,800 on Groq; strict whole-JSON validation; placeholder/filename titles rejected; title limit 500; deterministic fallback already `structure_v3`; manual `PATCH /documents/{id}/profile`; parsed title shown with filename secondary; verified metadata/scope backfilled for all 6 PDFs | `245e9b1` + backfill |
| 4. PDF highlighting | Normalized top-left rects multiplied by CSS size; exact PyMuPDF search only; no auto-scroll; rotated/cropbox pages wrong; repaired text missed | Backend returns PDF user-space rects (CropBox-aware); robust normalized word-sequence matching (ligatures, middle-dot ligature artifact, hyphen joins, line breaks, multi-column) + sentence/prefix fallback + stored-bbox fallback; frontend converts with PDF.js native `convertToViewportPoint`; auto-scrolls nearest PDF container to the highlight | `2192a26` |
| 5. Hardcoded models | `gpt-4.1-mini` defaults/lists in config/.env.example/README; static fallback catalogs; health showed `online · gpt-4.1-mini` without a model; no refresh action | Removed `EXTERNAL_LLM_MODEL(S)` / `GROQ_MODEL(S)` settings and static fallbacks; live `GET /v1/models` discovery for External/Groq/Colab with 5-min cache; `Refresh models` UI; workspace-persisted selection; honest unconfigured/error states; provider health reflects active model and catalog state | `a854c0e` |
| 6. Browser sweep | — | Real Chrome via Playwright: 10 screenshots; 0 console errors, 0 page errors, 0 failed network requests after fixes (`7ece980` removed auth-refresh 401, chunk-QA 404s, favicon 404) | `7ece980` |

## (b) Exact DB chunk breakdown (ICU Guideline Corpus)

| PDF | Stored incl. parents | Non-parent total | Accepted & indexed | `toIndex` | Excluded/non-evidence | Parent units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pulmonary embolism ESC 2019.pdf | 844 | 602 | 562 | 0 | 40 | 242 |
| meningitis IDSA.pdf | 199 | 166 | 130 | 0 | 36 | 33 |
| VAP. IDSA.pdf | 740 | 576 | 439 | 0 | 137 | 164 |
| Surviving-Sepsis-Campaign…2026.pdf | 702 | 497 | 489 | 0 | 8 | 205 |
| KDIGO-2026-AKI-AKD…March-2026.pdf | 3,072 | 2,142 | 1,663 | 0 | 479 | 930 |
| ARDS.pdf | 192 | 145 | 87 | 0 | 58 | 47 |

All six documents are `status=indexed`, `pending=0`, `failed=0`; every `toIndex` is 0 (no accepted evidence chunk left unembedded).

## (c) Metadata audit (before → after)

| PDF | Before (saved profile / doc) | Wrong or missing | After (verified from page 1–2; profile source `manual`) |
| --- | --- | --- | --- |
| pulmonary embolism ESC 2019.pdf | planSource `fallback` (Groq 413); title `None`; scope `None`; grade `""` | title not applied to doc; scope missing; grade missing; LLM profile failed | title 2019 ESC PE guideline; society ESC/ERS; year 2019; grade `esc`; scope "Adults with suspected or confirmed acute pulmonary embolism; not intended for pediatric patients or long-term CTEPH management" |
| meningitis IDSA.pdf | planSource `llm`; doc title `None` (UI showed filename); year **2025**; scope `None` | UI ignored parsed title; wrong year (actual 2004); scope missing | title "Practice Guidelines for the Management of Bacterial Meningitis"; society IDSA; year 2004; grade `idsa`; scope "Adults and children with community-acquired bacterial meningitis; not intended for neonatal meningitis or healthcare-associated/ventricular-shunt meningitis" |
| VAP. IDSA.pdf | planSource `llm`; doc title `None`; year **2025**; scope `None`; `excludePages=[1]` | wrong year (actual 2016); scope missing; page 1 already excluded (kept) | title 2016 IDSA/ATS HAP/VAP guideline; society IDSA/ATS; year 2016; grade `ssc`; scope "Adults with HAP or VAP; not intended for immunosuppressed patients or children"; `excludePages=[1]` preserved |
| Surviving-Sepsis-Campaign…2026.pdf | planSource `llm`; doc title `None`; scope `None`; `excludePages=[1]` | scope missing; title not displayed; page 1 already excluded (kept) | title "Surviving Sepsis Campaign: International Guidelines for Management of Sepsis and Septic Shock 2026"; year 2026; grade `ssc`; scope "Adults with sepsis and septic shock; not intended for pediatric patients or patients without suspected infection" |
| KDIGO-2026-AKI-AKD…pdf | planSource `fallback` (Groq 429); suggested title **"Topic"**; scope `None`; grade `""` | placeholder title from PDF metadata; LLM profile failed; scope/grade missing | title "KDIGO 2026 Clinical Practice Guideline for Acute Kidney Injury (AKI) and Acute Kidney Disease (AKD) — Public Review Draft, March 2026"; society KDIGO; year 2026; grade `kdigo`; scope "Adults with AKI or AKD; public review draft; not intended for pediatric patients or CKD without AKI/AKD" |
| ARDS.pdf | planSource `llm`; doc title `None`; suggested title truncated at 200 chars; year **2024**; scope `None` | truncated title; wrong year (actual 2017); scope missing | full ATS/ESICM/SCCM title; society ATS/ESICM/SCCM; year 2017; grade `ssc`; scope "Adults with ARDS; not intended for pediatric patients or non-ARDS causes of acute hypoxemic respiratory failure" |

**Note on live LLM re-profiling:** the current `.env` has no working generation provider (External base URL is an expired trycloudflare tunnel → DNS failure; `GROQ_API_KEY` is commented out/absent), so live LLM re-profiling could not be executed. Profiler code was fixed/tested offline; the six profiles above were backfilled through the new manual profile endpoint from verified page 1–2 text. Old `layout`/`hasTables` values from the prior profiles remain (e.g. meningitis shows "Tables: not detected" though 8 table chunks exist) until a live LLM re-profile is run.

## (d) Discovered models + active model

- `GET /workspaces/{id}/models?refresh=true`: models = `["colab"]` only.
- External: configured = true, but `GET /v1/models` fails (`[Errno -2] Name or service not known`), so `externalModels=[]` and error is shown honestly; health `offline`, `No model selected`.
- Groq: `groqConfigured=false` (`GROQ_API_KEY` absent), `groqModels=[]`, health `not configured`.
- Workspace selection: provider `groq` (from `LLM_PROVIDER=groq`), model `None`; no hardcoded fallback anywhere. Ask page shows "No models discovered for groq…" and disables Analyze; Settings shows `No models discovered`, `Refresh models`, and exact catalog error. `gpt-4.1-mini` is absent from `.env.example`, config defaults, UI, and README.

## (e) Browser verification (Playwright + Chrome, live stack)

- Console errors: **0**; uncaught page errors: **0**; failed network requests (4xx/5xx): **0** (after fixes; first pass had 1 auth-refresh 401 and chunk-QA 404s, both fixed in `7ece980`).
- Documents: meningitis card shows parsed title + filename secondary, `166 chunks · 130 indexed · 36 excluded/non-evidence · 33 parent units`, no "to index", `chunker: structure_v3`, `profile: manual`, `All evidence chunks indexed`.
- PDF viewer: OBJECTIVES chunk → page 1, 17 highlight rects, all 17 visible; table chunk → page 9, 1 table rect (height ≈ 680 px); late-page chunk → page 12, 13 rects all visible.
- Profile page: no strategy/max-token inputs or "Chunking plan" title; fixed chunker card; scope/exclusions editor; notes edit saved and persisted across full reload.
- Settings/Ask: honest model-discovery failure states; Refresh models works; no fake model; Ask disabled with clear warning.
- RAG health: `chunks_vector` READY/queryable at 1024-d (cosine); `EMBEDDING_DIM=1024`; profile `qwen3_embedding_0_6b`; reranker `bge_reranker_large`; `RETRIEVAL_MODE=finalist2`, `WEIGHTED_RRF_WEIGHT=0.6`, `WEIGHTED_RRF_K=20`, `RERANK_CANDIDATE_LIMIT=20`, `GATE_STAGE1_TOP_N=5`, `GATE_HARD_REJECT=0.15`, `GATE_PASS=0.80`; `VERIFIER_ENABLED=false` (research mode, documented); `CHUNKER_STRATEGY=structure_v3`, target 220, max 500, header basic, parent expansion off; `SEMANTIC_IN_VECTOR=false`.
- Retrieval gate checks (live Qwen3 + bge; no LLM generation):
  - Septic shock initial fluids → gate **pass** (0.9992); top sources SSC p32 crystalloids first-line, p16 ≥30 mL/kg.
  - SSC-17 → gate **pass** (0.9930); top table chunk p17 includes `70 (154) 2.1 2.1 2.1`.
  - E5-O01 → gate **gray** (0.4774); top sources are VAP/HAP empiric antibiotic chunks (febrile neutropenia is absent from the corpus).

## (f) Screenshots and remaining issues

Screenshots (Temp): `C:/Users/abdom/AppData/Local/Temp/crag-local-tests/browser-shots/`
- `01_documents.png`, `02_chunk_review.png`, `03_viewer_objectives.png`, `04_viewer_table.png`, `05_viewer_late.png`, `06_profile_page.png`, `07_profile_persisted.png`, `08_settings_initial.png`, `09_settings_external_error.png`, `10_ask_unconfigured.png`
Raw results: `docs/chunking/browser_verification.json`.

Remaining known issues:
1. **No working LLM provider in `.env`** → Ask answer runs (septic shock, SSC-17, E5-O01) and citation click-through could not be executed end-to-end; UI correctly shows unconfigured/no-model state. Provide a working External/Groq key or MedGemma endpoint, select a discovered model in Settings, then rerun Ask.
2. E5-O01 gray-zone deterministic scope guard (from prior phase) is still pending; retrieval gate is gray, LLM abstention untested.
3. Stale `layout`/`hasTables` in the six backfilled profiles until a live LLM re-profile runs.
4. Pre-existing intentional test invariant (`test_split_assignment_is_deterministic_and_matches_committed_gold`: dev ratio 0.818 vs 0.65–0.75) and `ASSISTANT_ENABLED=true` in live `.env` (makes `test_assistant_and_web_search_are_off_by_default` fail without env override) are unchanged.


## Addendum (2026-12-27): MedGemma provider wired + Ask verification completed

- Provider: External OpenAI-compatible endpoint (`EXTERNAL_LLM_BASE_URL` updated to the new tunnel, key stored only in `.env`); `GET /v1/models` returns **`medgemma-2`**; workspace **ICU Guideline Corpus** saved as `provider=external`, `model=medgemma-2` (persisted in `workspace_settings`); provider health **online · medgemma-2**; Groq still not configured.
- MedGemma is a reasoning model (returns `reasoning_content`), which made answer calls exceed Cloudflare's ~100 s tunnel limit (HTTP 524) and the original 120 s timeout. Added `EXTERNAL_LLM_DISABLE_THINKING=true` → sends `chat_template_kwargs.enable_thinking=false` (`8297cd7`); also raised `EXTERNAL_LLM_TIMEOUT_SECONDS=420` and set `EXTERNAL_LLM_MAX_TOKENS=4096`. Simple calls dropped from ~30–36 s to ~3 s.
- Found and fixed two pipeline bugs while testing:
  1. Gray-zone `NOT_FOUND` abstention was overridden by the deterministic "empiric" fallback extraction. Now `NOT_FOUND` is honored **only for gray-gate problems** (`cacbca3`), so E5-O01 abstains honestly while the verifier-enabled fallback tests still pass.
  2. Table/numeric lookup items (e.g. `70 (154) 2.1 2.1 2.1`) were dropped from `_verified_payload` because they have no 4-letter words; lookup deterministic answers now show the item instead of "No relevant guideline passage…" (`8297cd7`).

### Ask results (browser, default moderate speed, live MedGemma)

| Query | Gate | Answer | Citations / PDF |
| --- | --- | --- | --- |
| Septic shock initial fluids | **pass** 0.9986 (facet scores 0.993/0.994/0.922/0.999) | Clinical answer includes crystalloids first-line and **at least 30 mL/kg IV crystalloid within the first 3 h** (API moderate run `answer.source=llm`; browser run `answer.source=fallback` with the same 6 verified items and 30 mL/kg text) | Clicked **C7** → modal p16 *"10. For adults with sepsis-induced hypoperfusion or septic shock, we 'suggest' administering at least 30 mL/kg of IV crystalloid in the first 3 h"* → **Open PDF page** → page 16, **4 highlight rects** visible (`14_citation_modal.png`, `15_citation_pdf_highlight.png`) |
| SSC-17 (70 kg / 1.7 m) | **gray** max 0.944995 (facets 0.860/0.895/0.719/0.945; one facet below 0.80 → aggregated gray) | **2.1 litres [C8]**; item `70 (154) 2.1 2.1 2.1`; `answer.source=llm` | 8 citations on SSC p17 (C8 = table row chunk) |
| E5-O01 (febrile neutropenia) | **gray** 0.389953 (facets 0.390/0.096/0.001/0.038) | Model returned `NOT_FOUND`; abstention honored → **0 items**, question in **Not covered**, deterministic bottom line "No relevant guideline passage was retrieved for this question."; low-confidence gray-zone warning shown | 10 VAP/HAP source cards shown for inspection; no answer asserted (`13_ask_e5o01.png`) |

Browser Ask sweep: **console errors 0, page errors 0, failed network requests 0**; screenshots `10_ask_ready.png`, `11_ask_septic_shock.png`, `12_ask_ssc17.png`, `13_ask_e5o01.png`, `14_citation_modal.png`, `15_citation_pdf_highlight.png`; raw results `docs/chunking/browser_ask_results.json`, `ask_medgemma_moderate.json`.

### Remaining note

- Live LLM **document re-profiling** still fails through this tunnel with HTTP 524 (the profile prompt is too large/slow for the ~100 s Cloudflare cap even after trimming to 6 pages / 4000-char title block / 900-char other pages / 1800 output tokens). The meningitis profile was restored to its curated `manual` state after this test; all six curated metadata/scope profiles remain in place. Re-profiling can be retried when the provider is reachable without the short tunnel timeout.
- `docs/STATE.md` updated; backend suite passes except the pre-existing intentional E5 dev-ratio invariant (with `ASSISTANT_ENABLED=false` override for the live `.env` setting).


## Addendum 2 (2026-12-27): customizable grade labels, chunk-preview mismatch, `chat_template_kwargs` fallback

Design principle: the platform is **generic across medical guidelines**, not specific to the six test PDFs. Grade-system labels, scope, metadata and exclusions are free/customizable; built-in adapters (`idsa`, `kdigo`, `ssc`, `esc`, `generic`) are only optional extraction hints.

1. **Customizable grade system (`0edafb9`)**:
   - Profile UI grade system is now a free-text `<Input>` with `<datalist>` suggestions (not a restricted dropdown); `gradeSystem` accepts custom labels (`_clean_grade_system` keeps custom names, maps known aliases, treats `unknown/none/ungraded` as empty).
   - Prompt updated to allow any guideline grading style label. Browser verified: custom `NICE-custom` and `kdigo` persisted across reload; restored to `idsa`. Screenshot `16_custom_grade_ui.png`.
2. **"Chunk content differs from PDF" (`0edafb9`)**:
   - Root cause: the screenshot was **Source Viewer → Chunks tab** (`DocumentViewerPage`), whose list items used `line-clamp-4` (4-line preview with `…`) while the PDF highlights the **full** chunk text. The highlight was accurate to the full 1,004-character chunk.
   - Removed `line-clamp-4` (and added page-range label for multi-page units). Browser verified on meningitis OBJECTIVES: DOM preview **1,004 chars == API chunk 1,004 chars**, `matches_api_exactly=true`, `has_ellipsis=false`, 17 highlight rects on page 1. Screenshot `17_viewer_full_chunk_text.png`.
3. **`chat_template_kwargs` HTTP 400 + current External endpoint**:
   - External endpoint in `.env` is now Groq (`https://api.groq.com/openai/v1`), which rejects `chat_template_kwargs` with HTTP 400. Provider now retries without `chat_template_kwargs` on HTTP 400 (unit + live tested, `0edafb9`); `.env` also sets `EXTERNAL_LLM_DISABLE_THINKING=false` for Groq so it doesn't send it in the first place.
   - External model discovery filter tightened (`79daf64`) to exclude audio/TTS/prompt-guard/safeguard models; live discovered chat models: `qwen/qwen3.8-27b`, `allam-2-7b`, `openai/gpt-oss-20b`, `openai/gpt-oss-120b`. Selected workspace model: **`openai/gpt-oss-120b`** (health online · model match). The old `medgemma-2` selection on Groq was invalid (404 model_not_found).
4. **Live profiler re-test**: meningitis profile job on Groq `openai/gpt-oss-120b` completed in **4.1 s** with `planSource=llm`, no error, correct title and year 2004, `documentScope="Patients of all ages with suspected bacterial meningitis; does not address viral or fungal meningitis"`, and custom grade label `"IDSA‑USPHS grading"`. It suggested `excludePages=[1,2]`; we restored the curated manual profile (`excludePages=[]`, scope preserved) so the already-indexed corpus is not altered.
5. **Ask on current provider (`openai/gpt-oss-120b`)**:
   - Septic shock: gate pass 0.9991, `answer.source=llm`, crystalloids + ≥30 mL/kg within 3 h.
   - SSC-17: `answer.source=llm`, **2.1 L** (`【C5】` — also added full-width citation bracket support `246e40c`).
   - E5-O01: first attempt hit Groq 8K TPM 429 after back-to-back runs (UI surfaced the honest 429 error; console/network 0). After 15 s pacing: **done, gate gray, 0 items, `not_covered`**, model `openai/gpt-oss-120b`; console errors 0, failed requests 0. Screenshot `ask_E5-O01_current.png`.
   - Known operational note: Groq free tier 8K TPM rate limit can reject rapid back-to-back runs; `EXTERNAL_LLM_DISABLE_THINKING` remains available (with automatic fallback) for reasoning models that support `chat_template_kwargs`.


## Addendum 3 (2026-12-27): Semantic enrichment turned OFF, Cancel button, zombie-job fix

User report (`50-2-133.pdf`): stuck bar `Semantic enrichment 108/311 · semantic` (39%), disabled `Review chunks` / `Processing…` / `Metadata` / `Delete`, plus stale `chat_template_kwargs` HTTP 400 fallback banner. Requested: turn semantic enrichment off for now and add a Cancel button.

1. **Root causes found live**:
   - Two `semantic` jobs (`f24430fb…` on `50-2-133.pdf` in workspace `icu`, `cf1f71ca…` on `heart failure ESC.pdf` in `Teast`) sat in Mongo with `status="running"` for hours while Redis queue was empty (`ZCARD arq:queue = 0`).
   - Semantic batches used workspace `icu` model `allam-2-7b` (context window **4,096**, tiny TPM, and invalid keyed JSON → 108/108 processed chunks marked `failed` with `missing chunkIds in LLM reply: 12`). Repeated 429 retries hit ARQ's `job_timeout=900` (`905.86s TimeoutError`).
   - ARQ timeout/abort raises `asyncio.CancelledError` inside the coroutine; `semantic_chunk_task` only caught `Exception`, so Mongo `status` was never updated → permanent zombie `running` job.
   - `_document_payloads` returned the `semantic` job as `activeJob` and `isDocumentBusy` treated it as blocking, disabling document actions that were meant to stay non-blocking.
2. **Semantic enrichment disabled now**:
   - Live `.env` `CHUNK_SEMANTIC_ENABLED=false` (and `.env.example` default `false`); `EXTERNAL_LLM_DISABLE_THINKING=false` restored in `.env` (line 118 had been flipped back to `true` on host). Containers rebuilt and verified `CHUNK_SEMANTIC_ENABLED=false` in api + worker env. `chunking.py` already omits `semanticStatus="pending"` when disabled; no new `semantic` jobs auto-enqueue. `SEMANTIC_IN_VECTOR` stays `false`.
3. **Cancel endpoint + safe cancellation plumbing**:
   - `POST /api/v1/workspaces/{workspace_id}/jobs/{job_id}/cancel` (`owner`/`editor`, `ensure_verified`, audit `job.canceled`, idempotent).
   - `jobs_service.cancel_job`: sets `status="canceled"`, `error=None` in Mongo (`only_if_active=True`), sends Redis `zrem("arq:queue", job_id)` + `zadd("arq:abort", {job_id: ts})`; `WorkerSettings.allow_abort_jobs = True` so ARQ cancels running tasks without ARQ retrying them.
   - `runs_repo.update_job(..., only_if_active=True)` on `_mark_running` / `_progress` / `_mark_done` / `_mark_failed` → late worker writes never resurrect a canceled job. Every worker task catches `asyncio.CancelledError` → persists `canceled` + cleans up + audits + re-raises (no more zombie `running` docs on timeout/shutdown).
   - `chunk_semantics.enrich_document(..., is_canceled=...)` checks cancellation between batches and during 1-second-sliced backoff sleeps; partial `done` summaries are kept and unfinished chunks are NOT marked `failed`. `content.clear_pending_semantics` unsets leftover `semanticStatus="pending"` on cancel (already-enriched `semantic` texts are preserved).
4. **Non-blocking semantic UX + Cancel buttons**:
   - `DocumentOut` now returns `activeJob` (blocking jobs only: parse/chunk/profile/index/chunk_qa) and `semanticJob` (active `semantic` job, when present). `find_active_document_job` also ignores `semantic` jobs so Delete/parse guards are not blocked by enrichment.
   - `DocumentsPage.tsx`: semantic enrichment renders its own bar with an explicit **Cancel** button and `"Optional LLM chunk summaries — non-blocking"` note; `Review chunks`, `View source`, `Profile & exclusions`, `Rebuild chunks`, `Index accepted chunks`, `Metadata`, `Delete` stay enabled. Cancel buttons also added to blocking progress bars; `useJob` and page status effects treat `canceled` as a clean terminal state.
5. **Workspace model cleanup + stale banner fix**:
   - Updated `icu` (`allam-2-7b`) and `Teast` (`medgemma-2`) workspace inference model to `external` / `openai/gpt-oss-120b` via `PATCH /settings/inference` (audited). Both `50-2-133.pdf` and `heart failure ESC.pdf` re-profiled live → `planSource=llm`, `planError=None`.
   - Added bounded 429 retry to document profiler (`_generate_profile_call`, up to 3 retries honouring `retry-after` / `try again in Xs`, non-429 errors still fail fast); `heart failure ESC.pdf` had hit a transient `Limit 8000, Used 3370, Requested 5584 — try again in 7.15s` TPM window.
6. **Live verification**:
   - Both originally stuck jobs canceled via real HTTP `POST .../cancel` → `status="canceled"`, `progress` preserved (39 / 35), `activeJob=null`, `semanticJob=null`, `status="review"`; Mongo `activeJobsTotal = 0`, leftover `pending` badges = 0.
   - Real Chromium (Playwright) test on `icu` Documents page with a `running` semantic job seeded (39%, 3 `pending` chunk flags): semantic bar + Cancel button visible, `Review chunks` rendered as active link, `Metadata` and `Delete` enabled. Clicked **Cancel** → bar disappeared, toast `"Semantic enrichment canceled"`, Mongo job `status="canceled"`, 3 `pending` flags cleared, `audit.canceled` count 1, `activeJobsTotal=0`. `heart failure ESC.pdf` also clean (`profile: llm`, no semantic bar, no 413 banner). **Console errors: 0; HTTP/network errors: 0.** Screenshots: `18_semantic_cancel_running.png`, `19_semantic_cancel_after.png`.
   - Tests: new `test_job_cancel.py` (11 tests: zombie-job ARQ `task.cancel()` regression, cooperative cancel during 429, non-blocking `activeJob`, workspace scoping, tenant idempotency, route audit) and `test_profile_rate_limit.py` (3 tests); audit coverage ratchet includes `job.canceled`. Full backend run: **549 passed, 12 xfailed** (excluding only pre-existing intentional E5 ratio invariant and the `transformers`-dependent tokenizer test absent from the API image); `tsc --noEmit` clean; 11 frontend Vitest tests pass.
   - Post-verification note: ~3.5 minutes after the Cancel browser check, the user (`demo@clinicalrag.app`, `5118bb…`) deleted both `50-2-133.pdf` (`15:31:55Z`) and `heart failure ESC.pdf` (`15:32:03Z`) via the UI **Delete** button (`document.deleted` audit events, HTTP 200) — confirming Delete is unblocked once semantic jobs are not occupying `activeJob`. The live corpus is now the 6 curated PDFs + PE ESC 2019 (7 documents total).


## Addendum 4 (2026-12-28): Dev-only LLM prompt inspector (dry-run, zero LLM calls)

Requested: a dev-only page that shows the exact text that would be sent to the LLM at every step (upload → sampled pages + profile prompt; Consultant and Assistant modes with analysis, retrieved chunks, post-draft prompts), with **no LLM calls** from the page.

1. **Backend**
   - New router `services/api/app/api/v1/dev_llm_inspector.py` under `/workspaces/{workspace_id}/dev/llm-inspector` with `GET /status`, `POST /profile-preview` (multipart upload), `POST /documents/{id}/profile-prompt`, `POST /documents/{id}/semantic-prompts`, `POST /documents/{id}/chunk-qa-prompt`, `POST /snapshot-prompt`, `POST /consultant/dry-run`, `POST /assistant/dry-run`. Registered in `app/api/v1/router.py`.
   - Gating: `DEV_LLM_INSPECTOR_ENABLED=true` **and** non-production `ENV` (`development/dev/local/test`); otherwise every route returns 404 (`_require_dev_inspector`).
   - Zero-LLM guarantee: `services/api/app/services/inference.py` adds `DryRunBlocked`, `dry_run_scope()` (ContextVar), `build_external_payload()` and `preview_outbound_call()` (masked headers/payload preview). `InferenceService.generate()` raises `DryRunBlocked` after redaction, before any provider dispatch; `embed`/`rerank` are allowed and counted. Responses always report `llmCalls: 0` and `networkCalls {llm, llm_attempts_blocked, embed, rerank}`.
   - Pure prompt builders extracted from production code so previews equal real prompts: `document_profile.build_profile_prompt`, `chunk_semantics.build_semantic_batch_prompt`, `chunk_qa.qa_stats_and_sample` / `build_qa_prompt`, `case_snapshot.build_snapshot_prompt`, `semantic_gate.build_gate_payload` / `build_gate_prompt`, `assistant.build_assistant_general_prompt` / `build_compaction_prompt`, `pipeline.build_plan_prompt` / `build_query_plan_prompt` / `build_answer_prompt` / `build_composer_prompt` / `build_summary_prompt`, `documents.extract_pages_from_pdf`. `ExternalLLMProvider.generate` now shares `build_external_payload`.
2. **Frontend**
   - New page `apps/web/src/pages/DevLlmInspectorPage.tsx` at `/w/:workspaceId/dev/llm-inspector` (route in `App.tsx`), sidebar entry "LLM Inspector" with a `DEV` badge shown only when `/dev/llm-inspector/status` succeeds (`AppLayout.tsx`). Tabs: Document profile (upload preview + existing doc), Semantic enrichment, Chunk QA, Case snapshot, Consultant, Assistant. Each prompt card toggles raw prompt / sent (redacted) text / outbound HTTP (method, endpoint, masked headers, payload) with copy.
3. **Tests**
   - New `services/api/tests/test_dev_llm_inspector.py` (16 tests): 404 gating (disabled flag, production ENV, enabled in dev), `dry_run_scope` blocks `generate` and counts embed/rerank, outbound preview payload + secret masking (External/Groq/Colab), consultant dry-run (question, mock plan/draft, case mode, smalltalk), assistant dry-run (memory/history, tool preview not executed), chunk QA prompt, semantic prompt batching (eligible-only), snapshot redaction, profile upload preview persists document + pages + deterministic chunks + audit with zero LLM calls.
   - Full backend run in the disposable API test container: **549 passed, 12 xfailed, 2 failed** — both failures are the known pre-existing excluded ones (`test_check_embedder_truncation` needs `transformers`, absent from the API image; `test_split_assignment_is_deterministic_and_matches_committed_gold` is the pre-existing E5 dev-ratio invariant). 563 tests collected including the 16 new ones.
   - Ruff clean on all changed backend files; `tsc --noEmit` clean; 11 frontend Vitest tests pass.
4. **Live verification (real Chromium via agent-browser against the Docker stack)**
   - Live `.env` has `DEV_LLM_INSPECTOR_ENABLED=true` (ENV=development); containers rebuilt with the documented `docker compose --env-file .env -f infra/docker-compose.yml up -d api worker web`.
   - API smoke: `/status` 200 enabled; `consultant/dry-run` returned 12 chunks, gate `pass`, `embed: 4`, `rerank: 4`, `llmCalls: 0`, `llm_attempts_blocked: 0`, post-draft `status: ok` with 2 verified items and semantic_gate/summary/composer prompts; `assistant/dry-run` returned 12 chunks, gate `gray`, `embed: 4`, `rerank: 4`, `llmCalls: 0`; `snapshot-prompt` redacted 1 EMAIL; `profile-prompt` (meningitis, 6 sampled pages), `semantic-prompts` (199 total units, 130 eligible targets, 11 batches, OFF note), `chunk-qa-prompt` (166 chunks, 12-chunk sample, 1 fallback issue), `profile-preview` upload (3 pages, 7 chunks stored, status `review`, 0 LLM calls).
   - Browser: nav shows "LLM Inspector DEV"; all six tabs exercised (upload preview saved 3-page PDF with 7 chunks; existing-doc profile prompt; semantic; chunk QA; snapshot with `EMAIL: 1 redacted`; Consultant question-mode dry-run showing query-plan prompt, retrieval trace with `gate: pass`, 12 chunks, answer prompt, post-draft with semantic gate/summary/composer prompts and `VERIFIER_ENABLED=false` note; Assistant dry-run showing memory/history, retrieval `gate: gray`, answer prompt, general fallback, compaction note). **19 API calls all 200; console errors 0; page errors 0; failed requests 0; every result card showed `LLM calls: 0`.**
   - Screenshots: `20_dev_inspector_profile.png`, `21_dev_inspector_consultant.png`, `22_dev_inspector_assistant.png`, `23_dev_inspector_chunk_qa.png`, `24_dev_inspector_semantic.png`.
   - Cleanup: both preview documents created during verification (`dev-inspector-preview.pdf`, `dev-preview.pdf`) were deleted via API; workspace **ICU Guideline Corpus** is back to the 6 curated documents.
   - Environment notes found during verification: the host inference server on `127.0.0.1:8100` had been started directly from `services/inference/server.py` with a mismatched token; restarted via the temp launcher (`start_server.py`, reads `LOCAL_INFERENCE_TOKEN` from `.env`, `USE_VLLM=false`). Also `docker compose` was first run from `infra/` without `--env-file .env`, which made `COLAB_TOKEN` fall back to `change-me` (embed/rerank 401); recreated from the repo root with `--env-file .env`. README troubleshooting updated with this pitfall.


## Addendum 5 (2026-12-28): Page-by-page chunking option (Option A)

Requested: an option to chunk documents page by page, tried as Option A (page-scoped `structure_v3`) while keeping the current default chunking untouched.

1. **Backend**
   - `ChunkingPlan.pageByPage: bool = False` (`models/schemas.py`); `DocumentProfileUpdate.pageByPage` optional. Default off = existing behavior byte-identical.
   - `document_profile._coerce_plan(..., page_by_page=...)` preserves the manual choice; `_fallback_plan()` and LLM profile parsing keep it `False` (the LLM can never enable it). `PATCH /documents/{id}/profile` and `PATCH /documents/{id}/chunking-plan` persist it and audit `details.pageByPage`.
   - `rag/chunk_units.py`: `build_units(..., page_by_page=True)` delegates to `_build_units_per_page`: each non-excluded page is cut independently with the same structure_v3 rules (rec/child/table/parent units, headings, tables). Document-wide boilerplate detection and the recommendation grade adapter are computed once and reused per page; section labels carry forward to continuation pages (labels only); parent keys are remapped per page; every unit is forced to `pageStart == pageEnd == page` and `planStrategy="page_by_page"`. Optional `adapter` / `boilerplate_keys` params let the wrapper reuse document-wide decisions.
   - `rag/chunker.py`: `chunk_pages` passes `page_by_page=bool(plan.get("pageByPage"))` to `build_units`; legacy v2 path skips `_merge_cross_page_continuation` when enabled. `services/chunking.py` defaults `pageByPage=False` and records `metadata.planStrategy="page_by_page"`, `metadata.pageByPage=true`. `chunkerVersion` stays `"3"`, so retrieval/indexing/filtering are unchanged.
   - Embedder limit noted while implementing: profile `qwen3_embedding_0_6b` declares `document_max_seq_length=32768` (dim 1024), but the API container has no `transformers`, so `embed_tokens.get_token_counter` uses the conservative fallback (`max_seq_length=350` assumed, `ceil(chars/3)` tokens) — that 350-token estimate is the effective chunker limit in the running Docker stack. Documented in README.
2. **Frontend**
   - `DocumentPlanPage.tsx`: "Chunk page by page" checkbox in the chunker card (default off, reflects `plan.pageByPage`, included in the save/rebuild payload); Strategy row shows `structure_v3 · page by page` when enabled. `lib/types.ts` updated.
3. **Tests**
   - New `services/api/tests/test_page_by_page_chunking.py` (10 tests): default-off identical to current structure_v3 (which can span pages), page-by-page units never cross pages and are verbatim substrings of their page, structure units kept + section labels carried, unique parent keys resolving `parentId`, excluded pages skipped, long page split within the page, `chunk_pages` dispatch + evidence eligibility, `_coerce_plan` only accepts explicit human flag, PATCH profile/chunking-plan persistence + audit.
   - Full backend run: **559 passed, 12 xfailed, 2 failed** (same two known excluded failures: `transformers` missing for `test_check_embedder_truncation`; pre-existing E5 dev-ratio invariant). Ruff clean; `tsc --noEmit` clean; 11 Vitest tests pass.
4. **Live verification**
   - Uploaded a temporary 3-page PDF (`page-by-page-test.pdf`, doc `2e65f0295e7a494695e4633a3c345539`) via the dev inspector profile-preview: default plan gave **7 chunks with cross-page units** (`rec` p1–2 "We recommend reassessing…the patient frequently…", `child` p1–3), `planStrategy="page_bounded"`.
   - Browser: opened *Profile & chunking*, checked **Chunk page by page**, clicked **Rebuild chunks with deterministic chunker**. Plan `pageByPage=true`, `planSource=manual`; result **9 chunks, every one `pageStart == pageEnd == page`**, `metadata.planStrategy="page_by_page"`, all 3 parent units per page. Accepted 8 chunks (bulk-accept) + index job done: **9/9 indexed**, document status `indexed`. Consultant dry-run on the workspace: 12 chunks, gate `pass`, `llmCalls: 0`, embed 4 / rerank 4 — retrieval pipeline unaffected.
   - Unchecked the box + rebuilt in the browser: plan `pageByPage=false`; **7 chunks with cross-page units back** (`rec` p1–2, `child` p1–3), `planStrategy="page_bounded"` — current behavior preserved when off.
   - Browser session: 30 API calls all 200/202, **0 console errors, 0 page errors, 0 failed requests**. Screenshot `25_page_by_page_plan.png`.
   - Cleanup: temp document deleted via API (200); the 6 curated corpus documents are unchanged. (An unrelated `cap-clinical-pathway-final-online.pdf` appeared in the workspace outside this test and was left untouched.)


## Addendum 6 (2026-12-29): GPU embedder/reranker as an optional compose overlay + simplified README

Requested: run only the embedder + reranker as a Docker container on the GPU instead of the manual host server, keep the current stack untouched otherwise, make the README run instructions simple, and snapshot the pre-change state with a tag.

1. **Snapshot**: working tree was clean at `568f3da`; annotated tag `local-inference` created at that commit (Git rejects spaces in ref names, so "Local inferance" became `local-inference`).
2. **Compose / image**
   - New optional overlay `infra/docker-compose.gpu.yml`: `inference` service (build context repo root, `services/inference/Dockerfile`, `gpus: all`, `restart: unless-stopped`, `USE_VLLM=false`, `MAX_LOADED_MODELS=${MAX_LOADED_MODELS:-2}`, `INFERENCE_TOKEN=${LOCAL_INFERENCE_TOKEN}`, `127.0.0.1:8100:8000`, token-authenticated `/health` healthcheck, cache volume `${HF_CACHE_DIR:-model_cache}` → `/root/.cache/huggingface`) plus `COLAB_BASE_URL=http://inference:8000` overrides for `api` and `worker`.
   - Base `infra/docker-compose.yml` no longer carries the stale vLLM-based `inference` service or `model_cache` volume; it stays CPU-only and still defaults to `host.docker.internal:8100`.
   - New `services/inference/Dockerfile`: `pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime` + `sentence-transformers==4.1.0`, `transformers==4.57.6`, `fastapi`, `uvicorn`, `pydantic`, `httpx`; no vLLM, no LLM. Previous vLLM image kept as `services/inference/Dockerfile.vllm`.
   - `.env.example`: added optional `HF_CACHE_DIR=` (empty default → named volume; added to `INFRA_ONLY_KEYS` in `test_env_example.py`), updated token/URL comments for the overlay. `services/inference/README.md` refreshed (removed the stale "Legacy" banner).
3. **README**: Quick start rewritten to three simple steps (create `.env` with 3 secrets → start stack with GPU overlay or base stack → sign in and use it) plus stop command; "Inference server options" now A = Docker GPU overlay (recommended), B = host-native, C = Colab, with corrected token/URL wiring (`COLAB_DOCKER_BASE_URL`, not `COLAB_BASE_URL`, for containers).
4. **Live verification**
   - Stopped the host-native `server.py` (PID 15620, port 8100 freed). Built `clinical-rag-inference` (base image pull ~5 min, 12.6 GB; image build ~2 min) and started `docker compose --env-file .env -f infra/docker-compose.yml -f infra/docker-compose.gpu.yml up -d inference api worker`.
   - Live `.env` sets `HF_CACHE_DIR=D:/clinical-rag-platform/.cache/huggingface` (local-only, not committed) so the container reused the existing weights without re-downloading.
   - `clinical-rag-inference-1` healthy; `/health` → `device=cuda`, `use_vllm=false`, `max_loaded_models=2`. `torch 2.9.1+cu128 cuda_available True` inside the container; `nvidia-smi` in container: RTX 3050 Laptop 4 GB, 2,876 MiB used while loading.
   - From the `api` container (`COLAB_BASE_URL=http://inference:8000`): embed `qwen3_embedding_0_6b` → 1×1024 in 35.8 s (first load), rerank `bge_reranker_large` → `[0.0001, 0.0439]` in 45.6 s (first load). `/health` then lists loaded `qwen3_embedding_0_6b` + `bge_reranker_large`, `peak_vram_mb=2428.72`.
   - Consultant dry-run through the API: 200 in 7.8 s, **12 chunks, gate pass, `llmCalls: 0`, embed 4 / rerank 4**, post-draft `ok`.
   - `api` and `inference` both report healthy in `docker ps`; base `docker compose config` still validates (CPU-only path unchanged).
   - Tests: `test_env_example.py` + `test_dev_llm_inspector.py` + `test_page_by_page_chunking.py` → 35 passed. Full backend suite: **559 passed, 12 xfailed, 2 failed** (same two known excluded cases: missing `transformers` for the tokenizer test; pre-existing E5 dev-ratio invariant). The layout guard `test_embedder_profiles.py::test_inference_image_copies_the_canonical_registry` was updated to assert the new GPU overlay (`infra/docker-compose.gpu.yml`, `context: ..`) instead of the removed base-compose inference service.


## Addendum 7 (2026-12-29): Reranker turned off + speed mode removed

Requested: turn the reranker off and remove the speed mode (Quick / Moderate / Thinker).

1. **Reranker off**
   - New setting `RERANKER_ENABLED` (`config.py`, default `true`; `.env.example` documents it; live `.env` sets `false`). `RERANKER_PROFILE` stays configured (`bge_reranker_large`) but is unused while disabled.
   - `AtlasRetriever.retrieve` (`services/analysis.py`): when disabled it does **not** call `inference.rerank` and does **not** compute the 3-zone gate. Finalist 2 keeps the weighted-RRF order (RRF score used as the displayed score); the legacy branch skips the rerank call and threshold. Result carries `gateZone="pass"`, `gate={"zone": "pass", "disabled": true, "reason": "reranker_disabled", ...}`, `rerankFailed=false`, `degraded=false`; trace records `stages.rerank.skipped=true` and `stages.gate.disabled=true`.
   - `GET .../dev/llm-inspector/status` now returns `rerankerEnabled`; the inspector header shows `reranker: off` when disabled.
2. **Speed mode removed**
   - `rag/model_registry.py`: removed `SpeedProfile`, `SPEED_PROFILES`, `speed_profile`; `normalize_reasoning(profile, requested)` now defaults to `low` (or the first supported effort) with no speed-based priority list.
   - Removed `speedMode` from `AnalyzeIn`, `AssistantChatIn`, `ConversationCreateIn`; `create_run` / `create_conversation` no longer take/store it; `analysis.py` and `assistant.py` use published-config/settings values directly (maxProblems 8, maxQueriesPerProblem 4, maxTotalQueries 24, maxChunks 12, topK 12, vector candidates 300 / limit 80 from settings; composer always on); `/models` no longer returns `speeds`.
   - Dev inspector backend/frontend: `speedMode` removed from both dry-run bodies and tabs; `retrievalConfig` no longer includes `speedMode`.
   - Frontend: removed Speed selector from Ask and Assistant, speed badge from Ask result, Speed row from Assistant info card, Speed mode selects from both inspector tabs; `SpeedProfile` / `speeds` / `speedMode` types removed.
3. **Tests**
   - Updated `test_labs_registry.py` (reasoning fallback without speed profiles); added `test_reranker_disabled_skips_rerank_and_gate` in `test_retrieval_units.py` (rerank never called, gate disabled/pass, RRF order kept, trace `skipped=true`).
   - Full backend suite: **560 passed, 12 xfailed, 2 failed** (same two known excluded cases: missing `transformers`; E5 dev-ratio invariant). Ruff clean; `tsc --noEmit` clean; 11 Vitest pass.
4. **Live verification**
   - Live `.env` has `RERANKER_ENABLED=false`; `api`, `worker`, `web` rebuilt/recreated with the GPU overlay (inference container unchanged).
   - `GET .../dev/llm-inspector/status` → `rerankerEnabled: false`; `GET .../models` has no `speeds` key.
   - Consultant dry-run (ICU corpus, "Initial management of septic shock in adults"): **embed 4 / rerank 0**, 12 chunks, `gateZone: "pass"`, `gate.disabled: true`, post-draft `ok` (semantic_gate/summary/composer prompts), `llmCalls: 0`. Assistant dry-run: **embed 3 / rerank 0**, 12 chunks, gate pass.
   - Browser: Ask page shows only Reasoning (no Speed), Assistant has no speed selector/row, Inspector shows `reranker: off` and no Speed mode selects. No console/page errors.


## Addendum 8 (2026-12-29): LLM-decided query count (user max) + manual chunking methods after parsing

Requested: (1) stop forcing a fixed number of queries — let the LLM decide how many queries it needs, with only a user-set maximum; (2) add tokenizer-window, whole-page and related-pages chunking methods alongside `structure_v3`, table/figure aware; (3) parse should not auto-chunk — the user selects the chunking method after parsing. Confirmed choices: all three new methods, "Parse + profile, no chunk", max queries per problem, keep top-12 per query.

1. **Query planning**
   - `AnalyzeIn.maxQueries` (1–20, optional) added; Ask form has a **Max queries** input (default 4) sent with `/analyze`; `prepare_run`/`create_run` store `maxQueries` on the run; `run_analysis` uses it as the per-problem upper bound (and raises the total-query cap to `max(config, maxQueries × maxProblems)` capped at 120).
   - `pipeline.question_plan`: when the LLM returns queries they are used **only** (sanitized and capped at max) — no deterministic padding; `question_problem` deterministic queries are used only when the rewrite fails/returns empty. `QUERY_PLAN_PROMPT`/`PLAN_PROMPT` instruct the LLM to choose 1..max queries without padding.
   - `_merge_plan(..., max_queries)`: merged query/facet lists cap at `max_queries`; rule-generated problems only add topics not already covered (they never append fixed queries to an LLM problem). `add_empiric_facet` runs only when the plan was not LLM-generated.
2. **Chunking methods + parse workflow**
   - `parse_document` now extracts pages and runs the LLM profile, then stops with status `parsed` (no `chunk_document` call, no semantic enqueue). `chunk_only` (`POST .../chunk`) remains the explicit chunking step.
   - New `rag/page_chunkers.py`: `whole_page` (one chunk per page, split within the page when over the tokenizer cap), `related_pages` (merge consecutive pages of the same section while ≤ cap), `tokenizer` (sentence-aligned sliding windows across pages with optional `overlapTokens`). All use the embedder tokenizer limit, emit `child`/`table` units (`chunkerVersion="3"`), keep tables as separate `table` units with `tableContext`/`tableBBox`/`tableRows`, never split figure captions and flag `figureAdjacent`. `chunker.chunk_pages` dispatches new methods; `chunk_document` sizes them with the token counter and sets `metadata.planStrategy = method`.
   - `ChunkingPlan.chunkerStrategy` / `DocumentProfileUpdate.chunkerStrategy` accept `structure_v3 | whole_page | related_pages | tokenizer`; manual PATCH profile/chunking-plan persists + audits it (`pageByPage` only allowed with structure_v3); LLM profile parsing cannot set the method.
   - UI: parsed badge + "Choose chunking method" action on Documents; `DocumentPlanPage` method selector + "Chunk document"/"Rebuild chunks" (page-by-page checkbox only for structure_v3); Ask "Max queries" input.
3. **Tests**
   - New `tests/test_page_chunkers.py` (8 tests: whole page + table unit, long-page split, related pages grouping/heading boundary, tokenizer cross-page verbatim windows, excluded pages + dispatch + eligibility, `_coerce_plan` manual-only method, PATCH profile persistence/audit, parse stops at `parsed` with zero chunks).
   - New `tests/test_query_planning.py` (5 tests: LLM-only queries, deterministic fallback on empty LLM, cap at max, `_merge_plan` no rule padding + cap, `maxQueries` bounds).
   - Full backend suite: **573 passed, 12 xfailed, 2 failed** (same two known excluded cases: missing `transformers`; E5 dev-ratio invariant). Ruff clean; `tsc --noEmit` clean; 11 Vitest pass.
4. **Live verification**
   - Temp 3-page PDF uploaded to ICU workspace → `POST .../parse` done → document status **`parsed`**, `chunkStats.total = 0`, no chunks, profile present (`planSource=llm`, method `structure_v3`).
   - Browser: Documents card shows `parsed` + **Choose chunking method**; plan page shows **Chunking method** selector with the four options, page-by-page checkbox and **Chunk document**; Ask page shows **Max queries**.
   - API method rebuilds on the same temp doc: `whole_page` → 3 chunks, all `pageStart == pageEnd == page`; `related_pages` → 1 chunk spanning pages 1–3; `tokenizer` → 2 chunks with a cross-page window; `structure_v3` → 7 chunks (cross-page units as before). All `metadata.planStrategy` matched the selected method; document status `review`; temp doc deleted afterwards.
   - Live Ask (`POST /workspaces/{ws}/analyze` with `maxQueries: 2`): run done, `plan_debug = {llm_queries: 1, fallback_used: false, max_queries: 2}`, plan queries = 1 (the LLM's own single query, no deterministic padding), evidence covered 1/1.


## Addendum 9 (2026-12-29): Real Qwen3 tokenizer in the API image — whole page / related pages per chunk

Requested: add `transformers` (tokenizer only, no torch) and make `whole_page` keep a whole page in one chunk and `related_pages` keep related pages in one chunk.

1. **Tokenizer**
   - `transformers==4.57.6` added to `services/api/requirements.txt` and `services/api/pyproject.toml`; API image rebuilt (no torch installed in the API image — verified `import torch` fails while `AutoTokenizer` works).
   - `embed_tokens._read_max_seq_length` now accepts `tokenizer.model_max_length` up to 131072 (Qwen3 reports 131072) instead of falling back to 350 when >4096; huge placeholders (e.g. 1e30) still fall back.
   - `chunking.chunk_document` caps the effective limit at the active embedder profile's `document_max_seq_length` (Qwen3 `qwen3_embedding_0_6b`: 32768 — the same value the inference server sets as `model.max_seq_length`), while counting with the real tokenizer.
   - GPU overlay now mounts the Hugging Face cache into `api` and `worker` too (`${HF_CACHE_DIR:-model_cache}:/root/.cache/huggingface`), so the tokenizer loads from the shared cache without network.
2. **Effect on chunking**
   - `whole_page`: a normal page fits in one chunk (1079-char page ≈ 280 real tokens ≪ 32768 limit) — one chunk per page; only a page above `embedder_limit − 48` tokens would split within the page.
   - `related_pages`: consecutive pages of the same section merge into one chunk up to the 32768 limit (whole section / related pages in one chunk).
   - `structure_v3` target/max (220/500) and `tokenizer` windows (target 220) are unchanged; `overLimit` flags now use real token counts.
3. **Tests**
   - Added `test_whole_page_keeps_page_whole_at_profile_limit`, `test_related_pages_groups_pages_at_profile_limit`, `test_tokenizer_large_model_max_length_is_accepted` to `tests/test_page_chunkers.py`.
   - Full suite with `transformers` installed in the test container: **578 passed, 12 xfailed, 1 failed** — only the pre-existing E5 dev-ratio invariant remains (`test_check_embedder_truncation` now passes because the tokenizer is available).
4. **Live verification**
   - API container: `get_token_counter("Qwen/Qwen3-Embedding-0.6B").info()` → `source: transformers.AutoTokenizer(Qwen/Qwen3-Embedding-0.6B) / tokenizer.model_max_length`, `maxSeqLength: 131072`, `estimated: False`; profile limit 32768 → effective chunker limit 32768; `torch` not installed.
   - Temp 3-page PDF (1079 / 1024 / 793 chars per page) uploaded → parsed → chunked: `whole_page` → **3 chunks, one per page** (`pages 1–1`, `2–2`, `3–3`); `related_pages` → **1 chunk spanning pages 1–3** (2898 chars). Temp doc deleted.


## Addendum 10 (2026-12-29): Doctor validates the LLM search plan + gender identity removed

Requested: (1) remove "Gender identity" from case analysis; (2) the doctor must validate the sub-queries generated by the LLM for each problem before retrieval continues.

1. **Gender identity removed**
   - `case_snapshot.py`: `PatientSnapshot.genderIdentity` field removed; `SNAPSHOT_PROMPT` no longer asks for gender identity (sex at birth, pregnancy/postpartum kept); removed the deterministic regex that filled `genderIdentity` from "woman/man/non-binary" and its warning. Old snapshots with the field still validate (extra ignored) and the field is dropped from output.
   - Frontend: `genderIdentity` removed from `PatientSnapshot` type, the snapshot editor field and the add-patient default. Live `/analyze/extract` returns patient keys without `genderIdentity` (sexAtBirth still extracted); browser snapshot editor has no "Gender identity" field.
2. **Doctor validation of sub-queries**
   - Backend: new `POST /workspaces/{ws}/analyze/plan` (`AnalyzePlanIn`) → `analysis_service.preview_plan` runs only planning (snapshot extraction if needed, `make_plan`/`question_plan`, cap/add-empiric/glossary expansion) with no retrieval and no run record; returns `problems[{title, queries, facets}]`, `planSource`, `planDebug`, `limits`, and `smalltalk` for smalltalk.
   - `AnalyzeIn.approvedPlan: list[ApprovedProblem]` (`title`, 1–20 `queries`), stored on the run (`approvedPlan`); `run_analysis` passes it to `pipeline.analyze(..., approved_plan=...)`, which builds the plan from the approved queries only (`plan_source="doctor_approved"`, `plan_debug={"approved": true, problems, queries}`), skips planning LLM calls, `cap_total_queries`, `add_empiric_facet` and glossary expansion; an empty approved plan raises an explicit error.
   - Frontend Ask flow: "Analyze"/"Confirm" now call `/analyze/plan` first and show **Validate search plan** card — editable problem title, per-problem query inputs, remove query, "+ Add query" (capped at Max queries), remove problem, Regenerate plan, Cancel, **Approve & run analysis**. Approve sends `approvedPlan` with `/analyze`; changing the message or snapshot clears the draft. Smalltalk skips validation and starts the run directly.
3. **Tests**
   - Added `test_approved_plan_skips_llm_planning_and_uses_exact_queries`, `test_approved_plan_empty_raises` (`test_pipeline_flow.py`); `test_approved_plan_schema_and_gender_identity_removed` (`test_query_planning.py`).
   - Affected suites pass (67 tests); frontend `tsc --noEmit` clean, 11 Vitest pass. Full backend suite: **582 passed, 12 xfailed, 1 failed** — only the pre-existing E5 dev-ratio invariant remains.
4. **Live verification**
   - `POST /analyze/plan` with `maxQueries=3`: returned 1 problem with 3 LLM queries (`initial fluid resuscitation…`, `empiric antimicrobial therapy…`, `vasopressor selection and dosing…`), limits `{3, 8, 24}`.
   - Approved run with edited queries (`initial fluid resuscitation guidelines…`, `norepinephrine first-line vasopressor septic shock dose`): run done, `plan_source=doctor_approved`, `plan.queries` exactly the approved two queries, `plan_debug={approved: true, problems: 1, queries: 2}`, evidence covered 1/1, `llmCalls: 2` (no planning call).
   - `/analyze/extract` on a case mentioning "woman": patient keys have no `genderIdentity`, `sexAtBirth=female`.
   - Browser: sample case → **Review case** → snapshot editor has no "Gender identity"; **Confirm & generate plan** → **Validate search plan** card with plan source badge, per-problem query inputs, "+ Add query", Cancel / Regenerate plan / Approve & run analysis; no console errors.


## Addendum 11 (2026-12-29): Retrieved chunks per query shown before the LLM answer

Requested: after validating the problems/sub-queries, show the chunks retrieved for each query before the LLM drafting step.

1. **Backend**
   - New `POST /workspaces/{ws}/analyze/retrieve` (`AnalyzeRetrieveIn {problems: ApprovedProblem[], includeDraft?}`, `analysis_service.preview_retrieval`): builds `AtlasRetriever` with published retrieval config (topK, minRerank, includeDraft) and calls `retrieve(query)` per approved sub-query; no LLM calls and no run record. Returns `problems[{title, queries[{query, chunks[], count, gateZone, degraded, error?}]}]` where each chunk has `chunkId, documentId, label (society/year/status), section, page, strength, score, text, table, unitType, evidenceEligible`, plus `retrieval {topK, minRerank, includeDraft, llmCalls: 0}`.
2. **Frontend (AskPage)**
   - Plan card button is now **Approve & retrieve chunks** (calls `/analyze/retrieve`). Result renders a **Retrieved chunks per query** card: per problem → per sub-query header (query text, `N chunks`, gate badge, error if any) and expandable chunk rows (`#`, label, section, page, TABLE badge, score, full text). Footer: **Back to plan** and **Continue to LLM answer** (starts `/analyze` with the approved plan). Editing the plan/message/snapshot or regenerating clears the preview.
3. **Tests**
   - Added `test_preview_retrieval_returns_chunks_per_query` (`test_query_planning.py`): fake retriever returns chunks per query, asserts per-query queries/chunks/label/section/score and `llmCalls: 0`. Full backend suite: **583 passed, 12 xfailed, 1 failed** — only the pre-existing E5 dev-ratio invariant remains; `tsc --noEmit` clean; 11 Vitest pass.
4. **Live verification**
   - `POST /analyze/retrieve` with 2 queries: 200, `retrieval {topK: 12, minRerank: 0.3, includeDraft: false, llmCalls: 0}`, query 1 → 12 chunks, query 2 → 7 chunks with label `Surviving Sepsis Campaign 2026 (FINAL)`, sections, pages, RRF scores.
   - Browser: question "Initial management of septic shock in adults" → **Generate plan** → **Validate search plan** → **Approve & retrieve chunks** → **Retrieved chunks per query** card (`LLM calls: 0`, 12/11/12 chunks per query, Back to plan / Continue to LLM answer) → **Continue to LLM answer** → run completes with **Clinical answer / BOTTOM LINE**; no page errors.

Follow-up (same day): the plan card now labels each block explicitly — **Problem N** → **Problem title** input → **Sub-queries for this problem (n/max)** with the query inputs indented under a left border; the retrieval preview card also shows **Problem N** above each problem title. Verified in browser: `PROBLEM 1`, `Problem title`, `SUB-QUERIES FOR THIS PROBLEM`, `1/4`.


## Addendum 12 (2026-12-29): `plan: rules` badge explained + External payload `max_tokens` fix

Observed: plan preview card showed the badge `plan: rules` with a single deterministic problem "ARDS and hypoxaemic respiratory failure" even though an External LLM was selected.

1. **Cause**
   - API logs: `plan_llm_failed ... External LLM returned HTTP 429: Request too large for model qwen/qwen3.8-27b ... output tokens per minute (OTPM): Limit 1000, Requested 1397 ... reduce max_tokens`.
   - `inference.build_external_payload` used `effective_max = min(max_tokens_cap, max(10000, requested * 3))`, so every External call asked for `max_tokens: 4096` regardless of the planning call's real budget. Groq counts reserved output tokens against the OTPM limit, so the request was rejected before generating anything.
   - `pipeline` caught the failed planning call (`plan_llm_failed`) and fell back to the deterministic `rule_problems()` (regex: `ards|hypox|desaturat` → "ARDS and hypoxaemic respiratory failure"), which is what the `plan: rules` badge means: the plan came from rules, not the LLM.
2. **Fix**
   - `build_external_payload`: `effective_max = min(int(max_tokens_cap), requested)` (no 10000 floor, no ×3 inflation). Test `test_external_payload_uses_requested_max_tokens_without_inflation` (800 → 800; 9000 → 4096 cap).
   - Targeted tests (`test_external_chat_template.py`, `test_dev_llm_inspector.py`, `test_query_planning.py`, `test_pipeline_flow.py`): 34 passed. Full backend suite: **600 passed, 12 xfailed, 1 failed** — only the pre-existing E5 dev-ratio invariant remains.
3. **Live verification**
   - Rebuilt `api` + `worker` with the GPU overlay; `POST /workspaces/24634ab7…/analyze/plan` with `qwen/qwen3.8-27b` → 200, `planSource: single_question`, `planDebug: {llm_queries: 4, fallback_used: False, llm_error: None}`, 4 LLM sub-queries under one problem; badge is no longer `plan: rules`.
