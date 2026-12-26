# Bug Scan Report — Clinical RAG Platform

**Date:** 2026-12-26
**Goal:** find every bug in the current app, in simple terms. **Nothing was fixed.**
**What I changed in your project:** nothing. No source file, no `.env`, no database, no test was edited.

---

## How I tested

- **Code review** of the API, worker, RAG pipeline, retrieval, auth, storage, inference server, scripts and CI.
- **Live run of the whole app in an isolated copy:**
  - separate MongoDB + Redis containers (project `crag-bugscan`, database `clinical_rag_bugscan_test`), separate upload folder in Temp;
  - API on port 8010, ARQ worker, local mock OpenAI-compatible LLM on port 8123 (**zero external API calls, zero cost**);
  - your local GPU inference server on port 8100 (PubMedBERT embedder + bge-reranker-large), tested earlier;
  - synthetic 4-page guideline PDF + synthetic draft PDF, synthetic users/workspaces only.
- **41 live test cases** were executed. Raw evidence: `C:\Users\abdom\AppData\Local\Temp\crag-bugscan\all_live_results.json`.

**Result: 19 bugs reproduced live + 13 more found by reading the code.**

| # | Severity | Bug (one line) | Found by |
|---|----------|----------------|----------|
| 1 | **Critical** | Verifier accepts an IV → oral route change | live |
| 2 | **High** | API shows the QUOTE as the "recommendation", hiding what was actually checked (strength/route swap) | live |
| 3 | **High** | Editing chunk text always returns HTTP 500 | live |
| 4 | **High** | Merge creates an auto-accepted, non-verbatim chunk that search can never find | live |
| 5 | **High** | 2nd Ask without an idempotency key returns HTTP 500 | live |
| 6 | **High** | PHI filter turns "120-140 mmHg" into "[PHONE] mmHg" and sends patient names unredacted | live |
| 7 | **High** | Unknown model name is silently replaced by another model | live |
| 8 | **High** | GPT-5-class models reject every call (max_tokens / no max_completion_tokens / no store:false) | live |
| 9 | Medium | Cancel does not stop the worker; job ends "done"; audit says "analyze.completed" | live |
| 10 | Medium | LLM failure on the 1st planned problem fails the whole run; on the 2nd it is contained | live |
| 11 | Medium | Non-JSON composer answer falls back silently with `degraded=false` | live |
| 12 | Medium | Standard OpenAI `/models` gets fake 1,000,000 context window and $0.00 prices | live |
| 13 | Medium | Old access token still works after a password reset | live |
| 14 | Medium | 20 failed logins on one account lock out a different account from the same IP/proxy | live |
| 15 | Medium | A job stuck in "running" makes re-parse a silent no-op and blocks delete | live |
| 16 | Low-Med | Analyze rate limit is per workspace path (10/min per workspace; bypass by switching workspace) | live |
| 17 | Low | Fake PDF accepted at upload (201), fails later in the worker | live |
| 18 | Low | Lookup answer drug name is "Recommendations\nCeftriaxone" | live |
| 19 | Low | `/auth/refresh` has no rate limit | live |
| 20 | **High** | TLS certificate verification is disabled for inference and external LLM calls | code |
| 21 | Medium | Query text is embedded as "document"; embedder/reranker IDs are never sent | code |
| 22 | Medium | Embedding cache hash ignores the model → stale vectors after a model change | code |
| 23 | Medium | Vector index dimension is never re-checked after config change | code |
| 24 | **High** | Local inference server cannot load the reranker with its own documented deps | earlier live run |
| 25 | Medium | `INFERENCE_MODE=on_prem` does not guarantee on-prem (Colab URL can be a tunnel) | code |
| 26 | Medium | CI fails: `numpy`/`transformers` not declared; integration job is skipped | earlier run + CI log |
| 27 | Low | Upload is fully buffered in RAM before the size check; `/file-data` sends whole PDF as base64 | code |
| 28 | Low | Image-only pages in a mixed PDF are silently dropped (no OCR) | code |
| 29 | Low | `reindex.py` does not reset the stored embedding model/dimension | code |
| 30 | Low | Defaults drift from the C4 decision (S0 + parent expansion ON vs S2 + OFF); `RATE_LIMIT_*` settings unused | code |
| 31 | Low | Ops hardening: backups without `--oplog` and unencrypted, unpinned images, root containers, no restart policy, Caddyfile unused | code |
| 32 | Low | Log scrub only covers top-level strings; `docs/STATE.md` and the `independent-reviewer` skill are missing | code |

---

## 1. Critical / High bugs (fix these first)

### 1. Verifier accepts an IV → oral route change — CRITICAL
- **What happens:** The LLM writes a recommendation that changes the route ("Give ceftriaxone 2 g **orally** once daily…") while its quote is the real guideline sentence ("Ceftriaxone 2 g **intravenously** once daily…"). The deterministic verifier accepts the item.
- **Proof:** worker log for that run: `verifier_decisions accepted=1 rejected=0`; the API returns the item in `items` (verified), `unverified` is empty. This is the same class as the 12 strict `xfail` tests in `docs/safety-audit.md` (missing drug/route/frequency/duration/population atoms), now confirmed end-to-end through the real API.
- **Why it matters:** route/dose/frequency changes are exactly the dangerous edits the verifier is supposed to stop.

### 2. API shows the QUOTE as the "recommendation" — HIGH
- **What happens:** The verifier checks the LLM's `RECOMMENDATION:` line, but the API stores/shows `QUOTE:` as `recommendation` (`pipeline.py` `_record_entry`: `wording = item["quote"].strip() or item["rec"]`).
- **Proof:** LLM wrote `RECOMMENDATION: Consider vasopressors during septic shock resuscitation.` and `QUOTE: Protocol note: clinicians must administer vasopressors within 1 hour…`. Verified item shown to the clinician: `recommendation = "Protocol note: clinicians must administer…"` — a **must** statement, while the verifier only checked a **Consider** sentence. In bug #1 this also hides the oral route: the API shows the intravenous quote.
- **Why it matters:** the text the clinician reads is not the text that was verified. It also masks bug #1 in the API output.

### 3. Editing chunk text always returns HTTP 500 — HIGH
- **What happens:** `PATCH /chunks/{id}` with a new `text` crashes: `pymongo.errors.WriteError: Updating the path 'embedding' would create a conflict at 'embedding'`.
- **Cause:** the route sets `fields["embedding"] = None` (`api/v1/chunks.py:135`), and `content.update_chunk` also does `$unset: {"embedding": ...}` (`repositories/content.py:436`). MongoDB rejects `$set` + `$unset` on the same path. The edit is not saved.
- **Latent second problem:** the edit route does **not** check the new text against the PDF page. As soon as the 500 is fixed, arbitrary edited text becomes "source" evidence (the edit path recomputes `embeddingText` and re-indexes).
- **Proof:** live PATCH → 500, chunk unchanged, worker log with the exact MongoDB error.

### 4. Merge creates an auto-accepted, non-verbatim chunk that search can never return — HIGH
- **What happens:** Merging two chunks (page 1 + page 4; one was **rejected**, one pending) produces a new chunk that is:
  - `status: accepted` automatically (no review of the merged content),
  - **not** a contiguous verbatim substring of any page (concatenates two pages),
  - missing the `evidenceEligible` field in the database,
  - embedded and marked `indexed`.
  The two source chunks are forcibly set to `rejected`.
- **Proof (live):** merged chunk has a 768-dim embedding; with the production filter (`evidenceEligible: True`) a vector search with its own embedding **does not return it**; without that filter it is the top hit (score 1.0). The API response shows `evidenceEligible: true` because the response schema defaults it to `True` (`schemas.py:290`) — so the UI says it is searchable when it is not.
- **Why it matters:** the merge feature silently destroys the two source chunks and produces an accepted chunk that can never be cited; if the missing field is ever backfilled, non-verbatim text becomes retrievable evidence.

### 5. Second Ask without an idempotency key returns HTTP 500 — HIGH
- **What happens:** `idempotencyKey` is optional in the API, but the unique index `(workspaceId, idempotencyKey)` is `sparse` and MongoDB indexes keyless runs as `idempotencyKey: null` (because `workspaceId` is always present). The first keyless run works; every later keyless run in the same workspace hits `DuplicateKeyError`. The error handler retries with `idempotency_key=None` (`api/v1/analyze.py:108-134`), which fails again → unhandled 500.
- **Proof (live, fresh workspace):** 1st keyless POST = 202 (run done); 2nd keyless POST = **500** `{"detail":"Internal server error"}`; keyed POST afterwards = 202. Also: reusing one key for a **different** question after a keyless run exists = **500**.
- **Why it matters:** any API client, script, or integration that does not send a key (the repo's own `scripts/live_test.py` does not) can ask only one question per workspace. The web UI always sends a key (`AskPage.tsx:203`), so it is hidden there.

### 6. PHI filter mangles clinical numbers and leaks names — HIGH
- **What happens:** the `PHONE` regex (`app/rag/phi.py:28-34`) matches any `digits-digits` pattern.
- **Proof (live outbound prompt logs):** "BP target 120-140 mmHg and fluid 1000-2000 mL in patient John Smith" left the app as "BP target **[PHONE]** mmHg and fluid **[PHONE]** mL in patient **John Smith**". The mangled text is also used as the problem title in the draft prompt.
- **Why it matters:** redaction corrupts clinically important numbers (dose ranges, BP targets, fluid volumes) and simultaneously fails to remove names (Presidio NER is optional and off by default).

### 7. Unknown model name is silently replaced — HIGH
- **What happens:** `resolve_inference_choice` replaces any model not in the provider list with `candidates[0].id` (`services/analysis.py:1066-1069`).
- **Proof (live):** requested `model: "totally-fake-model-xyz"` → HTTP 202, run **done**, recorded model `mock-model-A` (no warning in the response).
- **Why it matters:** a typo silently runs a different (possibly more expensive or less capable) model and the audit trail records the wrong intent.

### 8. GPT-5-class models reject every call — HIGH
- **What happens:** the external LLM client always sends `max_tokens` and `temperature`, never `max_completion_tokens`, and never `store: false` (`services/inference.py:336-345`).
- **Proof (live, mock emulating GPT-5 strictness):** model `gpt-5.4-mini` → run **failed**, error `Unsupported parameter: 'max_tokens' is not supported with this model`. Logs: `max_tokens sent=True`, `max_completion_tokens sent=False`, `store=missing`.
- **Why it matters:** current OpenAI reasoning/GPT-5-class models cannot be used at all; and without `store:false` you rely on the provider's default retention.

---

## 2. Medium bugs

### 9. Cancel does not stop the work — and the job is marked done
- **Proof (live):** cancel returned 200, run became `canceled` (result null), but the worker kept running: **1 more LLM call after cancel**, job ended `status: done`, and audit events are `analyze.started`, `analyze.canceled`, **`analyze.completed`**. `run_analysis` returns `{}` on cancel (`analysis.py:1275-1277`) and `analyze_run_task` then marks the job done with 0 problems (`workers/tasks.py:307-331`).

### 10. First planned problem's LLM failure kills the whole run
- **Proof (live, two planned problems):** LLM 500 on the 1st problem → run `failed` (no partial results). Same 500 on the 2nd problem → run `done`, problem statuses `['unverified', 'error']`.
- **Cause:** `_answer_one` re-raises when `index == 0` (`pipeline.py:3321`).

### 11. Composer failure falls back silently
- **Proof (live):** composer returned plain text → run `done`, answer came from the deterministic fallback (`answer.source = "fallback"`), **`degraded: false`**, and no warning about the composer. The exception path (`pipeline.py:2873-2884`) returns `_deterministic_answer` without the degraded flag/warning, which contradicts the project rule "skips/limits must be visibly degraded".
- (By contrast, a composer answer with an unsupported claim *is* handled correctly: `degraded: true`, replaced by the deterministic summary, warning explains why. Invented drug/dose and wrong dose are dropped; unsupported route is nulled. Those are working.)

### 12. OpenAI-compatible `/models` gets fake limits and prices
- **Proof (live):** `/workspaces/{id}/models` returned `mock-model-A`, `mock-model-B`, `gpt-5.4-mini` with `contextWindow = 1,000,000`, `maxOutput = 16,000`, `inputCostPerM = 0.0`, `outputCostPerM = 0.0` — the parser only understands OpenCode-style fields (`limit`, `cost`, `capabilities`) and falls back to defaults (`model_registry.py:31,127,266,294`). Cost estimates and context budgeting are therefore wrong for standard OpenAI-compatible providers.

### 13. Old access token survives a password reset
- **Proof (live):** reset-password = 200; old **refresh** token = 401 (good); old **access** token on `/auth/me` = **200**. Access JWTs are stateless and live 15 minutes with no token version (`services/auth.py:146-154`).

### 14. Login lockout is shared across accounts
- **Proof (live):** 20 wrong logins for account A → 429; a **valid** login for account B right after → **429**. The limiter key is client IP + request path, so behind one reverse proxy (or NAT) every user shares the 20/min login and 20/min register buckets, and every member of a workspace shares the 10/min analyze bucket.

### 15. A stale "running" job blocks the document
- **Proof (live):** with a 3-day-old `running` job inserted for a document, `POST /parse` returned **202 with the stale job id** (nothing is enqueued, the job never runs), and `DELETE` returned **400 "A background job is running"**. After marking the job failed, delete = 200. `find_active_document_job` has no age/timeout check (`api/v1/documents.py:552-556, 287-289`).

### 16. Analyze rate limit is per workspace path
- **Proof (live):** 11 requests to the same workspace path → 10×404 + **429** on the 11th; a different workspace path right after → allowed. So: one user switching workspaces bypasses the limit; two clinicians in the same workspace share 10 questions/min; the settings `rate_limit_auth` / `rate_limit_analyze` are unused (limits are hardcoded `"10/minute"`, `"20/minute"`).

### 17. Fake PDF accepted at upload
- **Proof (live):** file starting with `%PDF-` + garbage → HTTP **201**, then the worker fails with `FileDataError: Failed to open stream` (`services/files.py:47` checks only the magic bytes).

### 18. Lookup answer drug name is wrong
- **Proof (live):** lookup answers showed `medications[0].drug = "Recommendations\nCeftriaxone"` (the chunk heading line is glued to the drug name).

### 19. `/auth/refresh` has no rate limit
- **Proof (live):** 30 rapid invalid refresh attempts → all 401, **0×429**. `/reset-password`, `/verify-email`, `/resend-verification` have no limiter either.

---

## 3. Found by reading the code (not live-tested)

| # | Bug | Where |
|---|-----|-------|
| 20 | **TLS verification disabled** (`verify=False`) for inference calls and external LLM calls with the Bearer key | `services/inference.py:75, 359` |
| 21 | Queries are embedded with `mode="document"` (never `"query"`), and `embedder_id` / `reranker_id` are never sent; the server always uses its own `DEFAULT_*` profile. Today defaults match the active profiles, and a mismatch raises, so it is a config footgun rather than silent corruption. | `analysis.py:560, 742`; `indexing.py:213` |
| 22 | `embeddingHash` = sha256 of text+header only — no model/revision/dim. Changing the embedder reuses stale vectors (`reindex.py` also does not clear `embeddingModel`/dimension). | `indexing.py:145-152` |
| 23 | `ensure_vector_index` only checks filter paths; an existing index with a different `numDimensions` is accepted as-is. | `db/indexes.py:273-288` |
| 24 | Local inference server builds the cross-encoder with both `activation_fn` and `automodel_args`, which no single sentence-transformers release accepts (3.x wants `default_activation_function`+`automodel_args`, 4.x wants `activation_fn`+`model_kwargs`). I had to monkeypatch it to run the server at all. Version pins are loose (`sentence-transformers`, `transformers`, `huggingface_hub`). | `services/inference/server.py:298-299` |
| 25 | `INFERENCE_MODE=on_prem` blocks `external`/`groq` but the "colab" provider is just `COLAB_BASE_URL` — it can be a Cloudflare tunnel or any remote host; nothing verifies it is local. | `config.py:61-62`; `analysis.py:1046` |
| 26 | CI: `pip install -e ".[dev]"` lacks `numpy` and `transformers` → test-collection errors and skipped integration job. | `.github/workflows/ci.yml:26`; `pyproject.toml:6-36` |
| 27 | Upload reads the whole file into RAM before checking size; `/file-data` returns the whole PDF base64 in JSON. | `files.py:41`; `api/v1/documents.py` |
| 28 | Pages without selectable text are skipped (`if text:`) with no warning → mixed scanned/text PDFs silently lose pages (all-scanned fails cleanly, tested). | `services/documents.py:52` |
| 29 | `reindex.py` marks chunks not_indexed but does not reset `embeddingModel` / vector dimension. | `scripts/reindex.py` |
| 30 | Defaults contradict the C4 decision: default chunker is `page_bounded_v2` (S0) and `parent_expansion=True`, while `docs/chunking/DECISION.md` chose S2 (`structure_v3`, target 220, header basic) with parent expansion off; `.env` does not set `CHUNKER_STRATEGY`. | `config.py`; `.env` |
| 31 | Ops: `backup.ps1` uses `mongodump` without `--oplog` and writes unencrypted local backups; compose uses unpinned images, dev uvicorn, root containers, no restart policies, default Mongo password `change-me`, and no service uses `infra/Caddyfile`. | `scripts/backup.ps1`; `infra/docker-compose.yml` |
| 32 | Log scrubbing only touches top-level string fields (nested lists/dicts are not redacted); `docs/STATE.md` and the `independent-reviewer` skill referenced by project rules do not exist; document-job enqueue is a non-atomic check-then-insert (duplicate jobs possible). | `core/logging.py`; `api/v1/documents.py:552` |

---

## 4. Tested and working correctly (positive controls)

- Tenant isolation and role checks: cross-workspace reads/writes → 404, viewer writes/analyze → 403.
- Refresh-token single-use rotation under 8 concurrent requests: exactly 1/8 succeeded.
- Draft guideline filter: draft sources absent with `includeDraft=false`, present and flagged with `includeDraft=true`.
- Semantic gate: when the judge errors or returns garbage, items stay admitted, run is `degraded=true` and the warning "semantic check not applied to N items" is shown; when the judge says `entails=false`, the item is rejected.
- Composer: unsupported claims → deterministic summary + `degraded=true` + explicit warning; invented drug, invented dose, wrong dose dropped; unsupported route nulled; supported medication kept with citation.
- All-scanned PDF fails cleanly with "No selectable text was found in the PDF" (no OCR by design).
- `/analyze` limiter does fire on the 11th request to the same path (see #16 for the scoping problem).

## 5. Known tracked limitations (already in `docs/safety-audit.md`, not new)

12 strict `xfail` tests remain the verifier-accuracy ratchet (P0-2 support at 50% and missing drug/route/frequency/duration/population atoms — bug #1 is a live instance; P0-3 scope/negation/condition lexicon gaps; P0-6 strength-escalation vocabulary). Open audit items: P2-1 non-claim-level citation, P2-2 narrow consistency checks, P2-5 empiric item selection, P2-7 assistant general fallback, P2-8 manual merge boilerplate keys, P3-2 duplication, P3-4 weak tests. E3 reranker bake-off is still unfinished.
