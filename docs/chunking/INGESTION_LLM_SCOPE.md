# Ingestion LLM scope simplification + batched semantic enrichment

**Date:** 2026-12-27
**Scope:** ingestion/upload pipeline only. `docs/chunking/DECISION.md` and the 34-question held-out test split were not touched.

## Final responsibility split

| Stage | Deterministic app / local model | LLM |
|---|---|---|
| Upload | validate, save PDF, create record, audit | — |
| Parse | PyMuPDF text/table/figure extraction + repair | — |
| Profile | sample pages, layout, deterministic metadata | **only** `suggestedMetadata` (title/society/year), `documentScope` (scope + excluded populations), `excludePages`, `gradeSystem` hint, `hasTables`, `risks` |
| Chunk | `structure_v3` (target 220, max 500, header basic, parent expansion off), verbatim check, tableContext, evidence labels | **never** — no chunk-splitting parameters are offered or accepted |
| Review/Index | human accept, Qwen3 1024-d embeddings | — |
| Semantic enrichment (optional, async) | separate ARQ job after document status `review`; batches evidence-eligible non-parent chunks (`SEMANTIC_BATCH_SIZE=12`) | short `semantic` (≤30 words) + `population` keyed by `chunkId`; never rewrites `text` |

## Code changes

- `services/api/app/services/document_profile.py` — `PROFILE_PROMPT` no longer includes `strategy`, `maxTokens`, `minTokens`, `overlapTokens`, `preserveTables`, `detectHeadings`. Any such keys in an LLM reply are ignored; `_coerce_plan` always returns deterministic C4 defaults (`chunkerStrategy=structure_v3`, `targetTokens=220`, `maxTokens=500`, `embeddingHeaderContent=basic`, `parentExpansion=False`). `excludePages` keeps the `>=2` recommendation-match guardrail in `chunking.guard_exclude_pages`; `gradeSystem` keeps text verification in `chunk_units`. Fallback plan matches structure_v3 defaults (no longer `page_bounded` 400/80/50). Profile now stores `documentScope`, `layout`, `hasTables`.
- `services/api/app/services/chunking.py` — inline semantic summarisation removed; chunking never calls the LLM. When `CHUNK_SEMANTIC_ENABLED=true`, eligible non-parent evidence chunks get `semanticStatus="pending"`; `_carry_fields` carries `semantic` + `semanticStatus="done"` forward by content hash on re-chunk.
- `services/api/app/services/chunk_semantics.py` — new batched enrichment module: strict JSON keyed by `chunkId` (`{"summaries": {"<chunkId>": {"semantic": "...", "population": "..."}}}`), `SEMANTIC_BATCH_SIZE` default 12 (capped 20), retries only missing IDs, honours `retry-after` / "try again in" hints with capped jittered backoff (rate-limit base 20 s, cap 45 s), marks persistent failures `semanticStatus="failed"` with a short `semanticError` and never raises to block review.
- `services/api/app/workers/tasks.py`, `settings.py` — new `semantic_chunk_task` (`job_type="semantic"`), auto-enqueued after `parse` / `chunk` completes when enabled; enqueue failure is logged and non-fatal.
- `services/api/app/repositories/content.py` — `semantic_eligible_chunks` (evidenceEligible=true, non-parent, not deleted/rejected) and `update_chunk_semantics` (only semantic fields; text/embeddings untouched).
- `services/api/app/core/config.py`, `.env.example`, `.env` — removed dead `CHUNKER_LLM_ENABLED` flag and `CHUNK_SEMANTIC_MAX_CHUNKS`; added `SEMANTIC_BATCH_SIZE=12`; `SEMANTIC_IN_VECTOR` remains `false`. **Update (2026-12-27 later): `CHUNK_SEMANTIC_ENABLED` is now `false` in both `.env.example` (new default) and live `.env`** — semantic summaries are optional and currently turned off; re-enable explicitly if desired. When enabled, running jobs expose `semanticJob` separately from blocking `activeJob` and can be canceled via `POST /api/v1/workspaces/{workspace_id}/jobs/{job_id}/cancel` (or the Cancel button on the Documents page).
- `services/api/app/models/schemas.py` — `ChunkingPlan` carries deterministic C4 fields; `DocumentProfileOut` exposes `documentScope/layout/hasTables`; `ChunkOut` exposes `semanticStatus/semanticError`.
- `services/api/scripts/admin_semantic_backfill.py` — now reuses `chunk_semantics.enrich_document`.

Commits: `f2992cb` (profile slimming), `6f740e1` (semantic enrichment job), `faef900` (429 backoff).

## Live smoke test (Groq `openai/gpt-oss-120b`, live Docker stack)

**Run 1 — 4-page ARDS excerpt (uploaded, parsed, semantic job auto-enqueued):**
- Profile: `planSource="llm"`, `documentScope="Adults with ARDS; not intended for patients without ARDS or other forms of acute hypoxemic respiratory failure"`, `excludePages=[]`, `gradeSystem="ssc"`; plan had no LLM chunk overrides (`structure_v3`, 220, 500, `basic`, parent off).
- Chunks: 75 stored (52 non-parent listed); 41 evidence non-parent eligible → semantic job processed 41 targets in 4 batches.
- First run: 24 `done`, 17 `failed` with `InferenceError: Groq returned HTTP 429` — job still completed (`status=done`, document remained in review; failures recorded per chunk). With the original short backoff the 429 was not cleared.
- After `faef900` (minute-scale 429 backoff + try-again parsing), retrying the 17 failed chunks completed **17/17 done in 2 batches**, 0 failed.
- `text` unchanged across the semantic job (`textUnchangedDuringSemanticJob=true`); 11 non-evidence chunks and 23 parents were skipped (no `semanticStatus`).

**Run 2 — 3-page ARDS excerpt with fixed backoff:**
- Profile: `planSource="llm"`, `documentScope="Adults with ARDS; not intended for pediatric patients or non-ARDS respiratory failure"`, `excludePages=[]`; deterministic plan fields only.
- Chunks: 57 stored (38 non-parent listed); **27 evidence non-parent chunks processed in 3 batches (12, 12, 3), 27 done / 0 failed**, job completed cleanly; `text` unchanged.

Both smoke documents were deleted afterwards; the ICU Guideline Corpus is back to the original 6 PDFs.

## Tests

- New/updated: `test_document_profile.py`, `test_profile_retention.py`, `test_chunk_v3_wiring.py`, `test_chunking_semantic.py` (batch-by-chunkId, non-evidence/parent skip, simulated 429 backoff, missing-ID retry only, persistent failure non-blocking, carry-forward, enqueue only inside real worker), `test_audit_coverage.py` (semantic task registered), `test_env_example.py`.
- Full suite: all pass except the pre-existing intentional E5 dev-ratio invariant (`test_split_assignment_is_deterministic_and_matches_committed_gold`: 153/187 = 0.818 vs 0.65–0.75); 12 xfails unchanged; no thresholds or tests weakened.
