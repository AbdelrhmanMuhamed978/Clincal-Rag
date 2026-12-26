# RAG Focus Plan — Core RAG Accuracy & Efficiency

**Date:** 2026-12-26
**Scope of this phase:** parsing → chunking → embedding → retrieval → reranking → context assembly → answer accuracy, and the speed/cost of those stages.
**Everything else is frozen.** This document is the plan only — no code has been changed yet.

---

## 0. Working rules for this phase

1. **Only core RAG is in scope.** Anything that does not change what gets parsed, chunked, embedded, retrieved, reranked, or put in front of the LLM is ignored for now.
2. **Temporary "RAG research mode":** verifier OFF, semantic gate OFF, rate limiting OFF, email verification OFF. TLS stays as-is (`verify=False`, ignored).
3. **Nothing is deleted.** Every disable is a single switch / guarded block, marked `TEMPORARY — RAG research mode`, reversible by one env var.
4. **Tests are never edited.** The 4 verifier test files will be red while the switch is off (expected).
5. **Decisions only on the dev split** (80 questions: 73 answerable + 7 out-of-corpus). Test split only with `--final` and your approval.
6. Synthetic / de-identified data only.

---

## 1. What I will disable / comment (exact changes)

| # | Item | Exact change | File / line | Effect |
|---|------|--------------|-------------|--------|
| D-1 | **Deterministic verifier** | New setting `verifier_enabled: bool = True` (`VERIFIER_ENABLED=false` in `.env`). In `_checked_entry()` when off: skip `repair_item`, `verify_item_checks`, `on_topic` (topic + condition), `_conditional_applicability`; return `checks` with all-empty lists and `issues=[]`. Everything else in the function (citation attachment, entry shape) stays. | `app/core/config.py`, `app/rag/pipeline.py:706-748` | Every item the LLM parses (`SOURCE/RECOMMENDATION/QUOTE`) goes straight into `problems[].items[]` with its citation. `unverified` stays empty. `parse_items` (the LLM-output parser) is **not** verification and stays. |
| D-2 | **Displayed recommendation** | With verifier off, show `item["rec"]` (the LLM's RECOMMENDATION line) instead of `item["quote"]`. | `pipeline.py:734-736` | The API shows the LLM's actual claim. (Today it shows the quote, which hides route/strength changes.) **Decision D2 below.** |
| D-3 | **Semantic (LLM-judge) gate** | When `verifier_enabled` is false, skip `SG.run_semantic_gate(...)` at the call site and use `{enabled: False, checked: 0, rejected: 0, total: gate_total, skipped: 0}`. | `pipeline.py:3352-3364` | No judge LLM call, no rejections, no "semantic check not applied" warning, no `degraded=true`. (Note: only setting `SEMANTIC_GATE_ENABLED=false` is not enough — the gate counts "disabled" as `skipped`, which would mark every run degraded.) |
| D-4 | **Composer** | Code untouched. For RAG experiments run `speedMode=quick` (already `composeAnswer=False`). Optional switch for `_sanitize_composer_answer` / `_valid_medications` if you want moderate/thinker with zero checks. | `pipeline.py:2266-2350`, `model_registry.py:78` | Quick mode returns the deterministic/lookup answer built from the items; no composer LLM call. **Decision D1 below.** |
| D-5 | **Rate limiting** | `Limiter(..., enabled=False)` in one place. Decorators on register / login / forgot-password / analyze / analyze-extract stay in code. | `app/core/rate_limit.py:7` | No 429 anywhere. Re-enable by flipping `enabled=True`. |
| D-6 | **Email verification** | `.env`: `AUTO_VERIFY_EMAIL=true` (and `REQUIRE_EMAIL_VERIFICATION=false`, already set). `register()` then creates the user with `emailVerified=true` and never enters the token + email block. | `.env`, `app/services/auth.py:66-82` (no code change needed) | Register → immediately usable, no verification email, no SMTP dependency. `/verify-email` and `/resend-verification` stay but unused. Forgot-password is ignored. |
| D-7 | **TLS** | No change. `verify=False` stays for inference and external LLM calls. | `app/services/inference.py:75,359` | Ignored as requested. |

**Verifier code that becomes unused while the switch is off (not deleted):**
`verify_item_checks` (pipeline.py:611), `repair_item` (692), `on_topic` (1431), `scope_issues`, `support_ratio`, `_conditional_applicability`, `_flatten_checks`, `_record_entry`'s issue branch, `run_semantic_gate` (semantic_gate.py:123).

**Expected test impact:** `tests/test_quote_integrity.py`, `tests/test_safety_settings.py`, `tests/test_semantic_gate_degradation.py`, `tests/test_parent_context.py` will fail while verifier is off. They are not edited.

---

## 2. What I will ignore for now (freeze list)

| Area | Items from BUG_REPORT | Why ignored now |
|------|------------------------|-----------------|
| Auth hardening | #13 JWT after reset, #14 shared login bucket, #19 refresh no limiter | Not RAG. Limiter is off anyway. |
| Idempotency | #5 keyless `POST /analyze` 500 | Web UI always sends a key; our scripts will send keys. Optional 1-line fix only if it blocks us. |
| Chunk review features | #3 edit 500, #4 merge, #17 fake PDF, #18 drug-name artifact | Review UI, not retrieval. |
| Job / worker semantics | #9 cancel, #15 stale job | Not accuracy. |
| LLM provider handling | #7 silent model swap, #8 GPT-5 payload, #12 `/models` fallback | Only matters if we call GPT-5-class models. **Exception:** if the end-to-end LLM we pick is GPT-5-class, #8 moves in-scope (it blocks every call). |
| Privacy | #6 PHI regex mangles ranges | Only affects case-style prompts with numeric ranges. **Optional in-scope fix** if we run case-style end-to-end tests (numbers get sent as `[PHONE]`). |
| Ops / repo | #20 TLS, #27–#32, CI, backups, compose, docs drift, logging scrub, unused settings | Out of scope. |
| Product extras | assistant, evaluation/test-case module, configs/rules admin, audit/retention, Graph RAG | Out of scope. |

---

## 3. What I will focus on

### 3.1 In-scope core-path fixes (needed so measurements are valid)

These sit inside the RAG path; without them the embedding/reranker comparisons and production behaviour disagree.

| # | Fix | File | Why it matters for accuracy/efficiency |
|---|-----|------|----------------------------------------|
| F1 | Local inference server: build the cross-encoder with the ST 4.x kwargs (`activation_fn` + `model_kwargs`) instead of `automodel_args` | `services/inference/server.py:298-299` | Without it `/rerank` cannot load any cross-encoder on the installed `sentence-transformers 4.1.0` → E3 impossible, local reranking impossible. |
| F2 | Send `mode="query"` for query embeddings, `mode="document"` for indexing; pass `embedder_id` / `reranker_id` from settings | `services/analysis.py:560,742`; `services/indexing.py:213`; also `scripts/chunk_bakeoff.py` `LiveBackend` | The server applies query prefixes / separate models only when `mode="query"`. Today production **and** the bake-off harness send `mode="document"` for queries, so prefix models (bge, qwen3, e5) were measured without their query prefix. PubMedBERT is symmetric so today's default is unaffected. |
| F3 | `embeddingHash` includes embedder id + revision + dim; `reindex.py` resets `embeddingModel` / `embeddingDim` | `services/indexing.py:145-152`; `scripts/reindex.py` | Otherwise switching embedder silently reuses old vectors and results are wrong. |
| F4 | Vector index: recreate when `numDimensions` differs from settings | `app/db/indexes.py:273-288` | Candidates are 1024-d; current index is 768-d. Without this, adopting a 1024-d embedder fails at query time. |
| F5 | Align runtime config with the C4 decision: `CHUNKER_STRATEGY=structure_v3`, `EMBEDDING_HEADER_CONTENT=basic`, `CHUNK_TARGET_TOKENS=220`, `CHUNK_MAX_TOKENS=500`, `PARENT_EXPANSION=false` | `.env` (config only; defaults in `config.py:135-159`) | Today defaults are S0 (`page_bounded_v2`) + parent expansion ON, contradicting `docs/chunking/DECISION.md`. Re-chunk + re-index needed after the switch. |
| F6 | (Optional) tighten the PHONE regex so clinical ranges are not redacted | `app/rag/phi.py:28-34` | Only if we test case-style questions end-to-end. |

### 3.2 Workstreams

**W0 — Research-mode switch + smoke test**
- Apply D-1…D-6, F5.
- Run the full app locally (API + worker + local inference + mock LLM): register without email, ask questions, confirm items come straight from the LLM (no `unverified`), no 429, no degraded flag from the gate.
- Deliverable: short confirmation + the exact switch list.

**W1 — Parsing audit** (accuracy starts here)
- Corpus: 6 guideline PDFs in `D:/clinical-rag-platform/python version latest/Dr.omnia/` (690 pages: ARDS, KDIGO AKI, Surviving Sepsis, VAP IDSA, meningitis IDSA, PE ESC 2019).
- Check extraction fidelity of PyMuPDF + `pdf_repair.page_content`: lost symbols (e.g. `<` in "plateau pressure < 30"), ligatures, hyphenation, table rows (`find_tables` + `repair_rows`).
- Metrics: characters/pages lost per document, tables recovered, pages with empty text.
- OCR: not needed for these 6 (all have a text layer); stays out of scope unless a scanned source is added.
- Deliverable: parsing quality table + list of defects that change chunk text.

**W2 — Chunking evaluation** (confirm the C4 winner)
- Harness: offline cache (6 PDFs, 690 pages, 4,203 S2 chunks → 2,396 index units after 577 non-evidence filtered) + `scripts/embedder_bakeoff.py` on dev split.
- Compare: S0 `page_bounded_v2` vs S2 `structure_v3`; header `none` / `structured` / `basic`; target 220 / max 500; parent expansion on/off; semantic on/off.
- Known baseline from C4: S2 R@5 88.5% vs S0 85.6%, truncation 0%, context tokens 1,760 vs 3,588.
- Metrics: R@5 / R@10 pre-rerank, context tokens, truncation rate, table-question recall.
- Deliverable: confirmed chunking config (defaults updated via F5).

**W3 — Embedding bake-off** (E2 follow-up)
- Existing E2 (dev, 80 Q, 2,396 units, query mode = document): PubMedBERT baseline structured R@10 pre **86.3%**; `bge_large_en_v1_5` structured **91.8%** (passed all E2 checks: OOC 0, table post 68.4, p95 4.3 s, VRAM 1.8 GB); `qwen3_embedding_0_6b` 94.5% but CI half-width 8.2 pp > 6 → E5, p95 10.3 s, VRAM 3.4 GB.
- With F2 fixed, re-run the top candidates with real `mode="query"` (matters for prefix models), local GPU server.
- Decide: adopt `bge_large_en_v1_5` structured (1024-d → needs F3/F4 + full re-embed) or stay on PubMedBERT 768-d; whether E5 (more resamples/questions) is worth it for qwen3.
- Deliverable: embedding comparison table + recommendation.

**W4 — Reranker bake-off (E3 — the missing experiment, highest leverage)**
- E2 shows every embedder collapses to R@5 86.3 / R@10 89.0 / MRR ~0.727 after `bge_reranker_large` → the reranker is the bottleneck.
- Run `scripts/reranker_bakeoff.py` on dev with the local server: `bge_reranker_large` (calibrated 0.30) vs `medcpt_cross_encoder` vs `bge_reranker_v2_m3`; calibrate threshold per reranker on dev; OOC false top-5 must be 0.
- Metrics: post-rerank R@5 / R@10 / MRR, table recall, p95 latency, VRAM; adopt rule from `docs/chunking/DECISION.md` (recall not dropped; MRR improves or latency −30%; OOC 0 with own threshold).
- Deliverable: `docs/chunking/E3_RERANKER_RESULTS.md` + results JSON + recommendation.

**W5 — Retrieval fusion & context assembly tuning**
- Variables, one at a time on dev: hybrid vector+BM25 vs vector-only vs BM25-only; RRF k; dedupe page cap (3); section cap; MMR; topK; `min_rerank`; parent expansion on/off + budget (800); query expansion variants (1–3).
- Report 95% CIs, gained/lost question ids, noise.
- Deliverable: parameter table + chosen config.

**W6 — End-to-end answer accuracy with verifier OFF**
- Small dev subset (e.g. 20–30 questions, then all 73 if cheap), through the API in `quick` mode (and optionally `moderate`).
- Metrics: expected-evidence hit (gold span in cited sources), citation doc/page correct, answer contains gold recommendation/quote, `not_covered` rate, unsupported-claim rate (post-hoc check of the LLM's RECOMMENDATION against its cited source — measured, not gated), latency p50/p95, tokens and cost per question.
- Needs an LLM: external API (cost) or local/other. **Decision D4.**
- Deliverable: end-to-end accuracy table + examples of drift.

**W7 — Efficiency report**
- Per-stage timings: parse (s/page), chunk (s/doc), embed (ms/chunk, ms/1k, batch), vector search (ms), BM25 (ms), rerank (ms/query), parent expansion, LLM (ms), plus VRAM peak, index size, context tokens per question, $/question.
- Baseline (PubMedBERT 768 + S0 + parent ON + bge_reranker_large) vs recommended config side by side; bottleneck list.
- Deliverable: final RAG accuracy & efficiency report.

### 3.3 Order

```
W0 (switches)  →  F1 (server reranker fix)  →  W2 (chunking confirm, F5)
      │                                              │
      ├── W1 (parsing audit, parallel)               ▼
      │                                        W3 (embedding, F2/F3/F4)
      │                                              │
      │                                              ▼
      │                                        W4 (E3 reranker)
      │                                              │
      │                                              ▼
      └──────────────────────────────────────► W5 (fusion/context tuning)
                                                     │
                                                     ▼
                                               W6 (e2e, verifier off)
                                                     │
                                                     ▼
                                               W7 (efficiency report)
```

### 3.4 Success criteria (what "better" means)

- Retrieval (dev): pre-rerank R@10 ≥ 91.8% (current best E2) and post-rerank R@10 > 89.0% (break the current plateau), OOC false top-5 = 0, table-question recall not lower than baseline.
- Chunking: S2 config confirmed; context tokens ≤ ~1,760 per question; truncation 0%.
- End-to-end with verifier off: measured, with citation precision and unsupported-claim rate reported (no target yet — baseline first).
- Efficiency: p95 per-question retrieval (embed + search + rerank, excl. LLM) ≤ ~5 s on the RTX 3050 4 GB; VRAM ≤ 4 GB; cost per question reported.

---

## 4. Decisions I need from you before starting

- **D1 — What counts as "the verifier" to switch off?**
  (a) deterministic verifier + semantic gate **[recommended, default]**; composer atom audit stays but we use `quick` mode for experiments;
  (b) also bypass the composer audit (`_sanitize_composer_answer`, `_valid_medications`) so moderate/thinker runs have zero checks;
  (c) deterministic verifier only, semantic gate stays on.
- **D2 — With the verifier off, what should the API show as `recommendation`?**
  (a) the LLM's RECOMMENDATION line `rec` **[recommended]**; (b) keep current behaviour (the QUOTE).
- **D3 — OK to make the core-path fixes F1–F5** (server reranker kwargs, query mode + profile ids, embedding hash, vector dim, C4 defaults)? They are inside the RAG path and required for valid embedding/reranker comparisons.
- **D4 — Which LLM for the end-to-end answer check (W6)?** External API key (cost per question), a small local model, or skip W6 for now (retrieval-only first)?
- **D5 — Corpus for this phase:** the 6 guideline PDFs + 80 dev gold questions (existing benchmark), or also add the 40-PDF set in `data/real-eval`?
- **D6 — Gold set reviewer is 0/114.** Accept the dev split as provisional, or do you want a review pass on the 73 answerable dev questions before decisions?
