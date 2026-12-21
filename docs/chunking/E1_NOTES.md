# Task E1 notes — embedder/reranker profiles, server, guard, follow-ups

Commit: `a2cce42` (E1) plus follow-up commits for the truncation check and the
heading flag.

## 1. Profile registry (single canonical file)

`services/api/app/rag/embedder_profiles.py` (stdlib only) is the only copy.
It is imported directly by `services/inference/server.py` (repo layout:
`services/api`; Docker image: `/app/api/app/rag/embedder_profiles.py`, copied
from the same file at build time). A test asserts there is no second copy in
the repo and that the Dockerfile copies the canonical path. The inference
image build context is now the repo root (`infra/docker-compose.yml`), with
`services/inference/Dockerfile.dockerignore` sending only `server.py` and the
registry to the daemon.

| Id | Kind | Status | Loader | Pooling | Dim | Max len (q/doc) | Revision (first 8) | Prefix |
|---|---|---|---|---:|---:|---|---|---|
| `pubmedbert_msmarco` | embedder | active | sentence_transformers | mean | 768 | 350/350 | `96786c70` | none |
| `bge_large_en_v1_5` | embedder | candidate | sentence_transformers | cls | 1024 | 512/512 | `d4aa6901` | query instruction from card |
| `medembed_large_v0_1` | embedder | candidate | sentence_transformers | cls | 1024 | 512/512 | `963121bf` | none |
| `medcpt` | embedder | candidate | transformers | cls | 768 | 64/512 | `d83a36cc` / `d05a736d` | none |
| `bge_m3` | embedder | candidate | sentence_transformers | cls | 1024 | 8192/8192 | `5617a9f6` | none |
| `qwen3_embedding_0_6b` | embedder | candidate | sentence_transformers | last_token (left padding) | 1024 | 32768/32768 | `97b0c614` | query instruction from card |
| `bmretriever_410m` | embedder | candidate | transformers | last_token (append EOS) | 1024 | 512/512 | `e3569bfb` | query + document prefixes from card |
| `bge_reranker_large` | reranker | active | cross_encoder | — | — | 512 | `55611d7b` | pair; sigmoid; calibrated 0.30 |
| `medcpt_cross_encoder` | reranker | candidate | seq_classification | — | — | 512 | `71caf65d` | pair; activation none; uncalibrated |
| `bge_reranker_v2_m3` | reranker | candidate | cross_encoder | — | — | 512 | `953dc6f6` | pair; sigmoid; uncalibrated |

- Each embedder has its own `vector_index_name` and `embedding_field`
  (validated unique at import). No vector-index settings were changed in E1.
- Safetensors only. `PICKLE_WEIGHT_ALLOWLIST = {"pubmedbert_msmarco", "bge_m3",
  "medcpt_cross_encoder"}` are the repositories that only publish pickle
  weights; any other pickle-only profile is refused (HTTP 403).
- `TRUST_REMOTE_CODE_ALLOWLIST = frozenset()`: no candidate repository requires
  `trust_remote_code`; none have `auto_map`.
- `scripts/pin_model_revision.py <id>` resolves the current HF commit hash and
  prints it (dry run by default); `--write` updates the registry;
  `--all-candidates` resolves every candidate. Revisions in the table above
  are already pinned.

## 2. Server behavior (`services/inference/server.py`)

- `POST /embed {texts, mode=query|document, embedder_id?}` →
  `{vectors, model, revision, dim, embedder_id, mode, peak_vram_mb}`.
- `POST /rerank {query, documents, reranker_id?}` →
  `{scores, model, revision, reranker_id, score_activation, peak_vram_mb}`.
- `POST /unload {kind: embedder|reranker|all, id?}` → `{unloaded, loaded}`.
- `GET /health` never loads models; reports legacy keys plus `active`,
  `embedders`, `rerankers`, `loaded_models`, `max_loaded_models`,
  `peak_vram_mb`, `vram_allocated_mb`.
- Lazy loading on first use; at most `MAX_LOADED_MODELS` (default 2) entries
  resident with LRU eviction; asymmetric MedCPT keeps query and document
  models as separate entries.
- Peak VRAM is read with `torch.cuda.max_memory_allocated()` around each
  encode/score call (0 on CPU or when CUDA is unavailable).
- Rerank inputs are clipped to `RERANK_MAX_CHARS` (default 2000) before
  scoring. The server returns already-activated scores and names the
  activation; the API client only applies sigmoid for legacy responses that
  omit `score_activation`.
- Pooling is delegated to the library where the library provides it:
  sentence-transformers profiles use `SentenceTransformer.encode` with
  `max_seq_length` set per mode; transformers profiles (MedCPT CLS,
  BMRetriever last-token with appended EOS and documented padding) implement
  the model card's documented path.

## 2b. Active Colab runtime (not the legacy folder)

The inference folder `services/inference/` (its `ClinicalRAG_Inference.ipynb`
and vLLM/Docker setup) is legacy and is not what the user runs. The active
runtime is:

- **Embed/rerank**: `services/Untitled11_enhanced.ipynb` in Colab. Cell 0 creates
  `/content/api/app/rag`, cells 1-2 write the canonical
  `embedder_profiles.py` and `services/inference/server.py` into `/content`
  (byte-identical; asserted by
  `services/api/tests/test_colab_notebook_sync.py`), cell 3 installs
  dependencies and starts `uvicorn inference_server:app` with
  `USE_VLLM=false`, `MAX_LOADED_MODELS=2`, `RERANK_MAX_CHARS=2000`, and warms
  up `/health`, `/embed` (document and query) and `/rerank`; the tunnel cell
  is unchanged. `COLAB_BASE_URL`/`COLAB_TOKEN` in the backend `.env` point at
  that tunnel.
- **Generation**: a separate Colab notebook (MedGemma 2 26B-A4B via
  llama.cpp, OpenAI-compatible `/v1` on port 8081 with its own tunnel),
  configured as the external LLM provider. The embed/rerank server's
  `/generate` returns 503 by design.

## 3. Cache keys

`embedding_cache_key(profile, mode, text)` hashes JSON of
`{kind, model, revision, mode, prefix, max_length, dtype, pooling, normalize,
loader, append_eos, text_sha256}`. `rerank_cache_key(profile, query, document)`
hashes `{kind, model, revision, mode, prefix(input_format), max_length, dtype,
score_activation, loader, query_sha256, document_sha256}`. Tests assert that
changing any single component changes the key (misses the cache). The bake-off
disk cache `rerank` table now uses TEXT keys; old BLOB-keyed rows from before
E1 are unreachable and harmless.

## 4. Settings guard

`Settings.embedding_profile` / `reranker_profile` default to the active
profiles. `min_rerank` defaults to the active reranker's
`calibrated_min_score`; an explicit `MIN_RERANK` env var wins. Outside dev
(`env` not in dev/development/local/test) construction raises `RuntimeError`
if the active profile has no calibrated score and no override is set, and
`validate_runtime()` also fails if `min_rerank` is still None. Unknown profile
ids fail validation.

## 5. Tokenizer-only truncation check

Full table: `docs/chunking/E1_TRUNCATION_CHECK.md` (script
`scripts/check_embedder_truncation.py`). S2 units = 2,973 non-parent units
(2,396 evidence-eligible under `NON_EVIDENCE_POLICY=exclude`). Document
prefix applied; counts use each profile's pinned tokenizer; BMRetriever counts
against `max_length - 1` because the server appends EOS after truncation.

| Profile | Limit | Truncated (all) | Truncated (eligible) | p50 | p95 | Max |
|---|---:|---:|---:|---:|---:|---:|
| `pubmedbert_msmarco` | 350 | 0/2973 | 0/2396 | 197 | 288 | 340 |
| `bge_large_en_v1_5` | 512 | 0/2973 | 0/2396 | 216 | 324 | 491 |
| `bge_m3` | 8192 | 0/2973 | 0/2396 | 237 | 358 | 573 |
| `bmretriever_410m` | 512 | 1/2973 (0.03%) | 1/2396 (0.04%) | 235 | 345 | 547 |
| `medcpt` | 512 | 0/2973 | 0/2396 | 197 | 288 | 340 |
| `medembed_large_v0_1` | 512 | 0/2973 | 0/2396 | 216 | 324 | 491 |
| `qwen3_embedding_0_6b` | 32768 | 0/2973 | 0/2396 | 241 | 355 | 548 |

The only over-limit unit is KDIGO `#1732` (547 tokens > 511) for
`bmretriever_410m`. No model inference was run for this check.

## 6. `headingUncertain` replaced by `headingFontDisagreement`

The old flag was effectively unreachable (it required a styled heading with
font size <= 0). It is replaced by `headingFontDisagreement`: true when a
detected heading has a numbering-derived level and a font-derived level that
disagree (including numbered headings whose font style yields no heading
level, e.g. body-size, not bold). Defined in
`structure.numbering_font_disagreement`. Units inherit the flag from their
current section heading, matching the old propagation. Audit metric key:
`heading_font_disagreement_chunks`; bake-off review flag:
`headingFontDisagreement`.

Measured on the six PDFs, S2, `header=basic`, `max=500`, re-chunked from the
PDFs (not the cached chunks):

| Document | Embeddable | Flagged | % |
|---|---:|---:|---:|
| ARDS | 116 | 0 | 0.00% |
| KDIGO AKI/AKD 2026 | 1,492 | 180 | 12.06% |
| Meningitis IDSA | 136 | 0 | 0.00% |
| Pulmonary embolism ESC 2019 | 488 | 296 | 60.66% |
| SSC 2026 | 347 | 0 | 0.00% |
| VAP IDSA | 394 | 385 | 97.72% |
| **Total** | **2,973** | **861** | **28.96%** |

The high VAP/ESC rates are real signals: VAP's numbered recommendation lines
at body font are promoted to level-1 headings by numbering (only 4 unique
section values remain), so almost every unit sits under a heading whose
numbering and font disagree. KDIGO's flags concentrate on numbered chapter
headings (e.g. "1.1. Definition of AKI", "5.1. Starting renal replacement
therapy"). The flag is a review signal, not a gate.

## 7. Recommendation-phrase line sample

Full labels and notes: `docs/chunking/E1_REC_PHRASE_SAMPLE.md` and
`docs/chunking/E1_REC_PHRASE_SAMPLE.csv`. Sampling rule: undetected phrase
lines deduplicated by normalized text, evenly spaced picks (20 per document;
ARDS had only 3 unique undetected lines, all sampled). Labels are line-level:
a directive/recommendation statement (including remarks, table footnotes,
summary-list copies and restatements of a recommendation detected elsewhere)
is `missed recommendation`; evidence/background, headings, captions, methods
or other non-directive prose is `rationale text`.

| Document | Phrase lines | Undetected (occ) | Unique | Sampled | Missed rec | Rationale |
|---|---:|---:|---:|---:|---:|---:|
| ARDS | 13 | 5 | 3 | 3 | 3 | 0 |
| KDIGO AKI/AKD 2026 | 304 | 250 | 234 | 20 | 16 | 4 |
| Meningitis IDSA | 37 | 31 | 31 | 20 | 12 | 8 |
| PE ESC 2019 | 157 | 31 | 31 | 20 | 12 | 8 |
| SSC 2026 | 59 | 59 | 59 | 20 | 17 | 3 |
| VAP IDSA | 155 | 118 | 96 | 20 | 14 | 6 |
| **Total** | | | | **103** | **74** | **29** |

Most missed lines are not new formal recommendations: they are summary-box
copies, table footnotes, remarks, or restatements of recommendations already
captured as units. Formal gaps visible in the sample: VAP summary
recommendation lists, KDIGO Practice Points/Recommendations repeated in
detailed chapters, meningitis table footnotes, and SSC numbered summary
recommendations.

## 8. Queued (not started)

- Adapter coverage for ESC table-format recommendations (Class/Level
  columns), KDIGO grades, and ARDS/SSC strength wording.
- Local CPU/GPU inference backend for the bake-off scripts (low priority,
  after E1/E2).
- No migration, no `--apply`, no test-split runs, no verifier changes.
