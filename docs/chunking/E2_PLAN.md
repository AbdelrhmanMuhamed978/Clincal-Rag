# E2 run plan — embedder bake-off (dev split only)

Status: planned, not started. No test-split runs; `--final` is forbidden here.

## Inputs and fixed conditions

- Chunking: S2 (`structure_v3`, `target=220`, `header=basic`, `max=500`),
  non-parent units from the six guideline PDFs, `NON_EVIDENCE_POLICY=exclude`
  → 2,396 evidence-eligible units (2,973 before the filter).
- Gold: `docs/chunking/bakeoff_gold.json`, split `dev` only (80 questions:
  73 answerable + 7 out-of-corpus; tags: 19 table, 16 numeric, 9 spans pages).
- Reference baseline (live dev, Task 3 filter run,
  `bakeoff_dev_live_task3_filter.json`, S2): recall@5 before rerank 0.7808,
  recall@10 before 0.8219, recall@5 after 0.8630, recall@10 after 0.8904,
  MRR 0.7267. These numbers must be reproduced by the new script for
  `pubmedbert_msmarco` before candidate runs are trusted.
- Embedders (all pinned in `app/rag/embedder_profiles.py`):
  `pubmedbert_msmarco` (baseline), `bge_large_en_v1_5`,
  `medembed_large_v0_1`, `medcpt` (asymmetric query/article), `bge_m3`,
  `qwen3_embedding_0_6b`, `bmretriever_410m`.
- Reranker setting (b): current reranker `bge_reranker_large` (sigmoid,
  calibrated threshold 0.30).
- Header setting: without header in vector (S2, baseline) and with structured
  header in vector (`header=structured`, include_header=True). The same unit
  set is used; only the embedding input changes.

## Matrix (28 retrieval configurations)

For each of 7 embedders × 2 header settings:
(a) first stage only, no reranker: BM25 top-80 + dense cosine top-80 → RRF
(k=60) → top-50;
(b) with current reranker: rerank the RRF candidates (clipped to
`RERANK_MAX_CHARS=2000`, batches of 64) → top-10.

Per configuration report:

- Before rerank: recall@5, recall@10, recall@20, recall@50, MRR, answer-in-context.
- After rerank: recall@5, recall@10, MRR, answer-in-context.
- Tag breakdown (table / numeric / spans pages) for recall@10 before and
  after rerank.
- Out-of-corpus false top-5: for (b), share of the 7 OOC questions with any
  top-5 rerank score ≥ 0.30; for (a), no threshold exists, so report OOC
  top-5 exposure (100% by construction) and mean top-1 RRF/cosine as
  diagnostics only.
- Embedding time per 1,000 units (client wall time on a cold cache, batch 64,
  fp16 on T4), query latency (embed + search [+ rerank], p50/p95), peak VRAM
  (max of response `peak_vram_mb` and `/health`), vector size (dimension and
  bytes per vector in float32 storage).
- 95% confidence intervals by paired bootstrap over questions (10,000
  resamples, fixed seed) and per-question gained/lost lists vs baseline
  (`pubmedbert_msmarco`, same header/rerank setting).

## Implementation step (E2a, test-first)

Add `scripts/embedder_bakeoff.py` (reusing `chunk_bakeoff` unit building,
gold matching, RRF/retrieval mirror, and `LiveBackend`):

1. Extend metrics with recall@20/@50 before rerank, MRR before/after,
   tag breakdown, OOC exposure, embedding ms per 1,000 units, peak VRAM,
   vector bytes, and bootstrap CIs.
2. Add `--embedder-profile`, `--reranker-profile`, `--header-mode`
   (`none|structured`), `--no-rerank`, `--split dev`, `--live-cache`, and
   `--out`/`--md`.
3. Tests with a fake live backend: payloads carry `embedder_id`/`mode`/
   `reranker_id`; profile switch changes cache keys and metrics; OOC
   threshold handling; CI determinism; per-question gained/lost; no test
   split allowed without `--final`.

## Run sequence (after E1 server is online on Colab)

1. Open the updated `services/Untitled11_enhanced.ipynb` in Colab (the active
   embed/rerank runtime; `services/inference/` is legacy). Run cells 0-3:
   they write the canonical registry + server to `/content`, install
   dependencies, start `uvicorn inference_server:app` with
   `USE_VLLM=false`, `MAX_LOADED_MODELS=2`, `RERANK_MAX_CHARS=2000`, and warm
   up `/health`, `/embed` (document + query) and `/rerank`. Run the tunnel
   cell and put the URL/token into the backend `.env` as `COLAB_BASE_URL` and
   `COLAB_TOKEN`. The MedGemma LLM notebook is not needed for E2 (no
   generation is called).
2. Smoke test: `/health` shows the active profiles and revisions; `/embed`
   document + query; `/rerank`; `/unload`. Verify the baseline revision
   `96786c70` and reranker `55611d7b`.
3. Baseline reproducibility: `pubmedbert_msmarco`, no header, both settings
   (a) and (b); compare with the reference numbers above. Stop and diagnose
   if they differ.
4. Candidate runs, one embedder at a time, fresh disk cache file
   (`e2_live_cache.sqlite`) so cold embedding timing is valid:
   `bge_large_en_v1_5`, `medembed_large_v0_1`, `medcpt`, `bge_m3`,
   `qwen3_embedding_0_6b`, `bmretriever_410m`. After each profile, call
   `/unload {"kind":"embedder"}` to keep VRAM predictable; run the structured
   header variant, then the no-header variant.
5. If the tunnel drops or the server is unreachable: stop immediately, tell
   the user, and resume from the disk cache when it is back online. The
   offline proxy is never used for decisions and is labelled "proxy, not for
   decisions".
6. Write `docs/chunking/E2_EMBEDDER_RESULTS.md` and
   `docs/chunking/e2_embedder_results.json`; report dev-only numbers with CIs,
   gained/lost lists, VRAM/latency/vector size, and shortlist the two best
   embedders for E3.

## Pre-registered decision rule (written before running E2/E3/E4)

Embedder wins if, on the dev split, recall@10 before rerank improves by at
least +3 percentage points vs the baseline, the paired bootstrap 95% CI is
positive, there is no loss on the table tag, OOC false top-5 is 0 with the
calibrated reranker threshold, and it fits the VRAM/latency budget. Reranker
wins if recall@10 after rerank does not drop, MRR improves or latency falls by
at least 30% at equal recall, and calibration gives OOC false top-5 = 0 with
the least loss of answerable recall. If the 95% CI half-width for the decision
metric exceeds 6 percentage points, run E5 synthetic-question screening before
deciding. Never reuse 0.30 for a new reranker; each reranker is calibrated in
E3.

Concrete budget constants (fixed before the E2 run, implemented in
`scripts/embedder_bakeoff.py`):

- peak VRAM `<= 15,360 MB` (15 GiB usable on a 16 GB T4), measured as the max
  of per-call response `peak_vram_mb` during the config and a `/health` peak
  that increased during the config;
- query latency p95 `<= 12,000 ms` end-to-end through the tunnel (reference
  live dev baseline p95 was 5,642 ms);
- recall@10 before rerank gain `>= +3.0 pp`;
- paired bootstrap 95% CI lower bound `> 0`;
- table-tag recall@10 (before rerank, and after rerank in setting (b)) `>=`
  baseline;
- OOC false top-5 `== 0` in setting (b) with the calibrated threshold;
- E5 trigger: paired CI half-width `> 6.0 pp` on recall@10 before rerank.

Implementation notes for E2a (`scripts/embedder_bakeoff.py`):

- Corpus comes from the cached S2 chunks plus the page-text dump (no PDF
  re-parsing; page signals are computed from the same page text).
- Both header modes use the SAME S2 unit set; only `embedding_input` changes
  (structured header recomputed from the S2 chunk, rerank input unchanged).
- Each (embedder, header) gets its own SQLite live cache
  (`<embedder>__<header>.sqlite`) so cold embedding and rerank timings are not
  distorted by cache hits from another config. Settings (a) and (b) share the
  file: setting (b) reuses the unit embeddings cached by setting (a) (timing
  carried over in the report), while rerank scores stay cold because setting
  (a) never reranks. A resumed run reuses cached items and records how many
  units were actually embedded.
- A warmup `/embed` call loads the profile weights before timing unit
  embeddings; peak VRAM still includes the loaded weights.
- Setting (a) reports RRF top-12 context for answer-in-context; setting (b)
  reuses `chunk_bakeoff.retrieve_query` (threshold, dedupe, section cap, MMR,
  top_k=12) so the baseline numbers stay comparable with Task 3.

## Risks / open questions

- Colab T4 VRAM: `bge_m3` and `qwen3_embedding_0_6b` are the heaviest
  candidates; the Untitled11 server runs with `USE_VLLM=false` (generation is
  a separate MedGemma endpoint), and profiles should be unloaded between runs. `bmretriever_410m` is the only profile with one over-limit unit
  (KDIGO `#1732`, 547 tokens > 511).
- Long candidate weights download on first use; if HF is unreachable from
  Colab, that profile is skipped and reported.
- Embedding latency measured over the tunnel includes network time; it is
  comparable across profiles in the same session but is not a pure GPU
  timing. Query latency is reported as measured end to end.
