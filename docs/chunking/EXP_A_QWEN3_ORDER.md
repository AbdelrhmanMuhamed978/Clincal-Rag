# Experiment A — Qwen3 raw RRF order + decoupled OOC gate & blending (dev split)

**Date:** 2026-12-26
**Scope:** CPU-only replay of cached E3 artifacts. Dev split only (80 questions: 73 answerable,
7 OOC; 19 table, 16 numeric, 9 spans pages). No test split, no DB writes, no migration, no
production config change, no change to `services/inference/server.py`.
**Source cache:** `qwen3_embedding_0_6b__structured.sqlite` (2,396 units, 2,594 embeddings,
cached `bge_reranker_large` scores for Qwen3 top-160 candidates). Replay made **0** embed and
**0** rerank HTTP requests (POSTs to the inference server are blocked in the replay backend).
**Scripts / raw output (Temp only):**
`C:/Users/abdom/AppData/Local/Temp/crag-local-tests/exp_a_features.py`,
`exp_a_analysis.py`, `exp_a_results.json`, `exp_a_analysis.log`.
**Unit set:** S2 `structure_v3|target=220|header=structured|max=500`, 2,396 units.
**Post-processing:** production dedupe (per page 3), section cap 3, MMR λ=0.7, top_k 12, using
the verified numpy-equivalent `_mmr_select` wrapper (40/40 random equivalence trials).
**Metrics:** ranking metrics (R@5, R@10, MRR, table R@10) are computed on the ranked candidate
list before the gate (as in E3); `answerable false-reject rate` is the fraction of the 73
answerable questions the gate would reject; `effective R@10` counts rejected answerables as
misses; AIC / final recall@10 are gate-aware (rejected queries get empty context).

## A1 — Decoupled OOC gate, Qwen3 raw RRF order kept verbatim

Ranking is the raw Qwen3 Stage 1 RRF order (no reranker reordering). A gate decides only
accept/reject; accepted queries return the raw RRF order (threshold 0 on candidates, then
dedupe/cap/MMR/top-12). Thresholds are calibrated on dev for **0/7 OOC false top-5**, then the
midpoint of the zero-answerable-reject plateau is used (operational value rounded to 2 dp).

### A1(a) Gate = max(rerank_score) over raw-RRF top-N candidates (`bge_reranker_large`)

| Gate (N) | Threshold (plateau) | OOC max | Answerable min | OOC false top-5 | Answerable false-reject | R@5 | R@10 | MRR | table R@10 | AIC % | final R@10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| max rerank top-5 | 0.15 (0.05–0.24) | 0.0488 | 0.2422 | 0 | 0.0% (0/73) | 86.3 | 95.9 | 0.7362 | 94.7 | 90.41 | 89.04 |
| max rerank top-10 | 0.15 (0.05–0.24) | 0.0488 | 0.2422 | 0 | 0.0% (0/73) | 86.3 | 95.9 | 0.7362 | 94.7 | 90.41 | 89.04 |
| max rerank top-160 | 0.15 (0.05–0.24) | 0.0488 | 0.2422 | 0 | 0.0% (0/73) | 86.3 | 95.9 | 0.7362 | 94.7 | 90.41 | 89.04 |

All three N give identical dev results: the maximum rerank score for every dev question lies
within its raw-RRF top-5. Keeping the raw Qwen3 RRF order preserves R@10 95.9 / table 94.7 /
MRR 0.7362 and improves AIC to 90.41 / final recall@10 to 89.04 vs the E3 full-rerank baseline
(89.04 / 84.93). Cost caveat: computing the gate still requires running the reranker on the
top-N candidates (VRAM 3,461 MB with Qwen3 embedder + `bge_reranker_large`; latency depends on
N — reranking only top-5 is ~5 pairs/query, estimated ~0.1–0.2 s + embedding/retrieval, vs
3.44 s measured for K=160; not re-timed in this CPU replay).

### A1(b) No-reranker gates (embedder/BM25 scores only)

| Gate | Formula | Threshold (plateau) | OOC max | Answerable min | OOC false top-5 | Answerable false-reject | effective R@10 | AIC % | final R@10 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 cosine floor | max cosine over 3 query variants × 2,396 units | 0.61 (0.59–0.62) | 0.5801 | 0.6244 | 0 | 0.0% (0/73) | 95.9 | 90.41 | 89.04 |
| Qwen3 cosine floor (primary query only) | max cosine primary query × units | 0.61 (0.59–0.62) | 0.5801 | 0.6244 | 0 | 0.0% (0/73) | 95.9 | 90.41 | 89.04 |
| BM25 only | max BM25 over query variants × units | 17.38 (17.25–17.50) | 17.1737 | 11.2875 | 0 | 5.48% (4/73) | 91.78 | 86.30 | 84.93 |
| BM25 + cosine | 0.5·cos_max + 0.5·(BM25_max/50) | 0.49 (0.465–0.52) | 0.4618 | 0.5225 | 0 | 0.0% (0/73) | 95.9 | 90.41 | 89.04 |

Ranking metrics (R@5 86.3, R@10 95.9, MRR 0.7362, table R@10 94.7) are identical for all four
rows because ranking stays raw Qwen3 RRF; only the gate differs. **0/7 OOC is achievable
without a reranker and with 0% answerable false-reject** using the Qwen3 cosine floor or the
BM25+cosine floor on dev. BM25 alone cannot: its OOC max (17.17) exceeds the lowest answerable
score (11.29), so 4/73 answerables are rejected to reach 0/7 OOC. No-reranker cost: measured
Qwen3 embedder VRAM 1,146 MB; E3 cached retrieval p95 10.4 ms (query embedding not re-timed).
**Caveats:** only 7 dev OOC questions; margins are narrow (cosine 0.5801 vs 0.6244;
BM25+cosine 0.4618 vs 0.5225); the BM25+cosine formula uses a fixed `/50` scale and is not
claimed to be tuned. Do not deploy from dev alone; confirm on expanded OOC / test split.

## A2 — Rank & score blending

### A2(a) Weighted RRF of ranks: `w/(k + r_stage1) + (1-w)/(k + r_rerank)` (K=160, decoupled gate ≥ 0.15)

Gate: decoupled max-rerank top-160 ≥ 0.15 (0/7 OOC, 0% false-reject for every row).

| w | k | R@5 | R@10 | MRR | table R@10 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2 | 20 | 87.7 | 91.8 | 0.7298 | 73.7 |
| 0.2 | 60 | 87.7 | 91.8 | 0.7283 | 73.7 |
| 0.3 | 20 | 87.7 | 91.8 | 0.7279 | 73.7 |
| 0.3 | 60 | 87.7 | 91.8 | 0.7210 | 73.7 |
| 0.4 | 20 | 87.7 | 93.2 | 0.7286 | 78.9 |
| 0.4 | 60 | 89.0 | 91.8 | 0.7296 | 73.7 |
| 0.5 | 20 | 87.7 | 94.5 | 0.7333 | 84.2 |
| 0.5 | 60 | 87.7 | 94.5 | 0.7328 | 84.2 |
| **0.6** | **20** | **87.7** | **95.9** | **0.7404** | **89.5** |
| 0.6 | 60 | 87.7 | 94.5 | 0.7399 | 84.2 |
| 0.7 | 20 | 86.3 | 95.9 | 0.7291 | 89.5 |
| 0.7 | 60 | 86.3 | 95.9 | 0.7326 | 89.5 |
| 0.8 | 20 | 86.3 | 94.5 | 0.7310 | 89.5 |
| 0.8 | 60 | 87.7 | 95.9 | 0.7285 | 89.5 |

Best: **w=0.6, k=20** — R@5 87.7, R@10 95.9, MRR 0.7404, table 89.5, OOC 0, false-reject 0%,
AIC 91.78%, final recall@10 91.78%. It trades one table question vs raw RRF (94.7 → 89.5) for
+1.4 pp R@5 and +0.0042 MRR.

### A2(b) Min-max normalized linear score blend (same w grid, K=160)

Three normalization modes were tested:
- `per_query_both`: min-max both stage-1 RRF and rerank scores within each query's top-160.
- `global_both`: min-max both using dev-fitted global min/max (RRF 0.00546–0.06557, rerank
  0.000076–0.999926).
- `per_query_stage1_abs_rerank`: per-query min-max of stage-1 RRF, rerank score left as its
  calibrated 0–1 value.

**Threshold-on-blended-score feasibility (0/7 OOC):** `per_query_both` is **infeasible for
every w** — per-query min-max maps the best candidate of every query, including OOC, to 1.0.
`global_both` is feasible but at w=0.7/0.8 rejects 17.8%/19.2% of answerables.
`per_query_stage1_abs_rerank` is feasible for all w with 0% false-reject.

| Mode | w | Blended gate threshold | OOC false top-5 | Answerable false-reject | R@5 | R@10 | MRR | table R@10 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| per_query_both | 0.2–0.8 | infeasible → decoupled gate 0.15 | 0 | 0.0% | 86.3–89.0 | 91.8–95.9 | 0.7306–0.7519 | 73.7–89.5 |
| global_both | 0.2 | 0.24 | 0 | 0.0% | 87.7 | 91.8 | 0.7610 | 73.7 |
| global_both | 0.6 | 0.58 | 0 | 1.4% | 90.4 | 94.5 | 0.7399 | 84.2 |
| global_both | 0.7 | 0.68 | 0 | 17.8% | 90.4 | 95.9 | 0.7394 | 89.5 |
| **per_query_stage1_abs_rerank** | **0.7** | **0.74 (0.715–0.77)** | **0** | **0.0%** | **86.3** | **95.9** | **0.7367** | **89.5** |
| per_query_stage1_abs_rerank | 0.6 | 0.66 | 0 | 0.0% | 89.0 | 94.5 | 0.7359 | 84.2 |
| per_query_stage1_abs_rerank | 0.2 | 0.32 | 0 | 0.0% | 87.7 | 91.8 | 0.7521 | 73.7 |

Best feasible with 0% false-reject: **per_query_stage1_abs_rerank, w=0.7, threshold 0.74**
(plateau 0.715–0.77; OOC max 0.7146, answerable min 0.7727): R@5 86.3, R@10 95.9, MRR 0.7367,
table 89.5, OOC 0, false-reject 0%, AIC 90.41%, final recall@10 90.41%.
Note: `global_both w=0.2` has the highest MRR (0.7610) but R@10 91.8 (loses 3 hits) and
`per_query_both` cannot support a self-contained OOC threshold.

## A3 — Candidate cutoff K ∈ {20, 30, 50, 160} (`bge_reranker_large`)

Thresholds calibrated per K for 0/7 OOC with least answerable false-reject (all K: 0.15,
0% false-reject). Latency is a linear estimate from the E3 measured K=160 cost
(3,437 ms p95; 2,089 ms rerank / 100 pairs; 148 avg pairs/query at K=160); **not re-timed**
in this CPU replay. VRAM is E3 measured 3,461 MB (Qwen3 embedder + bge reranker).

### Pure rerank

| K | R@5 | R@10 | MRR | table R@10 | OOC false top-5 | false-reject | AIC % | final R@10 | est. rerank ms/query | est. p95 ms | VRAM MB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 87.7 | 91.8 | 0.7237 | 73.7 | 0 | 0.0% | 90.41 | 83.56 | 418 | 465 | 3,461 |
| 30 | 87.7 | 90.4 | 0.7210 | 73.7 | 0 | 0.0% | 89.04 | 84.93 | 627 | 697 | 3,461 |
| 50 | 86.3 | 90.4 | 0.7277 | 73.7 | 0 | 0.0% | 89.04 | 84.93 | 1,045 | 1,161 | 3,461 |
| 160 | 86.3 | 89.0 | 0.7266 | 68.4 | 0 | 0.0% | 89.04 | 83.56 | 3,092 | 3,437 | 3,461 |

K=20 is the best pure-rerank cutoff on dev: R@10 +2.7 pp and table +5.3 pp vs K=160 at ~7.4×
lower estimated rerank latency (MRR −0.003).

### Blended (best Exp A setups)

| Setup | K | R@5 | R@10 | MRR | table R@10 | OOC false top-5 | false-reject | AIC % | final R@10 | est. p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A2a best (w=0.6, k=20), decoupled gate 0.15 | 20 | 87.7 | 95.9 | 0.7368 | 89.5 | 0 | 0.0% | **94.52** | **93.15** | 465 |
| A2a best, decoupled gate 0.15 | 30 | 87.7 | 95.9 | 0.7374 | 89.5 | 0 | 0.0% | 91.78 | 91.78 | 697 |
| A2a best, decoupled gate 0.15 | 50 | 87.7 | 95.9 | 0.7405 | 89.5 | 0 | 0.0% | 91.78 | 91.78 | 1,161 |
| A2a best, decoupled gate 0.15 | 160 | 87.7 | 95.9 | 0.7404 | 89.5 | 0 | 0.0% | 91.78 | 91.78 | 3,437 |
| A2b best (w=0.7, per-query RRF + abs rerank), gate 0.74 | 20 | 86.3 | 95.9 | 0.7290 | 89.5 | 0 | 0.0% | 84.93 | 83.56 | 465 |
| A2b best, gate 0.74 | 30 | 86.3 | 95.9 | 0.7300 | 89.5 | 0 | 0.0% | 87.67 | 87.67 | 697 |
| A2b best, gate 0.74 | 50 | 86.3 | 95.9 | 0.7311 | 89.5 | 0 | 0.0% | 89.04 | 89.04 | 1,161 |
| A2b best, gate 0.74 | 160 | 86.3 | 95.9 | 0.7367 | 89.5 | 0 | 0.0% | 90.41 | 90.41 | 3,437 |

**Best Experiment A config (dev):** A2a weighted RRF-of-ranks `w=0.6, k=20`, K=20 candidates,
decoupled max-rerank gate ≥ 0.15 — R@5 87.7, R@10 95.9, MRR 0.7368, table R@10 89.5, OOC 0/7,
answerable false-reject 0%, AIC 94.52%, final recall@10 93.15%, estimated p95 465 ms,
VRAM 3,461 MB. It beats the E3 full-rerank baseline (R@10 89.0, table 68.4, AIC 89.04,
final R@10 84.93, p95 3,437 ms) on every retrieval metric at ~1/7 estimated rerank cost.

## Caveats / open questions

- Dev split only, 7 OOC questions; all gate thresholds are dev-calibrated and have narrow
  margins. Test split (34 questions, 3 OOC) remains untouched and must only be run with
  `--final` after owner approval.
- Latency for K<160 and for the decoupled top-5 gate is a linear estimate from E3's measured
  K=160 rerank cost; no new GPU timing was run for Experiment A (CPU-only cached replay).
  VRAM 3,461 MB is E3 measured for Qwen3 embedder + `bge_reranker_large`; embedder-only VRAM
  1,146 MB was measured with a single `/embed` warmup.
- AIC/final recall use the numpy-equivalent `_mmr_select` wrapper; verified identical to the
  production MMR on 40 random trials.
- No production code/config/DB changes; no DECISION.md update until owner review.
