# E3 Reranker bake-off — dev split (with E4 decision)

**Date:** 2026-12-26
**Scope:** 3 embedders × 4 rerankers (incl. "no reranker" = RRF order), structured header,
S2 unit set (2,396 units, `structure_v3|target=220|header=basic|max=500`), dev split only
(80 questions: 73 answerable, 7 OOC; tags: 19 table, 16 numeric, 9 spans pages).
Local GPU inference server (`services/inference/server.py`, RTX 3050 4 GB), real
`mode="query"` embeddings (F2 fix), K = 20/30/50/80/160, calibration K = 160, bootstrap
10,000 resamples seed 20261221. No test split, no DB writes, no migration.
**Full auto-generated report:** `docs/chunking/E3_RERANKER_RESULTS_appendix.md`
**Results JSON:** `docs/chunking/e3_reranker_results.json` (merged, 12 pairs)
**Paired pre-rerank CIs:** `docs/chunking/e3_pre_rerank_paired.json`

## Headline: pre-rerank (RRF order, "none" rows)

| Embedder | R@5 | R@10 | R@10 95% CI | MRR | table R@10 (n=19) |
| --- | ---: | ---: | --- | ---: | ---: |
| pubmedbert_msmarco (baseline) | 78.1 | 86.3 | [78.1, 93.2] | 0.629 | 63.2 |
| bge_large_en_v1_5 | 82.2 | 91.8 | [84.9, 97.3] | 0.685 | 78.9 |
| qwen3_embedding_0_6b | 86.3 | 95.9 | [90.4, 100.0] | 0.736 | 94.7 |

Paired bootstrap vs `pubmedbert_msmarco` (same questions, pre-rerank R@10):

| Embedder | ΔR@10 | 95% CI | half-width | gained / lost questions | E4 embedder rule |
| --- | ---: | --- | ---: | --- | --- |
| bge_large_en_v1_5 | +5.48 pp | [+1.37, +10.96] pp | 4.79 pp | 4 / 0 | **passes** (CI lower > 0, hw ≤ 6 pp, table 78.9 ≥ 63.2) |
| qwen3_embedding_0_6b | +9.59 pp | [+2.74, +17.81] pp | 7.53 pp | 8 / 1 | **not eligible yet** — hw > 6 pp → E5 screening required |

## Headline: post-rerank at K=160

Post-rerank metrics are identical across the three embedders (the reranker re-ranks the
same top-160 candidate pool; the reranker, not the embedder, decides the order).

| Reranker | R@5 | R@10 | MRR | table R@10 | calibrated threshold (pubmedbert / bge_large / qwen3) | p95 ms | VRAM MB (pubmedbert / bge_large / qwen3) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| bge_reranker_large (baseline) | 86.3 | 89.0 | 0.727 | 68.4 | 0.41 / 0.41 / 0.56 | 3,427 / 3,376 / 3,437 | 1,413 / 1,959 / 3,461 |
| bge_reranker_v2_m3 | 83.6 | 90.4 | 0.642 | 73.7 | 0.24 / 0.26 / 0.48 | 3,306 / 3,343 / 3,364 | 1,429 / 1,826 / 2,323 |
| medcpt_cross_encoder | 78.1 | 86.3 | 0.547–0.552 | 63.2 | 0.96 / 0.99 / 0.99 | n/a* / 947 / 995 | 0* / 918 / 1,418 |

\* the `pubmedbert + medcpt` pair resumed from the E3 sqlite cache for most rerank
batches, so its latency/VRAM columns are not measured (rerank ms/100 pairs `n/a`).
OOC false top-5 = 0 at the calibrated threshold for every reranker/embedder pair.
Threshold sweeps for all 12 pairs are in the appendix.

## E4 decision (pre-registered rule in `DECISION.md`)

**No new reranker is adopted. `bge_reranker_large` stays the reference reranker.**

| Candidate | Rule 1: R@10 ≥ best at same embedder | Rule 2: MRR improves or latency −30% | Outcome |
| --- | --- | --- | --- |
| bge_reranker_v2_m3 | yes (90.4 ≥ 89.0) | no (MRR 0.642 < 0.727; p95 3.3 s vs 3.4 s) | **rejected** |
| medcpt_cross_encoder | no (86.3 < 89.0, and < 91.8/95.9 RRF) | no (MRR 0.55) | **rejected** |
| no reranker (RRF order) | for bge_large/qwen3 RRF is the best (91.8/95.9 > 89.0); for pubmedbert it is worse (86.3 < 89.0) | — | no OOC gate without a reranker: 7/7 OOC questions get a false top-5 by construction |

Per the rule, "no reranker" is the best candidate **at the bge_large and qwen3 embedders**
(R@10 91.8 / 95.9 vs 89.0–90.4 reranked), but it has no threshold that can reject
out-of-corpus questions (all 7 OOC questions retrieve a false top-5). For the baseline
embedder, `bge_reranker_large` improves R@10 by +2.7 pp (86.3 → 89.0) and MRR by +0.10
over RRF.

## What this means (recommendation)

1. **Keep `bge_reranker_large`** as the production reranker; its dev-calibrated threshold
   is **0.41** (zero-loss plateau 0.05–0.76 for the baseline embedder). The current
   `MIN_RERANK=0.30` sits inside the plateau, so behaviour is unchanged; 0.41 is the
   midpoint recommended by the sweep.
2. **The reranker is the bottleneck**: it flattens every embedder to R@10 89.0 / MRR 0.727
   (table recall drops from 94.7 to 68.4 for qwen3). Switching embedder alone buys nothing
   post-rerank unless the reranker is changed or dropped.
3. **`bge_large_en_v1_5` passes every E4 embedder check** (paired CI lower bound > 0,
   half-width 4.79 pp, table tag no loss, OOC 0 with calibrated threshold, VRAM 1,959 MB,
   p95 3.4 s). Adopting it costs a full re-embed + 1024-d index (F3/F4 are ready) and
   yields **no measured post-rerank gain** while `bge_reranker_large` stays.
4. **`qwen3_embedding_0_6b`** has the best raw retrieval (95.9 R@10, table 94.7, MRR 0.736)
   but the paired CI half-width is 7.53 pp > 6 pp → E5 synthetic screening is required
   before any adoption decision. Note: with `bge_reranker_large` it also peaks at 3,461 MB
   VRAM on the 4 GB card (fits, but tight).
5. **Open decision (owner):** accept the reranker plateau (stay on the current config), or
   evaluate dropping the reranker for a stronger embedder together with an alternative
   OOC gate (the reranker threshold is currently the only OOC filter), or add other
   reranker candidates not in the pre-registered E3 matrix.

## Notes / caveats

- **MedCPT measurement fix:** the first MedCPT run gave R@10 23.3 % and no feasible
  threshold. Root cause was a bug in `services/inference/server.py`: the
  `seq_classification` reranker path dropped `token_type_ids` (PubMedBERT segment ids),
  collapsing MedCPT ranking (offline proof on 5 dev questions, top-160 candidates: gold
  rank 2/1/1/15/5 with segment ids vs 62/15/92/29/92 without). Fixed (commit `b9a04e6`,
  notebook synced, 517 tests pass) and the MedCPT rows were re-run; all numbers above are
  post-fix.
- **Harness fixes:** `--reranker-profile none` crashed with `KeyError` (profile resolved
  before the `use_reranker` check) — fixed in `scripts/reranker_bakeoff.py`; calibration
  was dominated by pure-Python `_mmr_select` cosines — the matrix was run through a
  temp numpy-equivalent wrapper (verified identical on 40 random trials; no repo edit).
- **K choice:** at K=30/50 the baseline pair reaches R@10 90.4 vs 89.0 at K=80/160
  (1 question = 1.4 pp, inside the CI → noise, not a decision).
- **Latency:** p95 3.3–3.4 s per question at K=160 (3 × 64-doc HTTP batches, single
  client); "none" rows are 10–12 ms. Rerank cost is the dominant per-question latency.
- Dev split only; no test-split numbers were produced (`--final` not used).
