# Experiment B — Qwen/Qwen3-Reranker-0.6B isolated evaluation (dev split)

**Date:** 2026-12-26
**Owner decision (2026-12-26): PARKED — do not integrate into `server.py` yet.** Too tight on the
4 GB RTX 3050 (~3.96 GB co-resident with the Qwen3 embedder, ~8.6 s p95 at K=30) for a 1–2
question lead on 73 dev questions. Keep as a future bigger-GPU / quantized option; note its
strong OOC margin (OOC max 0.2673 vs answerable min 0.9917 at threshold 0.63; plateau
0.27–0.99). `DECISION.md` remains provisional until E5 finishes.
**Scope:** Dev split only (80 questions: 73 answerable, 7 OOC). Isolated script, no edits to
`services/inference/server.py`, `sentence-transformers` (stays 4.1.0), the Colab notebook,
production defaults, registry, or MongoDB; test split untouched.
**Model:** `Qwen/Qwen3-Reranker-0.6B`, revision `e61197ed45024b0ed8a2d74b80b4d909f1255473`
(1,191,588,280-byte `model.safetensors`, sha256 verified).
**Loading/scoring:** `AutoModelForCausalLM` + `AutoTokenizer(..., padding_side="left")`, FP16
on CUDA, batch size 4, `max_length=1536`, official Qwen3-Reranker prefix/suffix and
`log_softmax([logit(no), logit(yes)])[:, yes]` scoring (token ids `no`=2152, `yes`=9693;
prefix 39 tokens, suffix 9 tokens, max content 1,488 tokens). Clinical instruction:
`Given a clinical guideline question, retrieve passages or tables that directly answer the
question with supporting recommendations, dosing, or thresholds`.
**Candidates:** the cached Qwen3 Stage 1 RRF top-160 candidates for each dev question
(11,839 unique query/document pairs; same candidates as E3); document text is the unit
`rerank_input` used in E3. Per-(query, document) scores are cached in sqlite
(`exp_b_qwen3_reranker.sqlite`). The inference server's embedder/reranker were unloaded so
Qwen3-Reranker had the GPU (server was down during the resumed pass; no server calls were
needed).
**Scripts / raw output (Temp only):**
`C:/Users/abdom/AppData/Local/Temp/crag-local-tests/exp_b_qwen3_reranker.py`,
`exp_b_eval.py`, `make_comparison.py`, `exp_b_qwen3_reranker_scores.json`,
`exp_b_results.json`, `comparison_table.md`, `exp_b_qwen3_reranker.sqlite`.
**Evaluation:** same fast numpy `_mmr_select` wrapper (40/40 equivalence trials), production
dedupe/section cap/MMR/top-12. Thresholds calibrated on dev for 0/7 OOC false top-5, least
answerable false-reject, midpoint of zero-loss plateau (operational 2 dp).

## Smoke test (1 gold chunk vs 5 distractors, SSC-02)

| Batch | Gold score | Max distractor | Gold rank | Peak allocated / reserved | ms/pair | Seq len min/mean/max |
| ---: | ---: | ---: | ---: | --- | ---: | --- |
| 4 | 1.0000 | 0.9956 (distractors 0.9956, 0.9888, 0.9951, 0.9468, 0.9634) | 1 | 1,767 / 1,804 MB | 147.8–173.6 | 196 / 284 / 450 |

Batch 4 succeeded and was chosen (batch 2/1 were not needed). No pair hit the content cap
(`capped_pairs=0` over all 11,839 pairs). Gold ranks first, but scores are saturated near 1
for same-guideline distractors (margin 0.0044) — relevant to the MRR results below.

## Full scoring totals

- 11,839 candidate pairs for 80 dev questions; 0 capped pairs.
- Run was resumed after an interruption: 4,136 pairs were already cached; 7,703 new pairs were
  scored in the resumed pass in 1,630 s (~212 ms/pair wall, batch 4, sorted by length within
  each question).
- Peak GPU allocation: **2,815.7 MB** (weights 1,136.4 MB; smoke peak 1,767 MB); allocator
  reserved 10,742 MB (PyTorch caching reserve, not all resident); GPU total 4,095.5 MB, free
  before load 3,301.4 MB. Server embedder/reranker were unloaded for this measurement.
- Latency: per-pair `elapsed_ms = batch wall time (tokenization + forward) / batch size`,
  summed per query. At K=160: mean 30.8 s, p50 31.1 s, **p95 40.6 s**. K=20/30/50 latencies
  below are sums over the first K candidates (estimated from the same measured per-pair
  timings, not separately re-timed).

## Standalone Qwen3-Reranker (rank by score, threshold gate)

Threshold 0.63 for every K; plateau 0.27–0.99; OOC max 0.2673, answerable min 0.9917;
OOC false top-5 = 0, answerable false-reject = 0% (0/73) for every K.

| K | R@5 | R@10 | MRR | Table R@10 | AIC % | Final R@10 | p95 ms | VRAM MB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 84.9 | 93.2 | 0.6621 | 78.9 | 91.78 | 90.41 | 5,852 | 2,816 |
| 30 | 84.9 | 93.2 | 0.6622 | 78.9 | 90.41 | 89.04 | 8,587 | 2,816 |
| 50 | 84.9 | 94.5 | 0.6635 | 84.2 | 90.41 | 87.67 | 13,770 | 2,816 |
| **160** | **84.9** | **94.5** | **0.6632** | **84.2** | **90.41** | **86.30** | **40,632** | **2,816** |

Standalone Qwen3-Reranker beats the E3 `bge_reranker_large` baseline on R@10 (94.5 vs 89.0),
table recall (84.2 vs 68.4), AIC (90.41 vs 89.04) and final R@10 (86.30 vs 84.93), with 0/7
OOC and 0% false-reject — but its MRR is lower (0.663 vs 0.727) and K=160 latency is 40.6 s
(11.8× the bge baseline; above the 12 s budget). At K=20 latency is 5.85 s (within budget)
with R@10 93.2 / table 78.9 / AIC 91.78 / final 90.41.

## Blended with Qwen3 Stage 1 RRF (best Exp A setups)

### A2a weighted RRF-of-ranks: `w/(k+r_stage1) + (1-w)/(k+r_qwen3)`, w=0.6, k=20

Decoupled OOC gate = max Qwen3-Reranker score over top-K ≥ 0.63 (same plateau 0.27–0.99;
0/7 OOC, 0% false-reject).

| K | R@5 | R@10 | MRR | Table R@10 | AIC % | Final R@10 | p95 ms | VRAM MB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 87.7 | 97.3 | 0.7059 | 94.7 | 93.15 | 91.78 | 5,852 | 2,816 |
| **30** | **90.4** | **97.3** | **0.7134** | **94.7** | **93.15** | **93.15** | **8,587** | **2,816** |
| 50 | 90.4 | 97.3 | 0.7150 | 94.7 | 93.15 | 93.15 | 13,770 | 2,816 |
| 160 | 90.4 | 97.3 | 0.7153 | 94.7 | 93.15 | 93.15 | 40,632 | 2,816 |

### A2b linear score blend: `0.7*minmax_rrf + 0.3*qwen3_reranker_score`

Threshold on blended score (calibrated per K): K=20/30/50 threshold 0.80 (plateau 0.72–0.88;
OOC max 0.7153, answerable min 0.8828); K=160 threshold 0.81 (plateau 0.72–0.89; OOC max
0.7153, answerable min 0.8946). 0/7 OOC, 0% false-reject for every K.

| K | R@5 | R@10 | MRR | Table R@10 | AIC % | Final R@10 | p95 ms | VRAM MB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 87.7 | 95.9 | 0.7295 | 94.7 | 83.56 | 82.19 | 5,852 | 2,816 |
| 30 | 87.7 | 97.3 | 0.7307 | 94.7 | 84.93 | 83.56 | 8,587 | 2,816 |
| 50 | 87.7 | 97.3 | 0.7317 | 94.7 | 89.04 | 89.04 | 13,770 | 2,816 |
| **160** | **89.0** | **97.3** | **0.7330** | **94.7** | **89.04** | **89.04** | **40,632** | **2,816** |

A2a blending gives better AIC/final recall (93.15/93.15) at lower MRR (0.713–0.715); A2b
gives the best MRR among B blended configs (0.733 at K=160) but lower AIC/final recall
(89.04/89.04). **Best B balance within the 12 s budget:** A2a weighted RRF, **K=30** —
R@5 90.4, R@10 97.3, MRR 0.7134, table 94.7, OOC 0/7, false-reject 0%, AIC 93.15%, final
R@10 93.15%, p95 8.59 s (estimated), VRAM 2,816 MB.

## Comparison with E3 baselines and Experiment A

| Config | R@5 | R@10 | MRR | Table R@10 | OOC false top-5 | False-reject | AIC % | Final R@10 | p95 ms | VRAM MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw Qwen3 RRF, no gate (K=160) | 86.3 | 95.9 | 0.7362 | 94.7 | 7 (no gate) | 0.0 | 90.41 | 89.04* | 10 (cached) | 1,146 |
| Qwen3 + bge_reranker_large K=160 (E3, thr 0.56) | 86.3 | 89.0 | 0.7266 | 68.4 | 0 | 1.4 | 89.04 | 84.93 | 3,437 | 3,461 |
| Qwen3 + bge_reranker_v2_m3 K=160 (E3, thr 0.48) | 83.6 | 90.4 | 0.6422 | 73.7 | 0 | 0.0 | 87.67 | 82.19 | 3,364 | 2,323 |
| Exp A best: weighted RRF w=0.6 k=20 K=20 + bge gate 0.15 | 87.7 | 95.9 | 0.7368 | 89.5 | 0 | 0.0 | 94.52 | 93.15 | 464 (est.) | 3,461 |
| Exp B: Qwen3-Reranker standalone K=160 | 84.9 | 94.5 | 0.6632 | 84.2 | 0 | 0.0 | 90.41 | 86.30 | 40,632 | 2,816 |
| Exp B: Qwen3-Reranker + A2a blend K=30 (best B budget) | 90.4 | 97.3 | 0.7134 | 94.7 | 0 | 0.0 | 93.15 | 93.15 | 8,587 (est.) | 2,816 |
| Exp B: Qwen3-Reranker + A2a blend K=160 | 90.4 | 97.3 | 0.7153 | 94.7 | 0 | 0.0 | 93.15 | 93.15 | 40,632 | 2,816 |
| Exp B: Qwen3-Reranker + A2b blend K=160 | 89.0 | 97.3 | 0.7330 | 94.7 | 0 | 0.0 | 89.04 | 89.04 | 40,632 | 2,816 |

\* raw RRF final R@10 from Experiment A post-processing with threshold 0 / no gate; E3's
"none" row reported 0.0 AIC/final recall due to its threshold artifact, not a real value.

**Tradeoffs:** Qwen3-Reranker + A2a blend K=30 has the highest R@10 (97.3) and table recall
(94.7) with 0/7 OOC and 0% false-reject, beating bge_reranker_large by +8.3 pp R@10 and
+26.3 pp table recall; it also beats raw Qwen3 RRF by +1.4 pp R@10 while adding an OOC gate.
It costs MRR vs raw Qwen3/bge (0.713 vs 0.736/0.727), AIC −1.4 pp vs Exp A best (93.15 vs
94.52), and latency 8.6 s at K=30 (18× Exp A's estimated 0.46 s at K=20). A2b K=160 gives the
best B MRR (0.733) at 40.6 s.

## Caveats / integration notes

- **No server integration:** Qwen3-Reranker was evaluated in an isolated `AutoModelForCausalLM`
  script because the installed `sentence-transformers 4.1.0` does not support native
  `CrossEncoder` for this model (needs ST ≥ 5.4.0 per the task constraint) and
  `services/inference/server.py` was not modified. Production use needs a CausalLM yes/no
  loader path (or an ST upgrade), profile pinning, and a registry entry; none were added.
- **VRAM co-residency:** 2,816 MB is measured with the server embedder/reranker unloaded.
  Qwen3 embedder alone measures 1,146 MB; both together would be ~3.96 GB, exceeding the
  4 GB RTX 3050 with desktop overhead (tight/not viable without sequential loading). It fits
  the E4 15,360 MB budget on a 16 GB T4. Reserved allocator memory (10.7 GB) is caching
  reserve, not resident VRAM.
- **Latency measurement:** per-pair elapsed is batch-amortized (tokenization + forward);
  K=160 p95 40.6 s is above the 12 s budget; K=20/30/50 values sum the first K pairs from
  measured per-pair timings and were not independently re-timed. Real serving would use
  batching across queries and could differ.
- **Score saturation:** smoke gold 1.0 vs distractors 0.9956; many relevant chunks score near
  1.0, which explains the lower standalone MRR despite high R@10/table recall. Blending with
  Stage 1 RRF recovers MRR partially (0.713–0.733 vs 0.663 standalone).
- Dev split only, 7 OOC; threshold 0.63 plateau 0.27–0.99 is wide on dev (OOC max 0.2673,
  answerable min 0.9917) but must be confirmed on expanded OOC/test data; test split (34)
  remains untouched. No production config/DECISION changes; pending owner review.

## Experiment B2 — E5 preparation

See `docs/chunking/E5_PREP_QUESTION_SET.md`: E5 rules, `data/real-eval` 40-PDF audit,
sample-size math (minimum +49 answerable dev questions for half-width <6 pp; practical target
+60–75 answerable + ~6–8 OOC), fastest expansion options, and human-review needs.
