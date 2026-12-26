# Experiment A + B — unified config comparison (dev split)

**Date:** 2026-12-26
**Owner decision (2026-12-26):** Experiment B (`Qwen3-Reranker-0.6B`) is **parked** as a future
bigger-GPU/quantized option — not integrated into `server.py`; strong OOC margin (0.2673 vs
0.9917 at thr 0.63) retained in the notes. Exp A finalists go to live latency benchmarking.
`DECISION.md` stays provisional until E5 finishes.
**Split:** dev only — 80 questions (73 answerable, 7 OOC; 19 table, 16 numeric, 9 spans).
Test split (34 questions) untouched; no DB writes/migrations; no production config,
`server.py`, registry, notebook, or `DECISION.md` changes. Pending owner review.
**Raw results:** `exp_a_results.json`, `exp_b_results.json`, `exp_ab_comparison_table.md`
(Temp copies: `C:/Users/abdom/AppData/Local/Temp/crag-local-tests/`).

**Column notes**
- **Thr** — calibrated dev threshold for 0/7 OOC false top-5 (2 dp). "none" = no gate.
- **R@5 / R@10 / MRR / Table R@10** — ranking metrics before the gate (as in E3), answerable
  questions; table tag n=19.
- **OOC false top-5** — out-of-corpus questions (n=7) where the gate accepts / top-5 passes
  threshold. Raw RRF has no gate → 7/7 by construction.
- **Ans. false-reject** — fraction of the 73 answerable questions the gate would reject.
- **AIC %** — answer-in-context after gate + dedupe/section cap/MMR/top-12 (gate-aware;
  rejected queries get empty context). **Final R@10** = recall@10 after the same post-process.
- **p95 ms** — measured where marked; Exp A K<160 and top-5 gate are linear estimates from
  E3's measured K=160 rerank cost; no-reranker rows are cached retrieval replay (query
  embedding not re-timed); Exp B K=160 is measured per-pair timing sum, K<160 is a subset sum
  of those per-pair timings (not independently re-timed).
- **VRAM MB** — E3 measured peak for Qwen3 embedder + `bge_reranker_large` (3,461 MB);
  Qwen3 embedder alone measured 1,146 MB; Exp B Qwen3-Reranker peak allocated 2,816 MB with
  server models unloaded (allocator reserve 10.7 GB is not resident).

| Config | Thr | R@5 | R@10 | MRR | Table R@10 | OOC false top-5 | Ans. false-reject | AIC % | Final R@10 | p95 ms | VRAM MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw Qwen3 RRF, no gate (K=160) | none | 86.3 | 95.9 | 0.7362 | 94.7 | 7 | 0.0 | 90.41 | 89.04 | 10 (cached) | 1,146 |
| Qwen3 + bge_reranker_large K=160 (E3 baseline) | 0.56 | 86.3 | 89.0 | 0.7266 | 68.4 | 0 | 1.4 | 89.04 | 84.93 | 3,437 | 3,461 |
| Qwen3 + bge_reranker_v2_m3 K=160 (E3) | 0.48 | 83.6 | 90.4 | 0.6422 | 73.7 | 0 | 0.0 | 87.67 | 82.19 | 3,364 | 2,323 |
| Exp A: Qwen3 raw RRF + decoupled bge max-rerank gate top-5 | 0.15 | 86.3 | 95.9 | 0.7362 | 94.7 | 0 | 0.0 | 90.41 | 89.04 | 150 (est.) | 3,461 |
| Exp A: Qwen3 raw RRF + cosine floor gate (no reranker) | 0.61 | 86.3 | 95.9 | 0.7362 | 94.7 | 0 | 0.0 | 90.41 | 89.04 | 10 (cached) | 1,146 |
| Exp A: Qwen3 raw RRF + BM25+cosine floor gate (no reranker) | 0.49 | 86.3 | 95.9 | 0.7362 | 94.7 | 0 | 0.0 | 90.41 | 89.04 | 10 (cached) | 1,146 |
| Exp A: Qwen3 raw RRF + BM25-only floor gate (no reranker) | 17.38 | 86.3 | 95.9 | 0.7362 | 94.7 | 0 | 5.5 | 86.30 | 84.93 | 10 (cached) | 1,146 |
| Exp A: weighted RRF w=0.6 k=20 K=160 + bge gate | 0.15 | 87.7 | 95.9 | 0.7404 | 89.5 | 0 | 0.0 | 91.78 | 91.78 | 3,437 | 3,461 |
| Exp A: linear blend w=0.7 K=160 + gate | 0.74 | 86.3 | 95.9 | 0.7367 | 89.5 | 0 | 0.0 | 90.41 | 90.41 | 3,437 | 3,461 |
| Exp A: bge pure rerank K=20 | 0.15 | 87.7 | 91.8 | 0.7237 | 73.7 | 0 | 0.0 | 90.41 | 83.56 | 464 (est.) | 3,461 |
| Exp A: weighted RRF w=0.6 k=20 K=20 + bge gate (best Exp A) | 0.15 | 87.7 | 95.9 | 0.7368 | 89.5 | 0 | 0.0 | 94.52 | 93.15 | 464 (est.) | 3,461 |
| Exp B: Qwen3-Reranker-0.6B standalone K=160 | 0.63 | 84.9 | 94.5 | 0.6632 | 84.2 | 0 | 0.0 | 90.41 | 86.30 | 40,632 | 2,816 |
| Exp B: Qwen3-Reranker-0.6B standalone K=50 | 0.63 | 84.9 | 94.5 | 0.6635 | 84.2 | 0 | 0.0 | 90.41 | 87.67 | 13,770 (est.) | 2,816 |
| Exp B: Qwen3-Reranker-0.6B standalone K=30 | 0.63 | 84.9 | 93.2 | 0.6622 | 79.0 | 0 | 0.0 | 90.41 | 89.04 | 8,587 (est.) | 2,816 |
| Exp B: Qwen3-Reranker-0.6B standalone K=20 | 0.63 | 84.9 | 93.2 | 0.6621 | 79.0 | 0 | 0.0 | 91.78 | 90.41 | 5,852 (est.) | 2,816 |
| Exp B: Qwen3-Reranker + weighted RRF w=0.6 k=20 K=160 | 0.63 | 90.4 | 97.3 | 0.7153 | 94.7 | 0 | 0.0 | 93.15 | 93.15 | 40,632 | 2,816 |
| Exp B: Qwen3-Reranker + weighted RRF w=0.6 k=20 K=50 | 0.63 | 90.4 | 97.3 | 0.7150 | 94.7 | 0 | 0.0 | 93.15 | 93.15 | 13,770 (est.) | 2,816 |
| **Exp B: Qwen3-Reranker + weighted RRF w=0.6 k=20 K=30 (best B budget)** | **0.63** | **90.4** | **97.3** | **0.7134** | **94.7** | **0** | **0.0** | **93.15** | **93.15** | **8,587 (est.)** | **2,816** |
| Exp B: Qwen3-Reranker + weighted RRF w=0.6 k=20 K=20 | 0.63 | 87.7 | 97.3 | 0.7059 | 94.7 | 0 | 0.0 | 93.15 | 91.78 | 5,852 (est.) | 2,816 |
| Exp B: Qwen3-Reranker + linear blend w=0.7 K=160 | 0.81 | 89.0 | 97.3 | 0.7330 | 94.7 | 0 | 0.0 | 89.04 | 89.04 | 40,632 | 2,816 |
| Exp B: Qwen3-Reranker + linear blend w=0.7 K=50 | 0.80 | 87.7 | 97.3 | 0.7317 | 94.7 | 0 | 0.0 | 89.04 | 89.04 | 13,770 (est.) | 2,816 |
| Exp B: Qwen3-Reranker + linear blend w=0.7 K=30 | 0.80 | 87.7 | 97.3 | 0.7307 | 94.7 | 0 | 0.0 | 84.93 | 83.56 | 8,587 (est.) | 2,816 |
| Exp B: Qwen3-Reranker + linear blend w=0.7 K=20 | 0.80 | 87.7 | 95.9 | 0.7295 | 94.7 | 0 | 0.0 | 83.56 | 82.19 | 5,852 (est.) | 2,816 |

**Key takeaways (dev only, pending owner review):**
1. **Decoupled gates work:** keeping Qwen3 raw RRF order with a max-rerank gate (0.15) gives
   R@10 95.9 / table 94.7 / MRR 0.7362 with 0/7 OOC and 0% false-reject; a no-reranker Qwen3
   cosine floor (0.61) or BM25+cosine floor (0.49) also reaches 0/7 OOC with 0% false-reject
   on dev. BM25 alone reaches 0/7 only at 5.5% false-reject.
2. **Best Exp A config:** weighted RRF w=0.6 k=20 with K=20 + decoupled bge gate 0.15:
   R@5 87.7 / R@10 95.9 / MRR 0.7368 / table 89.5 / AIC 94.52 / final R@10 93.15 / 0 OOC /
   0% false-reject / estimated p95 464 ms (K=20 rerank).
3. **Best Exp B budget config:** Qwen3-Reranker + weighted RRF w=0.6 k=20, K=30:
   R@5 90.4 / R@10 97.3 / MRR 0.7134 / table 94.7 / AIC 93.15 / final R@10 93.15 / 0 OOC /
   0% false-reject / estimated p95 8,587 ms / VRAM 2,816 MB. K=160 has the same R@10/table/
   AIC at MRR 0.7153 but 40.6 s p95 (over the 12 s budget).
4. **Tradeoff:** Qwen3-Reranker buys +1.4 pp R@10 and +5.3 pp table over Exp A best, but
   costs MRR (−0.023), AIC (−1.37 pp) and ~18× latency; it is also not integrated into the
   current inference server (isolated AutoModelForCausalLM script only).
5. **E5 still required** for qwen3_embedding_0_6b adoption (paired CI half-width 7.53 pp > 6);
   see `E5_PREP_QUESTION_SET.md` (minimum +49 answerable dev questions; target +60–75).
