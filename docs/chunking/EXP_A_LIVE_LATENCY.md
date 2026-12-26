# Experiment A finalists — live latency & gate-margin check (dev split)

**Date:** 2026-12-26
**Scope:** Live benchmark on the running local inference server (`services/inference/server.py`
on `127.0.0.1:8100`), dev split (80 questions: 73 answerable, 7 OOC). No cached scores were
used for the timed inference calls; no repo/config/DB/`DECISION.md` changes; test split
untouched.
**Server/models:** Qwen3 embedder `qwen3_embedding_0_6b` + reranker `bge_reranker_large`
loaded together; HTTP `/embed` (3 query variants per question) + `/rerank`; retrieval uses the
same in-memory numpy vector search + BM25 + RRF (k=60, candidate_limit=80) and post-processing
(dedupe, section cap, MMR λ=0.7, top-12) as the E3 harness. MongoDB vector/text search latency
is not included. Warmup (2 questions + 1 embed/rerank) and model load are excluded.
**Launcher note:** the Temp launcher was fixed to stop monkeypatching `CrossEncoder.__init__`
(a wrapper hid `activation_fn` from server.py's signature-aware F1 builder and caused double
sigmoid: live OOC scores ~0.5 instead of ~0.0001). After the fix, live scores match cached E3
scores (e.g. OOC-10 max 0.0487671 identical; SSC-17 min 0.24202643 live vs 0.24220563 cached,
FP16 rounding only).
**Scripts / raw output (Temp):** `exp_a_live_latency.py`, `exp_a_live_latency.json`.

## Live latency per question (n=80)

| Finalist | Component | mean ms | p50 ms | p95 ms | min | max |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **1. Qwen3 raw RRF + top-5 bge max-rerank gate (0.15)** | **total** | **607.22** | **620.32** | **678.43** | 440.89 | 705.72 |
| | embed (3 query variants) | 264.49 | 261.16 | 289.60 | 222.85 | 310.53 |
| | retrieval (vector+BM25+RRF) | 10.74 | 11.59 | 19.85 | 2.58 | 22.16 |
| | rerank (top-5 docs) | 278.95 | 289.32 | 345.52 | 125.13 | 368.28 |
| | post-process (MMR etc.) | 50.33 | 49.00 | 87.62 | 0.00 | 96.00 |
| **2. Qwen3 + bge weighted RRF w=0.6 k=20 K=20 + gate (0.15)** | **total** | **1,291.65** | **1,274.27** | **1,451.56** | 1,013.51 | 1,486.96 |
| | embed (3 query variants) | 276.10 | 268.88 | 316.66 | 244.56 | 346.34 |
| | retrieval (vector+BM25+RRF) | 11.24 | 11.76 | 20.56 | 2.20 | 29.03 |
| | rerank (top-20 docs) | 995.42 | 981.43 | 1,157.13 | 718.00 | 1,200.74 |
| | post-process (MMR etc.) | 6.00 | 6.27 | 8.23 | 0.00 | 10.42 |

- Both finalists pass live on dev: **OOC false top-5 = 0/7, answerable false-reject = 0/73**
  for both.
- Live p95 is higher than the earlier linear estimates (finalist 1: 678 ms vs ~150 ms
  estimate; finalist 2: 1,452 ms vs ~464 ms estimate) but both are well under the 12,000 ms
  budget. Finalist 1 is ~2.1× faster than finalist 2 at p95; most of the cost is reranker
  HTTP/GPU time (5 vs 20 docs per query).
- Peak VRAM during the live run: **2,218 MB** per-call peak, health `vram_allocated` 2,214 MB
  with Qwen3 embedder + bge reranker loaded (health `peak_vram_mb` 2,306 MB at end). This is
  lower than the 3,461 MB peak reported in E3 (likely cumulative/allocator peak in the earlier
  process); live measurement is ~2.2 GB for the pair.
- Warmup: embed 0.281 s, rerank 0.073 s (models already loaded); cold model load is excluded
  from per-query latency.

## Gate margins — exact OOC max vs answerable min (dev)

### bge max-rerank gate (threshold 0.15; top-5, top-20, top-160 identical extrema)

| Item | Cached E3 scores | Live scores |
| --- | ---: | ---: |
| OOC max (id) | 0.0487671 (OOC-10) | 0.0487671 (OOC-10) |
| Answerable min (id) | 0.24220563 (SSC-17) | 0.24202643 (SSC-17) |
| Class gap (ans min − OOC max) | 0.19343853 | 0.19325933 |
| Threshold − OOC max | +0.1012329 | +0.1012329 |
| Answerable min − threshold | +0.09220563 | +0.09202643 |
| Threshold position in gap | 52.3% | 52.4% |

OOC scores (top-5): OOC-10 0.0487671, OOC-06 0.01048909, OOC-01 0.00287835, OOC-09
0.00077029, OOC-08 0.00010805, OOC-05 0.00007905, OOC-02 0.00007662. Lowest answerables:
SSC-17 0.24220563, MEN-03 0.65434274, AKI-25 0.7890712 (top-5; 0.82275948 top-20),
MEN-13 0.83278133, MEN-06 0.8568123. Threshold 0.15 sits near the middle of the gap
(2.1× OOC max; 38% below the lowest answerable). Plateau 0.05–0.24 gives the same gate
decisions; this gate is **reasonably robust on dev**, though SSC-17 is the single tight
answerable and 7 OOC is a small sample.

### Qwen3 cosine floor gate (threshold 0.61; max cosine over variants × units)

| Item | Cached E3 scores |
| --- | ---: |
| OOC max (id) | 0.5800634 (OOC-08) |
| Answerable min (id) | 0.62438512 (SSC-17) |
| Class gap (ans min − OOC max) | 0.04432172 |
| Threshold − OOC max | +0.0299366 |
| Answerable min − threshold | +0.01438512 |
| Threshold position in gap | 67.5% |

OOC scores: OOC-08 0.5800634, OOC-10 0.54069996, OOC-01 0.5183056, OOC-09 0.50136983,
OOC-06 0.45758724, OOC-05 0.45597053, OOC-02 0.40525657. Lowest answerables: SSC-17
0.62438512, ARDS-05 0.67341214, MEN-05 0.69424474, VAP-05 0.70836633, MEN-06 0.71692038.
The gap is only **0.0443**, the calibrated plateau is only 0.59–0.62, and threshold 0.61 is
0.0144 (2.3% relative) below the lowest answerable. **The cosine floor is brittle:** a new
answerable near 0.60 becomes a false-reject, and a harder OOC near 0.62 becomes a false-accept.
The bge max-rerank gate has ~4.4× the class gap and ~6.4× the answerable-side margin.

## Takeaway

- Both finalists are fast enough in live use (p95 0.68 s vs 1.45 s), with 0/7 OOC and 0/73
  false-reject; finalist 1 is ~2.1× faster at p95.
- The bge gate (0.15) is much less brittle than the Qwen3 cosine floor (0.61); the cosine
  floor's 0.044 gap / 0.014 answerable-side margin is too thin for production without E5
  OOC expansion and re-calibration. The bge gate margin is 0.193 (0.101 above OOC max, 0.092
  below answerable min), with the same extrema for top-5/10/20/160 on dev.
- Recommendation for owner: prefer finalist 1 if raw RRF order metrics (R@10 95.9, table 94.7,
  AIC 90.41) are acceptable; choose finalist 2 for AIC 94.52 / final R@10 93.15 at ~2.1×
  latency. Either way, keep `DECISION.md` provisional until E5 finishes.
