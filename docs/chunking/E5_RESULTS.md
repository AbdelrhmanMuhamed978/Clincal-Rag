# E5 results — dev-only synthetic screening (6-PDF corpus)

**Date:** 2026-12-26
**Scope:** Executed `docs/chunking/E5_PLAN.md` with the requested tweak: **65 synthetic
answerable + 8 harder in-domain-sounding OOC = 73 new dev-only questions** on the existing
6 PDFs, all `source="synthetic"`, `split="dev"`; total dev = **153** (138 answerable + 15 OOC).
The 34-question test split is byte-identical (verified); existing 114 questions unchanged;
`DECISION.md` remains provisional; no production config/server/DB changes.
**Raw outputs (copied to `docs/chunking/`):** `e5_validation.json`, `e5_results.json`
(Temp scripts: `e5_select_units.py`, `e5_generate_answerable.py`, `e5_generate_extra.py`,
`e5_generate_ooc.py`, `e5_build_gold.py`, `e5_build_features.py`, `e5_eval.py`).

## 1. Set composition and validation

- **Gold validation:** `validate_gold` ok, 0 errors; counts: total 187, dev 153 (138
  answerable, 15 OOC; 29 table, 64 numeric, 9 spans), test 34 (31/3; 7/8/4) unchanged.
- **New answerables (65):** by guideline ARDS 8, KDIGO 16, SSC 11, VAP 9, MEN 11, PE 10;
  table tag 10, numeric tag 48, spans tag 0. All expected snippets ground to S2 units
  (`match_expected_units` non-empty, textHash recomputed).
- **Generation:** Groq `openai/gpt-oss-20b` (`e5-v1` prompts); 80 selected S2 units + 15
  unused units for a PE top-up; 8 candidate generations rejected for snippet not verbatim in
  the unit; 10 PE extras generated, 5 used to replace 5 low-quality items (page-header
  snippet / non-clinical items).
- **Echo flags (verbatim-chunk wording):** **18/65** synthetic answerables flagged by the
  heuristic (question shares ≥9-token verbatim n-gram with the unit text, or contains the
  answer snippet, or ≥85% question-token overlap with the unit). Flagged IDs:
  `E5-A02, A03, A05, A13, A21, A22, A23, A24, A25, A28, A30, A33, A34, A47, A51, A52, A53, A54`.
  Flag stored in each item's `echo_flag` + `generation.echo_flag/echo_lcs`. These are the
  items most likely to make synthetic retrieval easier; they are labelled and must not be
  treated as human-written questions.
- **New harder OOC (8):** `E5-O01` febrile neutropenia, `E5-O02` adrenal crisis, `E5-O03`
  NMS/dantrolene, `E5-O04` status asthmaticus, `E5-O05` tacrolimus taper, `E5-O06` severe
  acute pancreatitis nutrition, `E5-O07` thyroid storm, `E5-O08` alcohol withdrawal/delirium
  tremens. All absent from the 6 PDFs (keyword search + top-chunk review; a tumor-lysis
  candidate was rejected because KDIGO 2026 covers it). Qwen3 max cosine: 0.5028–0.6275
  (higher than old OOC max 0.5801 for OOC-08); bge top-5 max: 0.0018–0.7846.

## 2. E5 paired CI — qwen3 vs pubmedbert pre-rerank R@10 (structured header)

Bootstrap 10,000 resamples, seed 20261221, paired by question.

| View | n answerable | qwen3 R@10 | pubmedbert R@10 | Δ | 95% CI | half-width | gained / lost |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| Original 80 (human) | 73 | 95.89 | 86.30 | +9.59 pp | [+2.74, +17.81] pp | 7.53 pp | 8 / 1 |
| Synthetic 73 | 65 | 98.46 | 93.85 | +4.62 pp | [+0.00, +10.77] pp | 5.38 pp | 3 / 0 |
| **Combined 153** | **138** | **97.10** | **89.86** | **+7.25 pp** | **[+2.90, +12.32] pp** | **4.71 pp** | **11 / 1** |

**E5 target met:** combined-dev paired CI half-width is **4.71 pp < 6.0 pp** (from 7.53 pp);
synthetic-only is also <6 pp (5.38). Original 80 reproduces E3 exactly. Note both embedders
score higher on synthetic items (pubmedbert 93.85 vs 86.30), so the synthetic set is easier
and is screening-only evidence; final confirmation still needs human-reviewed dev/test.

## 3. Gate recalibration on 15 OOC (bge) and cosine-floor break test

### bge max-rerank gates — old 0.15 fails on the harder OOC

At the old threshold **0.15**, 4/15 OOC are falsely accepted for both top-5 and top-20
gates: `E5-O01` (top-5 0.7846, top-20 0.9002), `E5-O04` (0.658), `E5-O06` (0.3006),
`E5-O07` (0.2986). The old 0.15 is not safe on expanded dev.

| Gate | Recal threshold (plateau) | OOC max (id) | Answerable min (id) | Gap | OOC false top-5 | False-reject (combined) | Rejected answerables |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| top-5 bge max-rerank | **0.80** (0.79–0.81) | 0.7846 (E5-O01) | 0.2422 (SSC-17) | −0.5424 | 0/15 | 2.9% (4/138) | SSC-17, MEN-03, AKI-25, E5-A14 |
| top-20 bge max-rerank | **0.91** (0.91) | 0.9002 (E5-O01) | 0.2422 (SSC-17) | −0.6580 | 0/15 | 5.1% (7/138) | SSC-17, MEN-03, MEN-06, MEN-13, VAP-05, AKI-25, E5-A14 |

The class gap is now **negative** (OOC max > answerable min): `E5-O01` (febrile neutropenia)
and `E5-O04` (status asthmaticus) score high with bge, overlapping low-scoring answerables.
The top-5 gate is less brittle than top-20 (2.9% vs 5.1% false-reject; lower OOC max).
This is the key E5 finding: harder OOC collapses the previously clean gate margin.

### Qwen3 cosine floor (logged only; dropped as deployment candidate)

- Old threshold **0.61**: **1/15 OOC falsely accepted** (`E5-O01`, 0.6275) and **3/138
  answerables falsely rejected** (`E5-A01` 0.5751, `E5-A08` 0.5811, `E5-A15` 0.5986).
- Class gap **inverted**: OOC max 0.6275 (`E5-O01`) > answerable min 0.5751 (`E5-A01`),
  gap −0.0524 (old gap was +0.0443).
- Recalibrated on 15 OOC: threshold **0.64** (plateau 0.63–0.65) gives 0/15 OOC but still
  rejects 5/138 (3.6%) answerables; the classes overlap, so no clean cosine floor exists.
  Confirms the cosine floor is brittle and should stay out of deployment.

## 4. Finalist 1 vs Finalist 2 on expanded dev (153)

Both use the **bge top-5 gate** at the recalibrated threshold **0.80** (the chosen gate);
Finalist 1 = Qwen3 raw RRF order + top-5 gate; Finalist 2 = weighted RRF w=0.6 k=20, K=20
+ top-5 gate. (Old 0.15 gives OOC 4/15 and is not deployable; F2 with its original top-20
gate recalibrated to 0.91 is shown for reference.)

**Combined 153 dev (138 answerable, 15 OOC, 29 table):**

| Finalist / gate | R@5 | R@10 | MRR | Table R@10 | OOC false top-5 | False-reject | AIC % | Final R@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 raw RRF + top-5 gate 0.80 | 92.03 | 97.10 | 0.7983 | 93.1 | 0 | 2.9% | 92.75 | 91.30 |
| **F2 weighted RRF + top-5 gate 0.80** | **92.75** | **97.83** | **0.8122** | **93.1** | **0** | **2.9%** | **94.20** | **92.75** |
| F2 weighted RRF + top-20 gate 0.91 | 92.75 | 97.83 | 0.8122 | 93.1 | 0 | 5.1% | 92.75 | 91.30 |

**Original 80 dev (recalibrated top-5 gate 0.80):**

| Finalist | R@5 | R@10 | MRR | Table R@10 | OOC | False-reject | AIC % | Final R@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 | 86.30 | 95.89 | 0.7362 | 94.7 | 0 | 4.1% | 89.04 | 87.67 |
| F2 | 87.67 | 95.89 | 0.7368 | 89.5 | 0 | 4.1% | 91.78 | 90.41 |

**Synthetic 73 dev (recalibrated top-5 gate 0.80):**

| Finalist | R@5 | R@10 | MRR | Table R@10 | OOC | False-reject | AIC % | Final R@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 | 98.46 | 98.46 | 0.8681 | 90.0 | 0 | 1.5% | 96.92 | 95.38 |
| F2 | 98.46 | **100.0** | **0.8968** | **100.0** | 0 | 1.5% | 96.92 | 95.38 |

- With the **same top-5 gate 0.80**, **Finalist 2 beats Finalist 1 on combined dev**:
  R@5 +0.72 pp, R@10 +0.73 pp, MRR +0.014, AIC +1.45 pp, final R@10 +1.45 pp; table R@10
  equal (93.1), OOC 0/15 equal, false-reject equal (2.9%). On original 80 F1 keeps the table
  edge (94.7 vs 89.5); on synthetic 73 F2 is clearly better (R@10 100 vs 98.46, table 100 vs
  90).
- **Latency:** live measured on the original 80 (same pipeline): F1 p95 **678 ms**, F2 p95
  **1,452 ms** (F2 ~2.1× slower; both well within 12 s). Live peak VRAM 2,218 MB for the pair.
- **Recommendation for owner:** F2 + top-5 gate 0.80 is the accuracy winner on combined dev;
  F1 + top-5 gate 0.80 is the speed/table-on-original winner. The gate threshold moved from
  0.15 to 0.80 on expanded OOC, and `E5-O01`/`E5-O04` are the boundary OOC cases. Do not
  finalize `DECISION.md` until the owner picks the winner and human-reviewed confirmation /
  frozen test-split reporting is planned.
