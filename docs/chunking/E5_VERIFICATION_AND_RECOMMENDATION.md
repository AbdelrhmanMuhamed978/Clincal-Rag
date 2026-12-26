# E5 verification checks + recommendation draft (no migrations applied)

**Date:** 2026-12-26
**Scope:** CPU-only echo-free paired CI and `E5-O01` spot-check; isolated 19-query
`Qwen3-Reranker-0.6B` margin check; recommendation draft only. No `server.py`, config, DB,
migration, test-split, or `DECISION.md` changes. Server was stopped/unloaded around the
isolated reranker check and restarted cleanly afterwards (health 200, models lazy-loaded).

## 1. Echo-free paired CI (qwen3 vs pubmedbert pre-rerank R@10)

Dropped the 18 echo-flagged synthetic answerables (`E5-A02, A03, A05, A13, A21, A22, A23,
A24, A25, A28, A30, A33, A34, A47, A51, A52, A53, A54`). Bootstrap 10,000 resamples, seed
20261221, paired by question.

| View | n | qwen3 R@10 | pubmedbert R@10 | Δ | 95% CI | half-width | gained/lost |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| Original 80 | 73 | 95.89 | 86.30 | +9.59 pp | [+2.74, +17.81] | 7.53 pp | 8 / 1 |
| Echo synthetic (dropped) | 18 | 100.00 | 100.00 | +0.00 pp | [0.00, 0.00] | 0.00 pp | 0 / 0 |
| Non-echo synthetic | 47 | 97.87 | 91.49 | +6.38 pp | [+0.00, +14.89] | 7.45 pp | 3 / 0 |
| **Non-echo combined** | **120** | **96.67** | **88.33** | **+8.33 pp** | **[+3.33, +14.17]** | **5.42 pp** | **11 / 1** |

**Result: the echo-free combined CI still holds below 6.0 pp (half-width 5.42 pp).** The
non-echo synthetic set alone is still 7.45 pp (too small / low discordance), and all 18 echo
items are hit@10 by both embedders (100% / 100%), so they inflate synthetic ease; dropping
them keeps the combined screening target.

## 2. `E5-O01` spot-check and exact bge top-5 scores

**`E5-O01`** — “Which empiric antibiotic regimen is advised for a patient with febrile
neutropenia and suspected gram-negative bacteremia?” (OOC, bge top-5 max 0.7846, top-20 max
0.9002).

Top-3 bge-ranked candidates:

| Rank | Score | Chunk (page) | Content |
| ---: | ---: | --- | --- |
| 1 | 0.900179 | `VAP. IDSA.pdf#154` (p3) | VAT antibiotic recommendation / initial treatment of VAP and HAP |
| 2 | 0.848596 | `VAP. IDSA.pdf#296` (p26) | HAP empiric MRSA coverage (vancomycin or linezolid) |
| 3 | 0.784649 | `VAP. IDSA.pdf#308` (p28) | MSSA empiric regimen / narrow-spectrum options |

Raw RRF top-3: `VAP. IDSA.pdf#308` (p28), `VAP. IDSA.pdf#279` (p23), `VAP. IDSA.pdf#219`
(p21) — all VAP/HAP empiric-antibiotic text.

**SSC/VAP silence check (whole-word search over all units):**
- `febrile neutropenia`, `neutropenia`, `febrile`, `chemotherapy`, `granulocyte`, `ANC`:
  **0 units** in both SSC and VAP.
- Partial overlap only: `immunosuppress` 5 units each (SSC antifungal/immunosuppression
  remarks; VAP explicitly says its recommendations are **not intended for immunosuppressed
  patients**), and `neutrophil` 2 SSC / 1 VAP units (general biomarker mentions, e.g.,
  sTREM-1 / WBC characteristics).
- Conclusion: SSC and VAP are **silent on febrile neutropenia**; the high bge score is driven
  by shared “empiric antibiotic / gram-negative” phrasing in VAP/HAP chunks, not by an answer
  in the corpus. `E5-O01` is a genuine hard OOC.

**Exact bge top-5 scores (Stage 1 top-5 max-rerank gate):**

| Question | bge top-5 scores | max |
| --- | --- | ---: |
| AKI-25 | 0.2738656, 0.7608284, 0.66006283, 0.76664324, 0.7890712 | 0.7890712 (0.0109 below 0.80) |
| E5-A14 | 0.3381864, 0.00641316, 0.18653921, 0.00019411, 0.05203782 | 0.3381864 |

## 3. Isolated `Qwen3-Reranker-0.6B` margin check (19 queries × top-5 = 95 pairs)

Isolated FP16 script, `max_length=1536`, official template, batch 4; server stopped/unloaded
before, restarted after. 95 pairs in 12.8 s, model load 5.3 s, peak allocated **1,958.7 MB**.
Full 19-row results: `exp_b_margin_results.json`.

| Group | Questions | Qwen3-Reranker max (top-5) | bge max (top-5) |
| --- | --- | ---: | ---: |
| Original OOC (7) | OOC-01,02,05,06,08,09,10 | 0.0001–0.0519 | 0.0001–0.0488 |
| New OOC (7 of 8) | E5-O02,03,04,05,06,07,08 | 0.0003–0.0759 (E5-O04 0.0159) | 0.0018–0.6580 |
| **Hard OOC outlier** | **E5-O01** (febrile neutropenia) | **0.9399** | **0.7846** |
| bge false-rejects (4) | SSC-17, MEN-03, AKI-25, E5-A14 | **0.9946–0.9980** (SSC-17 .9976, MEN-03 .9980, AKI-25 .9946, E5-A14 .9971) | 0.2422–0.7891 |

**Separation verdict:**
- **E5-O04** (status asthmaticus) is **cleanly separated**: Qwen3-Reranker 0.0159 vs the four
  bge false-rejects 0.9946–0.9980; likewise 13 other OOC are ≤0.0759.
- **E5-O01 does not overlap** the four bge false-rejects in this top-5 check (0.9399 vs
  0.9946–0.9980; gap 0.0547 to AKI-25; full Exp B answerable min was 0.9917, gap 0.0518), so
  it is still separable from answerables with a ~0.96 threshold — but it sits far above every
  other OOC (next highest 0.0759) and is the single hardest OOC for **both** rerankers.
  Unlike bge (where E5-O01 0.7846 > answerable min 0.2422, class overlap), Qwen3-Reranker
  keeps a narrow ~0.05 margin on E5-O01; the other 14 OOC have a ~0.92 margin.

## 4. Recommendation draft (pending owner approval; not applied)

Assuming the echo-free CI holds (it does: 5.42 pp < 6.0 pp combined), the draft recommendation
is:

**Adopt Finalist 2 — `qwen3_embedding_0_6b` + `bge_reranker_large` weighted RRF `w=0.6 k=20
K=20` — with a top-5 Stage 1 gate (not top-20).**

- Gate definition: score = max `bge_reranker_large` score over the **top-5 Qwen3 raw Stage 1
  RRF candidates**; recalibrated pass threshold **0.80** on the 15-OOC expanded dev set
  (0/15 OOC false top-5; top-20 gate rejected because it needs 0.91 and costs 5.1%
  false-reject vs 2.9% for top-5).
- Combined 153 evidence (top-5 gate 0.80): F2 R@5 92.75, R@10 97.83, MRR 0.8122, table R@10
  93.1, AIC 94.20, final R@10 92.75, OOC 0/15, false-reject 2.9% (4/138); F1 R@5 92.03, R@10
  97.10, MRR 0.7983, table 93.1, AIC 92.75, final R@10 91.30, same OOC/false-reject. F2 wins
  combined accuracy at equal table/OOC/false-reject; live p95 F2 1,452 ms vs F1 678 ms (both
  within 12 s). F1 keeps the original-80 table edge (94.7 vs 89.5).
- **3-zone gray-zone option (recommended for rollout):**
  - **Hard reject:** top-5 gate score < **0.15** → 11/15 OOC hard-rejected (all original OOC
    plus low-score new OOC), **0/138 answerables** hard-rejected.
  - **Gray zone — abstain or answer with caution:** **0.15 ≤ score < 0.80** → 4/15 OOC
    (`E5-O01` 0.7846, `E5-O04` 0.6580, `E5-O06` 0.3006, `E5-O07` 0.2986) and 4/138 answerables
    (`SSC-17` 0.2422, `E5-A14` 0.3382, `MEN-03` 0.6543, `AKI-25` 0.7891). **`MEN-03` is gray,
    not hard-blocked**; `SSC-17` is gray pending the table fix; `AKI-25` is gray just below
    the pass boundary.
  - **Pass:** score ≥ **0.80** → 134/138 answerables, 0/15 OOC.
  - Gray-zone policy (abstain vs caution flag / retrieval-with-warning) to be defined; the
    thresholds are draft and must be re-checked after the table fix and human review.
- **Targeted table-row header fix for `SSC-17`:** prepend table title + column headers to
  table-row chunks before embedding/rerank, e.g. turn `70 (154) 2.1 2.1 2.1` into
  `Table 4 — 30 mL/kg in liters, by weight and height | Weight 70 (154) kg | Height 1.5 m:
  2.1 | 1.7 m: 2.1 | 1.9 m: 2.1`. Apply to table units/rows, validate on SSC-17 and all table
  questions; do not run a migration until approved.
- **Next while gray-zone is reviewed:** prep F2–F5 and W6 MedGemma/Groq testing; keep the
  34-question test split frozen; update `DECISION.md` only after owner approval and
  human-reviewed/test-split confirmation.
