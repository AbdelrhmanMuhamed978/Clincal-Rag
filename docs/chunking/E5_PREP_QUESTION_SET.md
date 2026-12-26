# E5 preparation — expanding the dev evaluation set (Experiment B2)

**Date:** 2026-12-26
**Scope:** Read-only inspection of `docs/chunking/DECISION.md` (E5 rules), the current dev/test
gold split, and `data/real-eval` (the older 40-PDF corpus workspace). No gold/test edits, no
re-indexing, no LLM generation run.

## 1. What the pre-registered rules require (DECISION.md)

- **E4 embedder rule:** adopt a new embedder only if, on dev, pre-rerank recall@10 improves by
  at least +3.0 pp vs `pubmedbert_msmarco`, the paired bootstrap 95% CI lower bound is > 0,
  table-tag recall does not drop, OOC false top-5 = 0 at the calibrated reranker threshold,
  and VRAM/latency budgets pass. **If the paired CI half-width for the decision metric exceeds
  6.0 pp, the candidate is not eligible yet and E5 synthetic-question screening must run
  before deciding.**
- **Noise/simplicity rule:** if the dev gold set cannot distinguish finalists (CI half-width
  > 6 pp on the decision metric), run E5 synthetic-question screening, **clearly labelled
  `source=synthetic`, never mixed into human-reviewed headline metrics**; confirm the final
  choice on the human-reviewed dev and test splits.
- **Current trigger:** on dev, `qwen3_embedding_0_6b` pre-rerank R@10 = 95.89 vs
  `pubmedbert_msmarco` 86.30 (paired diff **+9.59 pp**, 95% CI **[+2.74, +17.81] pp**,
  half-width **7.53 pp > 6 pp**; 8 gained, 1 lost, n=73 answerable). E5 is required before any
  adoption decision. The 34-question test split (31 answerable, 3 OOC) remains untouched and
  is reserved for `--final` milestone reporting.

## 2. How many additional dev questions are needed?

Paired per-question outcomes for qwen3 vs pubmedbert on the 73 dev answerables:
`+1` on 8 questions (qwen3-only hit), `-1` on 1 question (pubmedbert-only hit), `0` on 64.
Mean difference = 7/73 = 9.59 pp; per-question difference sd = 0.3378. Normal-approximation
half-width = 1.96·sd/√n = 7.75 pp at n=73 (bootstrap 10,000 resamples, seed 20261221:
7.53 pp).

| Target half-width | Required answerable dev questions | Add to current 73 |
| --- | ---: | ---: |
| < 6.0 pp (minimum, same discordance) | 122 | +49 |
| < 5.5 pp (margin) | 145 | +72 |
| < 5.0 pp | 176 | +103 |

Monte-Carlo expansion by drawing additional questions from the observed paired-outcome
distribution (30 trials each):

| Added answerable | Total answerable | Mean half-width | 95th percentile |
| ---: | ---: | ---: | ---: |
| 50 | 123 | 6.00 pp | 6.70 pp |
| 60 | 133 | 5.75 pp | 6.24 pp |
| 75 | 148 | 5.24 pp | 5.81 pp |

Sensitivity to how often new questions disagree between the two embedders (diff fixed at
9.59 pp):

| Discordance rate | Required answerable | Add |
| ---: | ---: | ---: |
| 10% | 97 | +24 |
| 12.3% (current) | 122 | +49 |
| 15% | 150 | +77 |
| 20% | 204 | +131 |

**Practical target:** add **~60–75 answerable dev questions** (total ~133–148 answerable) so
the paired half-width is below 6.0 pp with margin; keep the OOC proportion (~9%) by adding
~6–8 OOC controls, for a total dev set of roughly **145–160 questions**. Minimum under the
current discordance is ~50 answerable, but 60–75 is the safer target because bootstrap
half-width varies with the new questions.

## 3. Fastest ways to expand the dev set (test split untouched)

### Option 1 — add human-reviewed questions to the current 6-PDF gold corpus (recommended for final evidence)

- **Why fastest for the paired comparison:** the current S2 structured index (2,396 units),
  embeddings, rerank caches, gold matching rule and evaluator are already built. New questions
  on the same 6 guidelines need only query embedding + (cached/new) rerank scoring; no PDF
  re-parse, no re-index, no re-embed of the corpus.
- **How:** add ~60–75 answerable questions + ~6–8 OOC questions to
  `docs/chunking/bakeoff_gold.json` with `"split": "dev"` only (leave all 34 test questions
  unchanged). Cover the tag groups (table, numeric, spansPages) and all topics; include OOC
  controls not answerable from the 6 guidelines. Each expected entry needs `documentId`,
  `page`, `textHash`, and the verbatim `text` snippet; fill `reviewer` and `topic`.
- **Human review:** every new question needs source-page verification of the expected snippet,
  answerable/OOC label, tags, and topic. At ~10–15 min per question, 60–75 questions is
  roughly **10–19 reviewer-hours** (or ~5–10 h with two domain reviewers plus adjudication).
  Note: `reviewer` is currently empty on all 114 existing gold questions, so the expanded set
  should also record who reviewed each item; this is a research/eval set, not clinical
  validation.

### Option 2 — E5 synthetic-question screening (fastest wall-clock; prescribed by DECISION.md)

- Generate synthetic questions directly from the current S2 units (LLM such as MedGemma when
  the endpoint is available, or controlled templates), with expected chunk/page/snippet and
  synthetic OOC controls; target ~75–100 synthetic questions so the paired half-width drops
  below 6 pp with margin.
- Label every item **`source=synthetic`**, never mix it into human-reviewed headline metrics;
  use it only for the E5 eligibility screening, then confirm the final choice on the
  human-reviewed dev and test splits.
- Human review needed: programmatic validation of expected snippets/pages against source
  chunks, plus human spot-check of ~10–20% of synthetic items (roughly 2–4 h) and review of
  any near-threshold/ambiguous items. Synthetic questions can be lexically tied to chunk text
  (easier than real clinical questions) — report them separately and do not treat them as
  equivalent to human-written questions.

### Option 3 — reuse `data/real-eval` (40-PDF corpus): useful but not fastest

Inspection of `data/real-eval`:

- Old workspace `7f85086a28c64490963903fa280fb7bd`: **40 PDFs, 3,369 pages, 12,936 chunks**
  (all indexed; old chunking/index, not the current S2 2,396-unit structured index).
- **20 silver cases** (`silver-cases.json`, assistant-drafted, **not clinician-adjudicated**):
  fields `id`, `file`, `query`, `expectedPhrases`, `claims`, `evidence`, `tags`,
  `claimAlternatives`; covers 18 of the 40 documents; **no answerable/OOC labels, no dev/test
  split, no reviewer field**. 7 of the 20 cases are on documents in the current 6-PDF gold
  corpus (ARDS ×2, Sepsis ×2, VAP ×1, meningitis ×1, PE ×1); the other 13 are on documents
  outside it.
- **40-document coverage audit** (`coverage-eval.json`): title-derived reachability queries
  only (39/40 hit@5 and @10; GOLD miss was filename/version noise), not clinical Q&A.
- `live-eval-full.json`: 20 selected cases, 9 completed answer runs (Groq TPD limit); answer
  evaluation, not retrieval-gold labels.

Using this corpus to expand the dev evaluation would require re-indexing 40 PDFs with the
current S2 chunker, writing expected doc/page/snippet/tag/answerability/OOC labels, and
re-validating all 20 assistant-drafted silver cases against source pages. That is slower than
Option 1/2 and changes the corpus distribution; it is valuable for **external validity** later,
but not the fastest way to reduce the qwen3-vs-pubmedbert CI half-width. Re-validating the 7
overlapping silver cases could add a small number (~7) of human-reviewed dev questions in
~1–2 h, but is not enough by itself.

## 4. Human-review needs (summary)

- **Current state:** `reviewer` is empty on all 114 gold questions; the 20 real-eval silver
  cases are assistant-drafted and explicitly not clinician-adjudicated. The platform is
  research-only; no patient data.
- **For Option 1 (human-reviewed expansion):** ~60–75 new questions × (source snippet/page
  verification + answerable/OOC + tags + topic) ≈ 10–19 h of domain review; ideally two
  reviewers with adjudication for disagreements, plus a check that OOC questions are truly
  unanswerable from the 6-PDF corpus.
- **For Option 2 (synthetic E5 screening):** programmatic validation + ~10–20% human
  spot-check (~2–4 h), plus clinician/domain confirmation before any clinical claim; keep
  `source=synthetic` separate from headline human-reviewed metrics.
- **Test split discipline:** do not add to, tune on, or score the 34-question test split
  during expansion; it stays frozen for the final `--final` milestone report after owner
  approval.
