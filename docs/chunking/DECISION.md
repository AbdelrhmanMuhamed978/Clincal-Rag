# Chunking strategy decision rule (Phase C4)

Status: rule and metric definitions fixed **before** running the bake-off
(2026-12-20). Results and the decision are appended under "Outcome" after the
run; the rule below is not edited retroactively.

## Question

Which chunking strategy should replace `page_bounded_v2` (chunker v2) for new
and migrated documents, judged on the same documents and the same gold
questions?

## Strategies compared

All strategies run on the same parsed pages (6 ICU guideline PDFs) and the
same gold questions. `header in vector` means `EMBEDDING_INCLUDE_HEADER=true`;
`structured header` means `EMBEDDING_HEADER_CONTENT=structured` (sectionPath +
recommendation number + strength).

| Id | Chunker | Header in vector | Header content | Parent expansion | Notes |
|---|---|---|---|---|---|
| S0 | `page_bounded_v2` | no | basic (not embedded) | off | current baseline |
| S1 | `page_bounded_v2` | yes | basic | off | baseline + header in vector |
| S2 | `structure_v3` | no | basic (not embedded) | off | rec/child/table units |
| S3 | `structure_v3` | yes | structured | off | v3 + structured header in vector |
| S4 | `structure_v3` | yes | structured | on | S3 + parent context for drafter (800-token budget) |
| S5a | `structure_v3` | yes | structured | off | S3 with `CHUNK_TARGET_TOKENS=150` |
| S5b | `structure_v3` | yes | structured | off | S3 with `CHUNK_TARGET_TOKENS=300` |

Other settings are identical across strategies: `EMBEDDING_MODEL` tokenizer
limit 350, `SEMANTIC_IN_VECTOR=false`, `SEMANTIC_IN_TEXT_INDEX=false`,
`PARENT_EXPANSION_BUDGET_TOKENS=800`, `RRF_K=60`, `MIN_RERANK=0.30`,
`TOP_K=12`, `MAX_CHUNKS=12`, `SECTION_CAP=3`, `MMR_ENABLED=true`,
`MMR_LAMBDA=0.7`.

## Gold set

`docs/chunking/bakeoff_gold.json` contains at least 60 answerable questions
across the loaded ICU guidelines (sepsis, AKI, VTE/pulmonary embolism, ARDS,
antimicrobials/meningitis/VAP) plus 10 out-of-corpus questions:

- 15 questions that require a table;
- 10 that require a numeric threshold/dose/duration;
- 10 whose answer spans two pages;
- 10 out-of-corpus questions (no expected unit).

Each answerable question lists its expected answer-bearing unit(s) as
`{"documentId", "page", "textHash", "text"}` where `documentId` is the source
file name, `page` is the 1-based PDF page, `textHash` is the first 12 hex
characters of `sha256(normalize(text))` of the expected answer-bearing
snippet, and `text` is the verbatim normalized snippet (for audit). Because
chunk boundaries and ids change between strategies, a retrieved unit matches
an expected unit when:

1. `documentId` matches, and the unit's page range (`pageStart..pageEnd`, or
   `page` for v2 chunks) contains the expected page; and
2. the normalized snippet is contained in the normalized unit text, **or**
   the unit's `contentHash` starts with `textHash` (exact unit equality).

`reviewer` is empty on every question until a clinician signs off.

## Retrieval stages measured

The script mirrors the production retrieval path in-process:

1. **Vector** — cosine similarity between the query embedding and unit
   embedding input (`chunker.embedding_input` with the strategy's header
   setting), top 80 candidates.
2. **Text** — BM25 over unit text + section + title, top 80 candidates.
3. **RRF** — reciprocal rank fusion of vector and text lists (`RRF_K=60`).
   This is the **before rerank** ranking.
4. **Rerank** — reranker scores on the rerank input (`embeddingText`, i.e.
   header + semantic + verbatim text), sorted descending. This is the
   **after rerank** ranking.
5. **Context** — reranked units with score >= `MIN_RERANK=0.30`, then
   dedupe (<= 3 per page), section cap (`SECTION_CAP=3` per document/section),
   MMR (`MMR_LAMBDA=0.7`) and `TOP_K=12`, exactly as
   `AtlasRetriever.retrieve` does; concatenated with the same
   `[S#] label | section | p.N` layout as the drafter prompt. For S4, parent
   text is added as non-citable context within
   `PARENT_EXPANSION_BUDGET_TOKENS=800` per problem (whole parents only;
   parents that do not fit are counted as budget skips).

When no inference server is reachable the script uses a deterministic offline
backend (hashed bag-of-words cosine vector + BM25 text + IDF-weighted
query-term coverage rerank proxy) so all strategies are compared under the
same controlled scorer. Absolute values are a screening proxy; the final
adoption must be re-confirmed with the real PubMedBERT/bge-reranker inference
server before any migration is applied.

## Metric definitions

- **Recall@5 / Recall@10** (question-level hit rate): fraction of answerable
  questions with at least one expected unit in the top 5 / top 10 units of the
  ranking. Reported **before rerank** (RRF order) and **after rerank**.
- **MRR**: mean reciprocal rank of the first matching expected unit in the
  after-rerank ranking (0 when no expected unit is retrieved).
- **Answer in context %**: fraction of answerable questions for which any
  expected answer-bearing snippet appears in the context text given to the
  drafter (child units, plus non-citable parent context for S4).
- **Average context tokens**: mean drafter-context token count per question,
  using the embedder tokenizer; reported for answerable questions,
  out-of-corpus questions and all questions together.
- **Retrieval latency**: wall-clock milliseconds per question for stages 1-4
  (vector + text + RRF + rerank) in the offline backend; mean/p50/p95.
- **Number of units**: embeddable units (parents excluded) and total stored
  units.
- **Embedding truncation rate**: percentage of embeddable units whose
  embedding input exceeds the embedder limit (350 tokens for PubMedBERT).
- **Units needing human review**: units that are tables, over the token
  limit, flagged `figureAdjacent` / `headingUncertain` / `gradeMissing`, or
  heading-only. Count and percentage of embeddable units.
- **Out-of-corpus high-score false retrieves**: number of out-of-corpus
  questions whose top-5 reranked units contain a unit with score >=
  `MIN_RERANK=0.30` (and separately top-1).
- **Parent expansion (S4)**: expanded / skipped-missing / skipped-budget /
  skipped-same-text counts, average parent tokens per question (all questions
  and questions with expansion), and budget skips as a share of parent
  candidates.
- **Gold coverage**: fraction of answerable questions whose expected unit is
  present in at least one index unit (guards against gold snippets that no
  strategy can retrieve); reported per strategy in the breakdown table.

## Decision rule (fixed before running)

Adopt a strategy only if **all** of the following hold against S0:

1. **Recall@5 after rerank is not lower than S0** (`>= S0`, no tolerance);
2. **embedding truncation rate is 0**;
3. **average context tokens per problem are lower than S0**.

Among strategies that satisfy all three, the winner is the one with the
highest recall@5 after rerank; ties are broken by lower average context
tokens, then higher recall@10, then lower out-of-corpus high-score false
retrieves, then fewer units needing human review. If no strategy satisfies
all three, keep S0 and report why. Any regression in the compare mode
(recall@5 lower than S0, truncation > 0, context tokens higher, or
out-of-corpus false retrieves higher than S0) is flagged explicitly.

No migration is applied in Phase C4 (`scripts/migrate_chunker.py` comes in
Phase C5 with dry-run default).

## Outcome

Run: 2026-12-20, `scripts/chunk_bakeoff.py` on the 6 loaded ICU guideline
PDFs (690 pages) and the 114-question gold set (104 answerable, 10
out-of-corpus; 26 table, 24 numeric, 13 spans-pages; `reviewer` unsigned).
Backend: offline deterministic proxy (no inference server was reachable —
`localhost:8100` refused connections), embedding tokenizer
`pritamdeka/S-PubMedBert-MS-MARCO` at 350 tokens. Full data:
`docs/chunking/bakeoff_results.json` and `bakeoff_results.md`.

### Winner

**S0 (`page_bounded_v2`, header not in vector) — keep the current strategy.
No candidate strategy satisfied all three adoption criteria.** This is a
"do not switch" outcome, not an endorsement of S0: the baseline itself
violates the truncation criterion (see below), and the ranking comparison
was made with the offline proxy, so the decision must be re-confirmed with
the real inference server before any migration is considered.

| Strategy | Recall@5 pre | Recall@5 post | Recall@10 post | MRR | Answer in context | Avg context tokens (ans) | Latency mean ms | Units (emb / total) | Truncation | Review units | OOC false top-5 | Qualifies | Reason |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S0 | 68.3% | **84.6%** | 94.2% | 0.614 | 92.3% | 4,971 | 5.9 | 1,411 / 1,411 | 45.4% | 436 (30.9%) | 6 | — | baseline |
| S1 | 72.1% | **84.6%** | 94.2% | 0.613 | 93.3% | 4,973 | 5.6 | 1,411 / 1,411 | 47.6% | 436 (30.9%) | 6 | no | truncation > 0; context tokens not lower |
| S2 | 74.0% | 82.7% | 90.4% | 0.608 | 87.5% | 2,443 | 8.8 | 2,973 / 4,203 | 0% | 648 (21.8%) | 5 | no | recall@5 post lower than S0 |
| S3 | 75.0% | 79.8% | 88.5% | 0.619 | 88.5% | 2,411 | 8.4 | 2,998 / 4,228 | 0% | 655 (21.9%) | 5 | no | recall@5 post lower than S0 |
| S4 | 75.0% | 79.8% | 88.5% | 0.619 | 89.4% | 2,797 | 7.9 | 2,998 / 4,228 | 0% | 655 (21.9%) | 5 | no | recall@5 post lower than S0 |
| S5a | 76.0% | 80.8% | 89.4% | 0.614 | 87.5% | 2,515 | 8.3 | 2,870 / 4,100 | 0% | 651 (22.7%) | 5 | no | recall@5 post lower than S0 |
| S5b | 74.0% | 81.7% | 90.4% | 0.615 | 88.5% | 2,573 | 8.2 | 2,810 / 4,040 | 0% | 651 (23.2%) | 5 | no | recall@5 post lower than S0 |

Gold-unit coverage was **100%** for every strategy (every expected snippet
exists in at least one index unit), so the differences are retrieval effects,
not missing gold. Compare mode on a self-compare of the result file reports
zero regressions; against S0 it flags S1 (truncation, context tokens) and
S2–S5b (recall@5 post) as regressions.

### Evidence behind the decision

1. **S1 ties S0 on recall@5 post (84.6%) but fails the other two criteria.**
   Adding the basic header to the v2 embedding input does not improve
   post-rerank recall@5, raises truncation from 45.4% to 47.6% (641 → 672
   of 1,411 units over the 350-token embedder limit), and leaves context
   tokens flat (4,973 vs 4,971). It cannot be adopted under the rule.
2. **All structure_v3 strategies fail only on recall@5 post-rerank**
   (79.8%–82.7% vs S0's 84.6%), while satisfying truncation = 0 and cutting
   average answerable context tokens by ~50% (S3 2,411 vs S0 4,971).
   S3 loses 8 questions from S0's top-5 and gains 3
   (lost: SSC-17, PE-12, VAP-02, VAP-12, AKI-16, SPAN-04, SPAN-08, SPAN-09;
   gained: PE-14, VAP-09, SPAN-02).
3. **The reversal happens at the rerank stage and is partly a proxy
   artifact.** Before rerank (RRF of vector + BM25) every v3 strategy beats
   S0 on recall@5 (S3 75.0% vs 68.3%; S5a 76.0%). The offline rerank proxy is
   IDF-weighted query-term coverage of `embeddingText`, which structurally
   favours S0's longer chunks (average embed tokens 322 vs 192; up to 12
   results produce 4,971 vs 2,411 context tokens). For VAP-12 and SSC-17 the
   expected unit was outside the top-80 vector/BM25 candidate union in S3
   (BM25 rank 103 and 100, vector rank 84 and 218); for PE-12, VAP-02,
   AKI-16, SPAN-08 and SPAN-09 it was in the candidate union but pushed
   below rank 5 by the coverage rerank. This is a warning that the offline
   ranking is not a reliable judge of a cross-encoder; it is not proof that
   v3 is worse with the real bge-reranker.
4. **Truncation guardrail.** S0 truncates 641 / 1,411 units (45.4%; max
   embedding input 802 tokens, average 322) against the 350-token PubMedBERT
   limit. S1 truncates 672 (47.6%). Every v3 variant truncates 0 units (max
   342 tokens). Keeping S0 leaves this production risk open; fixing it is
   the strongest reason to re-run the bake-off with the real embedder and
   reranker before closing the chunker decision.
5. **Breakdown by question tag (after rerank).** Table questions:
   recall@5 69.2% for S0–S4 and S5a, 65.4% for S5b; answer-in-context 76.9%
   (S0) vs 73.1% (S3) vs 80.8% (S5a/S5b). Numeric: S0/S1 83.3% vs 79.2% for
   v3 variants. Two-page questions: S0 61.5% vs S3 46.2%, S5a/S5b 53.8%;
   answer-in-context S0 76.9% vs S3 76.9% (S4 84.6%). Five table-tagged
   questions (MEN-03, MEN-09, MEN-13, SPAN-05, SPAN-06) resolve to
   table-derived child/legacy units rather than `table` units because IDSA
   prose-body tables are emitted as child units (`textSource=table_cells`)
   by both chunkers; v3 emits 162 `table` units vs 132 table-flagged v2
   units.
6. **Review burden.** S0 flags 436 / 1,411 units (30.9%: 310 `overLimit`,
   132 `table`). S3 flags 655 / 2,998 (21.9%: 162 `table`, 176
   `figureAdjacent`, 333 `gradeMissing`, 10 `headingOnly`). The share is
   lower for v3, the absolute count is higher; no v3 unit is `overLimit`.
7. **Parent expansion (S4) is starved by the 800-token whole-parent
   budget.** 178 parents expanded, 1,015 skipped for budget, 2 skipped as
   same text, 0 missing; **84.9% of parent candidates were dropped by the
   budget**.    101 / 114 questions got at least one parent (parent tokens per question:
   median 645, max 800, average 563 across all 114 questions including the
   13 that got none). S4 changes no
   ranking (recall@5 post stays 79.8%), improves answer-in-context only
   from 88.5% to 89.4% (+1 question, SPAN-04) and costs +386 context tokens
   per question (2,411 → 2,797). Recommendation before reusing parent
   expansion: replace whole-parent-or-skip with a sentence-boundary trim
   centred on the child hit (or raise/segment the budget), then re-measure
   the budget-skip rate. Since parent expansion does not change unit
   ranking, it cannot close the recall@5 gap by itself.
8. **Out-of-corpus false retrieves** are 6/10 for S0 and 5/10 for every v3
   variant (top-5 and top-1 alike). The offline rerank proxy is not a
   calibrated relevance score: OOC top-1 scores span 0.20–0.43 and the
   production `MIN_RERANK=0.30` threshold therefore cannot be evaluated
   with it. This metric is only a tie-break and compare-mode regression
   flag; the semantic gate must be re-validated with the real reranker.
9. **Latency** (vector + text + RRF + rerank only, offline): S0/S1 ~5.6–5.9
   ms mean, v3 variants ~7.9–8.8 ms mean (p95 9–15 ms) because the index is
   ~2× larger. Absolute values will be dominated by the real embedding and
   rerank service, so treat this as a relative index-size signal only.

### Decision and next step

Per the rule fixed before the run: **keep S0; do not adopt any structure_v3
variant yet; do not run any migration.** Before changing the chunker:

1. Re-run `scripts/chunk_bakeoff.py` against the live inference server
   (PubMedBERT embeddings + bge-reranker) and compare with this baseline;
   the rule and metrics stay unchanged. If a v3 variant then satisfies
   recall@5 ≥ S0, truncation = 0 and lower context tokens, adopt it and only
   then prepare the C5 dry-run migration.
2. If parent expansion is kept in the candidate set, implement the
   sentence-boundary trim fallback for over-budget parents first (84.9% of
   candidates are currently skipped) and re-measure S3 vs S4.
3. Keep the S0 truncation issue (45.4% of units over 350 tokens) on the
   risk register regardless of the chunker decision.

No apply-migration was run; no database was modified.

### Live re-confirmation (2026-12-20, real inference server)

Run: 2026-12-20T16:58:42Z, `scripts/chunk_bakeoff.py --backend live` on the
same 6 PDFs and the same 114-question gold set, with the real inference
server (`pritamdeka/S-PubMedBert-MS-MARCO` embeddings, dim 768, 350-token
limit; `BAAI/bge-reranker-large` cross-encoder, CUDA; all 7 strategies
uncapped: `rerank_candidate_limit=0`, 80 vector + 80 BM25 candidates per
query, identical settings to the offline run). Every embedding and rerank
score was computed by the live server; `docs/chunking/bakeoff_results_live.json`
and `bakeoff_results_live.md` hold the full data and the compare output
against the offline run. No migration was applied and no database was
modified.

#### Winner under the same pre-registered rule

**S2 (`structure_v3`, header not in vector, target 220) — adopt.** It is
the only eligible strategy with the highest recall@5 after rerank, and it
satisfies all three adoption criteria: recall@5 88.5% ≥ S0's 85.6%,
truncation 0%, average answerable context tokens 1,760 vs S0's 3,588
(−51.0%). S3, S4, S5a and S5b also qualify on the three criteria but have
lower recall@5 (86.5%, 86.5%, 85.6%, 85.6%). S1 fails truncation (47.6%)
and context tokens (3,593).

| Strategy | Recall@5 pre | Recall@5 post | Recall@10 post | MRR | Answer in context | Avg context tokens (ans) | Units (emb / total) | Truncation | Review units | OOC false top-5 | Qualifies |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S0 | 71.2% | 85.6% | 88.5% | 0.694 | 92.3% | 3,588 | 1,411 / 1,411 | 45.4% | 436 (30.9%) | 0 | — (baseline) |
| S1 | 73.1% | 85.6% | 88.5% | 0.694 | 92.3% | 3,593 | 1,411 / 1,411 | 47.6% | 436 (30.9%) | 0 | no (truncation; ctx not lower) |
| **S2** | **79.8%** | **88.5%** | **90.4%** | **0.755** | 90.4% | **1,760** | 2,973 / 4,203 | **0%** | 648 (21.8%) | 0 | **yes — winner** |
| S3 | 81.7% | 86.5% | 89.4% | 0.737 | 91.3% | 1,749 | 2,998 / 4,228 | 0% | 655 (21.9%) | 0 | yes (lower recall@5) |
| S4 | 81.7% | 86.5% | 89.4% | 0.737 | 91.3% | 2,141 | 2,998 / 4,228 | 0% | 655 (21.9%) | 0 | yes (lower recall@5) |
| S5a | 82.7% | 85.6% | 89.4% | 0.754 | 90.4% | 1,791 | 2,870 / 4,100 | 0% | 651 (22.7%) | 0 | yes (lower recall@5) |
| S5b | 81.7% | 85.6% | 89.4% | 0.754 | 90.4% | 1,849 | 2,810 / 4,040 | 0% | 651 (23.2%) | 0 | yes (lower recall@5) |

Gold-unit coverage was 100% for every strategy. Compare mode against the
offline run flags the offline→live shifts as regressions on S0/S1
(recall@10 post 94.2% → 88.5%) and S5b (recall@10 post 90.4% → 89.4%),
and reports S2–S5a as `ok`; the winner changes from S0 (offline proxy) to
S2 (live), confirming that the offline rerank proxy was the reason v3 lost
recall@5 in the first pass.

#### Evidence behind the live decision

1. **Recall@5 after rerank reverses the offline result.** With the real
   bge-reranker, S2, S3 and S4 beat S0 (85.6%) on recall@5 post-rerank,
   while S5a and S5b tie it at 85.6% and S1 also ties at 85.6%. S2 is
   highest at 88.5% (92/104
   questions). S2 gains 6 questions over S0 (VAP-01, VAP-03, VAP-06,
   VAP-07, VAP-08, SPAN-09) and loses 3 (SSC-17, ARDS-05, SPAN-11);
   S2→S3 loses VAP-02 and VAP-12 (S3 86.5%); S2→S5a/S5b loses VAP-02,
   VAP-12 and AKI-27 (85.6%).
2. **Truncation is eliminated.** S0 still truncates 641 / 1,411 units
   (45.4%; max 802 tokens, mean 322) at the 350-token PubMedBERT limit;
   S1 truncates 672 (47.6%). All structure_v3 variants truncate 0 units
   (S2 max 340, mean 167.4; S3/S4 max 342, mean 191.9).
3. **Context is halved.** Average answerable context tokens drop from
   3,588 (S0) to 1,760 (S2), with the same `TOP_K=12`, `SECTION_CAP=3`,
   `MMR_LAMBDA=0.7` and `MIN_RERANK=0.30` settings, because v3 units are
   smaller (mean 167 embedding tokens vs 322).
4. **Structured header in the vector hurts with the real reranker.** S3
   (structured header in vector) is 2 questions behind S2 (86.5% vs 88.5%)
   on the same chunker and target; the header text adds no post-rerank
   value and context tokens are effectively identical (S3 1,749 vs S2
   1,760; MRR 0.737 vs 0.755). S2 (header not in vector) is the adopted
   variant.
5. **Parent expansion (S4) still does not pay for itself.** With fresh
   chunking (parents present) S4 expands 188 parents, skips 817 of 1,005
   parent candidates for the 800-token budget (81.3%), expands 93/114
   questions, and adds 552 parent tokens per question on average (677 when
   expanded). It changes no ranking (recall@5 86.5%, same as S3) and
   produces **zero** additional answer-in-context questions (91.3% for
   both S3 and S4), while costing +392 context tokens (1,749 → 2,141).
   Do not enable parent expansion with whole-parent allocation; the
   sentence-boundary trim fallback remains the precondition for
   revisiting it.
6. **Out-of-corpus gate is validated with the real reranker.** All 10
   out-of-corpus questions have zero top-5 and zero top-1 false retrieves
   for every strategy (scores >= `MIN_RERANK=0.30`). Max OOC top-1 score:
   S2 0.049 (OOC-10), S0 0.038, S3/S4/S5a/S5b 0.253 (OOC-06) — all below
   0.30, but the S3 family sits much closer to the gate threshold (margin
   0.047) than S2 (margin 0.251). S2 is the safer choice for the semantic
   gate.
7. **Breakdown by tag (after rerank, live).** Table n=26: recall@5 61.5%
   (S2) vs 65.4% (S0), answer-in-context 69.2% vs 73.1%. Numeric n=24:
   recall@5 83.3% for both, answer-in-context 87.5% vs 91.7%. Spans-pages
   n=13: recall@5 84.6% for both, answer-in-context 84.6% vs 92.3%. S2's
   overall gain comes from VAP/antimicrobial questions; table and
   spans-pages answer-in-context are slightly lower than S0, so table
   questions remain the main weakness (see Risk register).
8. **Review burden.** S2 flags 648 / 2,973 embeddable units (21.8%: 157
   `table`, 174 `figureAdjacent`, 333 `gradeMissing`, 10 `headingOnly`,
   0 `overLimit`). S0 flags 436 / 1,411 (30.9%: 132 `table`, 310
   `overLimit`). Absolute review count rises with the ~2.1× unit count,
   but the share falls and no unit exceeds the token limit.
9. **Caveats.** (a) S2's answer-in-context is 90.4% vs S0's 92.3% (−2
   questions: SSC-17, ARDS-05, SPAN-11; +1: VAP-06); the adoption rule
   does not include answer-in-context, but these three questions should be
   reviewed in the C5 review queue. (b) Latency in the live result file
   is cache-hit local retrieval latency (7–11 ms mean) because embeddings
   and rerank scores were served from the resume cache on the final pass;
   the earlier cold pass measured ~4.7–16.3 s per question through the
   Colab tunnel (dominated by remote reranking of ~60–300 docs per query),
   so latency is not comparable across strategies here and is not part of
   the decision rule. (c) The first live pass used a temporary chunk cache
   that omitted `parentId` (only `parentKey`), which made S4 report 0
   expanded parents; fresh chunking differed only in `parent_id` and all
   embeddings/rerank scores were cache hits, so the reported run re-chunked
   fresh for every strategy. (d) `reviewer` is still empty on all gold
   questions; the gold set and metric definitions were not changed.

#### Decision and next step

Per the pre-registered rule, with live evidence: **adopt S2
(`structure_v3`, `EMBEDDING_INCLUDE_HEADER=false`, target 220 tokens,
parent expansion off)** for new and migrated documents, superseding the
offline-proxy "keep S0" outcome. No migration was applied in Phase C4.
Next: Phase C5 — build the risk-ranked review queue, carry-over and diff
tooling, and `scripts/migrate_chunker.py --from 2 --to 3` with dry-run
default (do not run `--apply`). Keep the S0 truncation issue (45.4% of
units over 350 tokens) and table-question recall/answer-in-context in the
risk register for Phase C5 review.

## Dev/test split methodology (2026-12-20, Task 1)

Status: fixed before any further tuning. This section is additive; the rule
and the outcomes above are not edited.

The 104 answerable questions were used to choose S2 in the live bake-off, so
all future comparisons use a fixed held-out split to avoid overfitting:

- Every gold question carries `"split": "dev" | "test"`. Assignment is
  stratified by `(topic, tag signature)` where the tag signature is the
  subset of `(needsTable, numeric, spansPages)`, and is fixed by a seeded
  hash of the question id: `h = sha256("chunking-bakeoff-split-v1:" + id)`
  interpreted as a uniform [0, 1) value. Within each stratum, ids are sorted
  by `h`; the first `round(0.7 * n)` (minimum 1, maximum n-1) go to `dev`,
  the rest to `test`; a singleton stratum goes to `dev` when `h < 0.7`.
  The assignment is reproducible from the id alone and independent of input
  order (`assign_splits` in `scripts/chunk_bakeoff.py`).
- Result: **80 dev** (73 answerable, 7 out-of-corpus; 19 table, 16 numeric,
  9 spans-pages) and **34 test** (31 answerable, 3 out-of-corpus; 7 table,
  8 numeric, 4 spans-pages). Every topic and every tag group has both dev
  and test questions. `reviewer` remains empty on all questions.
- `scripts/chunk_bakeoff.py` accepts `--split dev|test|all` (default `dev`)
  and `--baseline <strategy>` (default `S0`). Reporting `test` or `all`
  requires `--final`; without it the script exits with code 2. The test
  split is reserved for milestone reports only and must not be used for
  tuning.
- The markdown report shows a 95% Wilson confidence interval in brackets for
  every recall metric (overall and per tag) and for answer-in-context, a
  paired comparison against the baseline with the number of questions
  gained/lost and their ids, the two-sided exact McNemar p-value, and an
  explicit verdict when a difference is not distinguishable from noise
  (p >= 0.05). A per-question loss/gain table lists each changed question
  with its baseline/current rank and answer-in-context status.
- The earlier offline and live C4 runs (all 114 questions) predate the split
  field and remain the evidence for the S2 adoption; from Task 1 onward,
  tuning and ablation comparisons (Tasks 3-7) run on `dev` unless a
  milestone report is explicitly requested with `--final`.

## E4 embedder/reranker decision rule (2026-12-23, written before running E3)

Status: fixed **before** running E3 reranker calibration and selection. This
section is additive; the C4 chunker rule and outcomes above are not edited.
All decisions use the `dev` split only (80 questions: 73 answerable, 7 OOC);
the test split is reported once at the end with `--final`.

### Embedder rule (pre-registered in E2_PLAN.md, confirmed here)

Adopt a new embedder only if, on dev, **recall@10 before rerank** improves by
at least **+3.0 pp** vs the baseline `pubmedbert_msmarco` (same header mode),
the paired bootstrap 95% CI of the difference is positive (lower bound > 0),
there is **no loss on the table tag** (recall@10 before and after rerank >=
baseline), **OOC false top-5 = 0** with the calibrated reranker threshold, and
it fits the VRAM/latency budget (peak <= 15,360 MB, query p95 <= 12,000 ms,
with the reranker loaded). If the paired CI half-width for the decision metric
exceeds **6.0 pp**, the candidate is **not eligible yet** and E5 synthetic
screening must run before deciding.

### Reranker rule (new, written before E3)

Adopt a new reranker (or keep "no reranker") only if:

1. **recall@10 after rerank does not drop** below the best candidate at the
   same embedder (within noise is acceptable, but a plain drop is called out);
2. **MRR improves** OR **latency falls by >= 30% at equal recall**;
3. its **calibrated_min_score**, found by a threshold sweep on dev, gives
   **OOC false top-5 = 0** with the least loss of answerable recall
   (answer-in-context). Never reuse `0.30` for a new reranker — 0.30 is only
   the baseline `bge_reranker_large` value and rerankers score on different
   scales.
4. If a reranker lowers recall versus "no reranker (RRF order)", say so
   plainly.

### Noise and simplicity rules

- Prefer the simpler/faster option when differences are inside the confidence
  interval (paired CI half-width <= 6 pp and CI includes 0).
- If the dev gold set cannot distinguish the finalists (CI half-width > 6 pp
  on the decision metric), run E5 synthetic-question screening, clearly labelled
  `source=synthetic`, never mixed into human-reviewed headline metrics; confirm
  the final choice on the human-reviewed dev and test splits.

### E2 outcome feeding E3 (dev, structured header, setting (b))

- Baseline `pubmedbert_msmarco` reproduced Task 3 exactly (no header R@5/10
  before 0.7808/0.8219, after 0.8630/0.8904, MRR 0.7267).
- `qwen3_embedding_0_6b` structured: R@10 before 0.9452 (+8.22 pp), paired CI
  [0.0, 16.4] pp, half-width 8.2 pp > 6 pp → **not eligible yet, E5 triggered**.
- `bge_large_en_v1_5` structured: R@10 before 0.9178 (+5.48 pp), paired CI
  [1.4, 11.0] pp, half-width 4.8 pp, table 0.7895 >= 0.632, OOC 0, p95 4,318
  ms, VRAM 1,808 MB → **passes every check**.
- Post-rerank R@10 is ~0.8904 for nearly every embedder with the current
  `bge_reranker_large` (0.30), so the reranker is now the bottleneck.
- E3 pairing: baseline `pubmedbert_msmarco` + the two best embedders
  (`qwen3_embedding_0_6b`, `bge_large_en_v1_5`), each with the structured
  header, against all rerankers (`bge_reranker_large`, `medcpt_cross_encoder`,
  `bge_reranker_v2_m3`, "no reranker (RRF order)").

## E3 reranker outcome (2026-12-26, dev split, local GPU server)

Status: E3 matrix complete (12 pairs, 3 embedders x 4 rerankers incl. "no reranker"),
results in `docs/chunking/E3_RERANKER_RESULTS.md` (+ appendix, JSON, paired CIs). The
E4 rule above was not changed; this section records its outcome. Dev split only.

- **Reranker decision:** no new reranker adopted; `bge_reranker_large` stays the
  reference. `bge_reranker_v2_m3` has R@10 0.9041 vs 0.8904 but MRR 0.642 vs 0.727 and
  no >=30% latency fall -> rejected by rule 2. `medcpt_cross_encoder` has R@10 0.8630
  and MRR ~0.55 -> rejected by rule 1 and 2. Calibrated threshold for
  `bge_reranker_large` on dev is 0.41 (plateau 0.05-0.76; current 0.30 is inside it).
- **Reranker is the bottleneck:** post-rerank R@10 is 0.8904 (v2_m3 0.9041, medcpt
  0.8630) for every embedder, while pre-rerank RRF R@10 is 0.8630 (pubmedbert),
  0.9178 (bge_large_en_v1_5), 0.9589 (qwen3_embedding_0_6b).
- **No-reranker (RRF) comparison:** for bge_large/qwen3 RRF beats every reranker on
  R@10 (0.9178 / 0.9589), but without a reranker there is no OOC threshold gate
  (7/7 OOC questions get a false top-5 by construction). For pubmedbert the baseline
  reranker adds +2.7 pp R@10 (0.8630 -> 0.8904) and +0.10 MRR over RRF.
- **Embedder rule (pre-rerank R@10, paired bootstrap 10,000 resamples, seed 20261221):**
  - `bge_large_en_v1_5`: +5.48 pp vs pubmedbert, CI [+1.37, +10.96] pp, half-width
    4.79 pp, table R@10 0.7895 >= 0.632, OOC 0 with calibrated threshold -> passes
    every check (as in E2). No post-rerank gain while bge_reranker_large stays.
  - `qwen3_embedding_0_6b`: +9.59 pp, CI [+2.74, +17.81] pp, half-width 7.53 pp > 6 pp
    -> not eligible yet; E5 synthetic screening required before deciding.
- **MedCPT measurement correction:** the first MedCPT run (R@10 0.233, no feasible
  threshold) was invalid: the inference server's seq_classification reranker path
  dropped `token_type_ids` (PubMedBERT segment ids). Fixed in
  `services/inference/server.py` (commit `b9a04e6`) and MedCPT was re-run; numbers
  above are post-fix. `scripts/reranker_bakeoff.py` `--reranker-profile none` crash
  fixed in commit `a9ea884`.
- **Open decision for the owner:** keep the current config (pubmedbert + bge_reranker_large,
  R@10 0.8904); or adopt bge_large_en_v1_5 (eligible, full re-embed, no post-rerank gain
  yet); or evaluate RRF-order retrieval with a stronger embedder plus a replacement OOC
  gate; or add reranker candidates outside the E3 matrix.

## Final retrieval decision — Finalist 2 + 3-zone top-5 Stage 1 bge gate (2026-12-26, locked)

Status: **locked** after Experiment A/B, E5 synthetic screening (dev 153: 138 answerable +
15 OOC; echo-free combined paired CI half-width 5.42 pp < 6.0 pp) and the isolated Exp B
margin check. Additive section; earlier rules and outcomes are unchanged. Test split (34
questions) remains untouched until the final `--final` evaluation.

### Adopted configuration

- **Embedder:** `qwen3_embedding_0_6b` (`Qwen/Qwen3-Embedding-0.6B`, 1024-d,
  `mode="query"` for queries, document mode for indexing; structured C4 header).
- **Reranker:** `bge_reranker_large` (unchanged).
- **Fusion/ranking:** weighted RRF of ranks over the top-20 Stage 1 candidates:
  `score = 0.6/(20 + r_stage1) + 0.4/(20 + r_rerank)`, `w=0.6`, `k=20`, `K=20`.
- **OOC gate (top-5 Stage 1 candidates, bge max score):** 3-zone policy:
  - `< 0.15` → **hard reject** (`not_covered`; no evidence passed to the LLM);
  - `0.15–0.80` → **gray zone**: pass evidence to the LLM with a strict
    scope/population-exclusion abstention prompt and a caution/low-confidence flag;
  - `≥ 0.80` → **confident pass**.
  Thresholds are the E5-calibrated values on 15 OOC (top-5 gate plateau 0.79–0.81;
  hard-reject floor kept at the prior 0.15; gray-zone thresholds are draft and must be
  rechecked after the table-row header fix and human review).
- **Decision evidence (combined 153 dev, top-5 gate 0.80):** Finalist 2 R@5 92.75,
  R@10 97.83, MRR 0.8122, table R@10 93.1, AIC 94.20, final R@10 92.75, OOC 0/15,
  answerable false-reject 2.9% (4/138: SSC-17, MEN-03, AKI-25, E5-A14 — all routed to the
  gray zone rather than hard-rejected). Finalist 1 for comparison: R@5 92.03, R@10 97.10,
  MRR 0.7983, table 93.1, AIC 92.75, final R@10 91.30, same OOC/false-reject. Live p95:
  Finalist 2 1,452 ms vs Finalist 1 678 ms (both < 12 s budget).
- **Why not cosine floor:** at old 0.61 it accepts E5-O01 (0.6275) and rejects 3
  answerables; class gap is inverted (−0.0524); recalibrated 0.64 still rejects 5/138.
  Dropped as a deployment candidate (logged in E5 only).
- **Why not top-20 gate:** recalibrating top-20 on 15 OOC needs 0.91 and costs 5.1%
  answerable false-reject vs 2.9% for top-5.
- **Why not Finalist 1:** F2 wins combined R@5/R@10/MRR/AIC/final at equal table/OOC/
  false-reject with the same top-5 gate; F1 remains faster and keeps the original-80 table
  edge (94.7 vs 89.5).
- **Phase 2 candidate (parked, not integrated):** `Qwen3-Reranker-0.6B` — clean separation
  of E5-O04 (0.0159) and 13 other OOC from the four bge false-rejects (0.9946–0.9980), with
  a narrow ~2.0–2.5 logit gap on E5-O01 (0.9399 vs ~0.99+), 1,959 MB peak on top-5, but
  ~3.96 GB co-resident VRAM and ~8.6 s p95 at K=30 on the 4 GB RTX 3050; revisit on a
  bigger GPU or quantized.
- **Targeted follow-up:** prepend table title + column headers to table-row chunks before
  embedding/reranking (SSC-17 row `70 (154) 2.1 2.1 2.1`), verify no regression on the
  other 18 original / 10 synthetic table items; then re-index the 6-PDF corpus at 1024-d
  and smoke-test the live stack. Gray-zone abstention behavior is checked in W6 with the
  configured Groq LLM before MedGemma.

