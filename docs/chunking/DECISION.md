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
