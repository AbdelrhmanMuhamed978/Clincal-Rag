# Chunking bake-off results (Phase C4)

Generated: 2026-12-20T16:58:42.926119+00:00
Backend: colab-live — PubMedBERT embeddings + bge-reranker via the Colab inference server (embedding=pritamdeka/S-PubMedBert-MS-MARCO, reranker=BAAI/bge-reranker-large)
Embedding tokenizer: pritamdeka/S-PubMedBert-MS-MARCO (max_seq_length=350, estimated=False)
Corpus: 6 documents, 690 pages
Gold set: 104 answerable, 10 out-of-corpus (table=26, numeric=24, spans_pages=13)

## Strategies

| Id | Chunker | Target tokens | Header content | Header in vector | Parent expansion | Label |
|---|---|---|---|---|---|---|
| S0 | page_bounded_v2 | 220 | basic | no | no | page_bounded_v2, header not in vector (baseline) |
| S1 | page_bounded_v2 | 220 | basic | yes | no | page_bounded_v2 + basic header in vector |
| S2 | structure_v3 | 220 | basic | no | no | structure_v3, header not in vector |
| S3 | structure_v3 | 220 | structured | yes | no | structure_v3 + structured header in vector |
| S4 | structure_v3 | 220 | structured | yes | yes | S3 + parent expansion for drafter context |
| S5a | structure_v3 | 150 | structured | yes | no | S3 with CHUNK_TARGET_TOKENS=150 |
| S5b | structure_v3 | 300 | structured | yes | no | S3 with CHUNK_TARGET_TOKENS=300 |

## Main metrics

| Strategy | Recall@5 pre | Recall@5 post | Recall@10 pre | Recall@10 post | MRR | Answer in context | Avg context tokens (ans / ooc / all) | Latency mean / p50 / p95 ms | Units (embeddable / total) | Truncation | Review units | OOC false top-5 | OOC false top-1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S0 | 71.2% | 85.6% | 84.6% | 88.5% | 0.694 | 92.3% | 3,587.6 / 0.0 / 3,272.9 | 10.73 / 8.97 / 24.77 | 1,411 / 1,411 | 45.43% | 436 (30.9%) | 0 | 0 |
| S1 | 73.1% | 85.6% | 77.9% | 88.5% | 0.694 | 92.3% | 3,592.7 / 0.0 / 3,277.6 | 6.90 / 6.13 / 18.86 | 1,411 / 1,411 | 47.63% | 436 (30.9%) | 0 | 0 |
| S2 | 79.8% | 88.5% | 84.6% | 90.4% | 0.755 | 90.4% | 1,759.8 / 0.0 / 1,605.4 | 11.19 / 10.59 / 25.69 | 2,973 / 4,203 | 0.00% | 648 (21.8%) | 0 | 0 |
| S3 | 81.7% | 86.5% | 86.5% | 89.4% | 0.737 | 91.3% | 1,748.9 / 0.0 / 1,595.5 | 9.23 / 9.42 / 14.80 | 2,998 / 4,228 | 0.00% | 655 (21.9%) | 0 | 0 |
| S4 | 81.7% | 86.5% | 86.5% | 89.4% | 0.737 | 91.3% | 2,140.8 / 0.0 / 1,953.1 | 7.49 / 7.67 / 12.34 | 2,998 / 4,228 | 0.00% | 655 (21.9%) | 0 | 0 |
| S5a | 82.7% | 85.6% | 86.5% | 89.4% | 0.754 | 90.4% | 1,790.5 / 0.0 / 1,633.4 | 8.00 / 7.91 / 12.71 | 2,870 / 4,100 | 0.00% | 651 (22.7%) | 0 | 0 |
| S5b | 81.7% | 85.6% | 86.5% | 89.4% | 0.754 | 90.4% | 1,848.6 / 0.0 / 1,686.4 | 7.72 / 8.03 / 12.76 | 2,810 / 4,040 | 0.00% | 651 (23.2%) | 0 | 0 |

## Breakdown by question tag (after rerank)

| Strategy | Table n / Recall@5 / in context | Numeric n / Recall@5 / in context | Spans pages n / Recall@5 / in context | Gold units present in index |
|---|---|---|---|---|
| S0 | 26 / 65.4% / 73.1% | 24 / 83.3% / 91.7% | 13 / 84.6% / 92.3% | 100.0% |
| S1 | 26 / 65.4% / 73.1% | 24 / 83.3% / 91.7% | 13 / 84.6% / 92.3% | 100.0% |
| S2 | 26 / 61.5% / 69.2% | 24 / 83.3% / 87.5% | 13 / 84.6% / 84.6% | 100.0% |
| S3 | 26 / 61.5% / 69.2% | 24 / 83.3% / 87.5% | 13 / 84.6% / 92.3% | 100.0% |
| S4 | 26 / 61.5% / 69.2% | 24 / 83.3% / 87.5% | 13 / 84.6% / 92.3% | 100.0% |
| S5a | 26 / 57.7% / 69.2% | 24 / 83.3% / 87.5% | 13 / 84.6% / 92.3% | 100.0% |
| S5b | 26 / 57.7% / 69.2% | 24 / 83.3% / 87.5% | 13 / 84.6% / 92.3% | 100.0% |

## Units needing review

| Strategy | Embeddable units | Review units | Table | overLimit | figureAdjacent | headingUncertain | gradeMissing | headingOnly | Merged units |
|---|---|---|---|---|---|---|---|---|---|
| S0 | 1,411 | 436 | 132 | 310 | 0 | 0 | 0 | 0 | 0 |
| S1 | 1,411 | 436 | 132 | 310 | 0 | 0 | 0 | 0 | 0 |
| S2 | 2,973 | 648 | 157 | 0 | 174 | 0 | 333 | 10 | 0 |
| S3 | 2,998 | 655 | 162 | 0 | 176 | 0 | 333 | 10 | 0 |
| S4 | 2,998 | 655 | 162 | 0 | 176 | 0 | 333 | 10 | 0 |
| S5a | 2,870 | 651 | 162 | 0 | 172 | 0 | 333 | 10 | 0 |
| S5b | 2,810 | 651 | 162 | 0 | 172 | 0 | 333 | 10 | 0 |

## Parent expansion (S4)

| Strategy | Enabled | Budget | Expanded | Skipped missing | Skipped budget | Skipped same text | Avg parent tokens/question | Avg when expanded | Budget skips % of parent candidates |
|---|---|---|---|---|---|---|---|---|---|
| S4 | yes | 800 | 188 | 0 | 817 | 0 | 551.98 | 676.62 | 81.3% |

## Decision (rule fixed in docs/chunking/DECISION.md)

**Winner: S2** — Highest recall@5 after rerank among strategies with recall@5>=S0, truncation=0 and lower avg context tokens; tie-breaks: lower context tokens, higher recall@10, fewer out-of-corpus false retrieves, fewer review units.

| Strategy | Qualifies | Reasons |
|---|---|---|
| S0 | no | baseline strategy (kept if no other qualifies) |
| S1 | no | embedding truncation rate above 0; avg context tokens not lower than S0 |
| S2 | yes | - |
| S3 | yes | - |
| S4 | yes | - |
| S5a | yes | - |
| S5b | yes | - |

## Compare vs previous run

Previous generated: 2026-12-20T12:03:01.037675+00:00; current: 2026-12-20T16:58:42.926119+00:00
Winner: S0 -> S2 (changed: yes)

| Strategy | Recall@5 post prev -> now | Regressions vs S0 | Regressions vs previous | Status |
|---|---|---|---|---|
| S0 | 84.6% -> 85.6% | - | recall_at_10_after_rerank_lower | regression |
| S1 | 84.6% -> 85.6% | embedding_truncation_above_0, avg_context_tokens_higher_than_S0 | recall_at_10_after_rerank_lower, answer_in_context_pct_lower | regression |
| S2 | 82.7% -> 88.5% | - | - | ok |
| S3 | 79.8% -> 86.5% | - | - | ok |
| S4 | 79.8% -> 86.5% | - | - | ok |
| S5a | 80.8% -> 85.6% | - | - | ok |
| S5b | 81.7% -> 85.6% | - | recall_at_10_after_rerank_lower | regression |

## Notes

- Live Colab inference backend (PubMedBERT embeddings + bge-reranker) was used for every strategy.
- No database writes and no migration were performed.
- Fresh chunking emits no unitType=merged units; section_cap keys on (document, section) and the parent budget is shared per problem, so review-merged chunks cannot bypass either cap.
