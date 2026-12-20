# Chunking bake-off results (Phase C4)

Generated: 2026-12-20T12:03:01.037675+00:00
Backend: offline-proxy — hashed bag-of-words cosine (512d) + BM25(k1=1.2,b=0.75) over text+section + IDF-weighted query-term coverage rerank on embeddingText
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
| S0 | 68.3% | 84.6% | 81.7% | 94.2% | 0.614 | 92.3% | 4,971.3 / 771.8 / 4,603.0 | 5.89 / 5.29 / 9.32 | 1,411 / 1,411 | 45.43% | 436 (30.9%) | 6 | 6 |
| S1 | 72.1% | 84.6% | 83.7% | 94.2% | 0.613 | 93.3% | 4,973.0 / 771.8 / 4,604.5 | 5.59 / 5.51 / 9.01 | 1,411 / 1,411 | 47.63% | 436 (30.9%) | 6 | 6 |
| S2 | 74.0% | 82.7% | 81.7% | 90.4% | 0.608 | 87.5% | 2,443.2 / 226.2 / 2,248.7 | 8.82 / 7.66 / 13.34 | 2,973 / 4,203 | 0.00% | 648 (21.8%) | 5 | 5 |
| S3 | 75.0% | 79.8% | 83.7% | 88.5% | 0.619 | 88.5% | 2,410.5 / 284.4 / 2,224.0 | 8.44 / 8.22 / 15.34 | 2,998 / 4,228 | 0.00% | 655 (21.9%) | 5 | 5 |
| S4 | 75.0% | 79.8% | 83.7% | 88.5% | 0.619 | 89.4% | 2,796.5 / 372.6 / 2,583.9 | 7.89 / 7.95 / 13.67 | 2,998 / 4,228 | 0.00% | 655 (21.9%) | 5 | 5 |
| S5a | 76.0% | 80.8% | 83.7% | 89.4% | 0.614 | 87.5% | 2,514.9 / 266.1 / 2,317.7 | 8.28 / 8.09 / 14.16 | 2,870 / 4,100 | 0.00% | 651 (22.7%) | 5 | 5 |
| S5b | 74.0% | 81.7% | 83.7% | 90.4% | 0.615 | 88.5% | 2,572.7 / 244.8 / 2,368.5 | 8.23 / 8.31 / 14.22 | 2,810 / 4,040 | 0.00% | 651 (23.2%) | 5 | 5 |

## Breakdown by question tag (after rerank)

| Strategy | Table n / Recall@5 / in context | Numeric n / Recall@5 / in context | Spans pages n / Recall@5 / in context | Gold units present in index |
|---|---|---|---|---|
| S0 | 26 / 69.2% / 76.9% | 24 / 83.3% / 83.3% | 13 / 61.5% / 76.9% | 100.0% |
| S1 | 26 / 69.2% / 76.9% | 24 / 83.3% / 83.3% | 13 / 61.5% / 84.6% | 100.0% |
| S2 | 26 / 69.2% / 69.2% | 24 / 79.2% / 79.2% | 13 / 53.8% / 61.5% | 100.0% |
| S3 | 26 / 69.2% / 73.1% | 24 / 79.2% / 79.2% | 13 / 46.2% / 76.9% | 100.0% |
| S4 | 26 / 69.2% / 73.1% | 24 / 79.2% / 79.2% | 13 / 46.2% / 84.6% | 100.0% |
| S5a | 26 / 69.2% / 80.8% | 24 / 79.2% / 75.0% | 13 / 53.8% / 69.2% | 100.0% |
| S5b | 26 / 65.4% / 80.8% | 24 / 79.2% / 75.0% | 13 / 53.8% / 69.2% | 100.0% |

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
| S4 | yes | 800 | 178 | 0 | 1015 | 2 | 563.39 | 635.90 | 84.9% |

## Decision (rule fixed in docs/chunking/DECISION.md)

**Winner: S0** — No strategy satisfied recall@5>=S0, truncation=0 and lower context tokens; keep S0.

| Strategy | Qualifies | Reasons |
|---|---|---|
| S0 | no | baseline strategy (kept if no other qualifies) |
| S1 | no | embedding truncation rate above 0; avg context tokens not lower than S0 |
| S2 | no | recall@5 after rerank lower than S0 |
| S3 | no | recall@5 after rerank lower than S0 |
| S4 | no | recall@5 after rerank lower than S0 |
| S5a | no | recall@5 after rerank lower than S0 |
| S5b | no | recall@5 after rerank lower than S0 |

## Notes

- Offline deterministic backend screens all strategies under the same scorer; re-confirm the winner with the real PubMedBERT / bge-reranker inference server before any migration.
- No database writes and no migration were performed.
- Fresh chunking emits no unitType=merged units; section_cap keys on (document, section) and the parent budget is shared per problem, so review-merged chunks cannot bypass either cap.
