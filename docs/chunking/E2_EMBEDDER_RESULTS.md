# E2 Embedder bake-off — dev split

- Generated: 2026-12-22T20:36:31.216822+00:00
- Split: dev (final=False) — 80 questions (73 answerable, 7 out-of-corpus; tags: 19 table, 16 numeric, 9 spans pages)
- Corpus: 2396 units (structure_v3|target=220|header=basic|max=500; non-evidence policy exclude, 577 filtered)
- Bootstrap: 10000 resamples, seed 20261221, 95% percentile CIs over questions
- Live Colab inference only; offline proxy not used (proxy, not for decisions). No test split, no database writes.

## Headline metrics

| Embedder | Header | Reranker | R@5 pre | R@10 pre | R@20 pre | R@50 pre | MRR pre | R@5 post | R@10 post | MRR post | AIC % | p95 ms | VRAM MB | dim | vec B | emb ms/1k |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen3_embedding_0_6b | structured | bge_reranker_large | 89.0 | 94.5 | 95.9 | 98.6 | 0.7135 | 86.3 | 89.0 | 0.7267 | 89.0 | 10279.8 | 3444.7 | 1024 | 4096 | 228705.9 |
| qwen3_embedding_0_6b | structured | none | 89.0 | 94.5 | 95.9 | 98.6 | 0.7135 | — | — | — | 94.5 | 16.2 | 3444.7 | 1024 | 4096 | 228705.9 |
| bge_large_en_v1_5 | structured | bge_reranker_large | 83.6 | 91.8 | 91.8 | 97.3 | 0.6963 | 86.3 | 89.0 | 0.7267 | 89.0 | 4317.5 | 1808.4 | 1024 | 4096 | 184693.6 |
| bge_large_en_v1_5 | structured | none | 83.6 | 91.8 | 91.8 | 97.3 | 0.6963 | — | — | — | 91.8 | 1084.9 | 1910.1 | 1024 | 4096 | 184693.6 |
| bmretriever_410m | structured | bge_reranker_large | 87.7 | 90.4 | 94.5 | 98.6 | 0.6642 | 86.3 | 89.0 | 0.7269 | 89.0 | 5194.6 | 1843.6 | 1024 | 4096 | 197305.8 |
| qwen3_embedding_0_6b | none | bge_reranker_large | 83.6 | 90.4 | 93.2 | 95.9 | 0.6604 | 86.3 | 89.0 | 0.7256 | 89.0 | 6513.2 | 3417.2 | 1024 | 4096 | 201997.5 |
| qwen3_embedding_0_6b | none | none | 83.6 | 90.4 | 93.2 | 95.9 | 0.6604 | — | — | — | 91.8 | 15.5 | 3417.2 | 1024 | 4096 | 201997.5 |
| bmretriever_410m | structured | none | 87.7 | 90.4 | 94.5 | 98.6 | 0.6642 | — | — | — | 91.8 | 929.0 | 2719.9 | 1024 | 4096 | 197305.8 |
| medembed_large_v0_1 | structured | bge_reranker_large | 80.8 | 89.0 | 90.4 | 98.6 | 0.6783 | 86.3 | 89.0 | 0.7267 | 89.0 | 4691.8 | 1808.4 | 1024 | 4096 | 256908.0 |
| bge_large_en_v1_5 | none | bge_reranker_large | 78.1 | 89.0 | 91.8 | 94.5 | 0.6211 | 86.3 | 89.0 | 0.7256 | 89.0 | 6032.4 | 1808.4 | 1024 | 4096 | 214900.5 |
| bge_large_en_v1_5 | none | none | 78.1 | 89.0 | 91.8 | 94.5 | 0.6211 | — | — | — | 89.0 | 851.5 | 1902.8 | 1024 | 4096 | 214900.5 |
| medembed_large_v0_1 | structured | none | 80.8 | 89.0 | 90.4 | 98.6 | 0.6783 | — | — | — | 90.4 | 2303.3 | 1910.1 | 1024 | 4096 | 256908.0 |
| bmretriever_410m | none | bge_reranker_large | 83.6 | 87.7 | 94.5 | 95.9 | 0.6342 | 86.3 | 89.0 | 0.7269 | 89.0 | 6709.1 | 1843.6 | 1024 | 4096 | 194409.1 |
| medembed_large_v0_1 | none | bge_reranker_large | 80.8 | 87.7 | 93.2 | 94.5 | 0.6469 | 86.3 | 89.0 | 0.7257 | 89.0 | 9696.7 | 1808.4 | 1024 | 4096 | 186032.3 |
| bge_m3 | structured | bge_reranker_large | 83.6 | 87.7 | 89.0 | 98.6 | 0.6807 | 86.3 | 87.7 | 0.7266 | 89.0 | 35.1 | 0.0 | 1024 | 4096 | n/a |
| bge_m3 | structured | none | 83.6 | 87.7 | 89.0 | 98.6 | 0.6807 | — | — | — | 91.8 | 17.6 | 0.0 | 1024 | 4096 | n/a |
| bmretriever_410m | none | none | 83.6 | 87.7 | 94.5 | 95.9 | 0.6342 | — | — | — | 89.0 | 1479.6 | 2727.0 | 1024 | 4096 | 194409.1 |
| medembed_large_v0_1 | none | none | 80.8 | 87.7 | 93.2 | 94.5 | 0.6469 | — | — | — | 89.0 | 1891.7 | 1902.8 | 1024 | 4096 | 186032.3 |
| pubmedbert_msmarco | structured | bge_reranker_large | 78.1 | 86.3 | 90.4 | 97.3 | 0.6261 | 86.3 | 89.0 | 0.7266 | 89.0 | 8037.3 | 1383.5 | 768 | 3072 | 137981.0 |
| bge_m3 | none | bge_reranker_large | 78.1 | 86.3 | 90.4 | 94.5 | 0.6388 | 86.3 | 87.7 | 0.7257 | 89.0 | 5816.1 | 2251.8 | 1024 | 4096 | n/a |
| bge_m3 | none | none | 78.1 | 86.3 | 90.4 | 94.5 | 0.6388 | — | — | — | 87.7 | 18.0 | 2251.8 | 1024 | 4096 | n/a |
| pubmedbert_msmarco | structured | none | 78.1 | 86.3 | 90.4 | 97.3 | 0.6261 | — | — | — | 89.0 | 1095.2 | 1393.4 | 768 | 3072 | 137981.0 |
| pubmedbert_msmarco | none | bge_reranker_large | 78.1 | 82.2 | 87.7 | 97.3 | 0.6258 | 86.3 | 89.0 | 0.7267 | 89.0 | 3890.8 | 1383.8 | 768 | 3072 | 137196.1 |
| pubmedbert_msmarco | none | none | 78.1 | 82.2 | 87.7 | 97.3 | 0.6258 | — | — | — | 83.6 | 965.5 | 1391.6 | 768 | 3072 | 137196.1 |
| medcpt | structured | bge_reranker_large | 65.8 | 78.1 | 82.2 | 86.3 | 0.5336 | 86.3 | 89.0 | 0.7269 | 89.0 | 6015.5 | 1383.5 | 768 | 3072 | 152144.3 |
| medcpt | structured | none | 65.8 | 78.1 | 82.2 | 86.3 | 0.5336 | — | — | — | 80.8 | 1809.0 | 1397.6 | 768 | 3072 | 152144.3 |
| medcpt | none | bge_reranker_large | 68.5 | 76.7 | 82.2 | 82.2 | 0.4803 | 86.3 | 89.0 | 0.7269 | 89.0 | 9818.0 | 1383.5 | 768 | 3072 | 141146.0 |
| medcpt | none | none | 68.5 | 76.7 | 82.2 | 82.2 | 0.4803 | — | — | — | 76.7 | 1820.3 | 1389.9 | 768 | 3072 | 141146.0 |

AIC = answer-in-context (expected snippet in the assembled drafter context); setting (a) uses the top-12 RRF units, setting (b) uses the post-rerank, thresholded top-12.

## 95% bootstrap CIs

| Embedder | Header | Reranker | R@10 pre (CI) | MRR pre (CI) | R@10 post (CI) | MRR post (CI) | AIC (CI) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qwen3_embedding_0_6b | structured | bge_reranker_large | 94.5 [89.0, 98.6] | 71.4 [62.9, 79.3] | 89.0 [82.2, 95.9] | 72.7 [64.2, 80.7] | 89.0 [82.2, 95.9] |
| qwen3_embedding_0_6b | structured | none | 94.5 [89.0, 98.6] | 71.4 [62.9, 79.3] | — | — | 94.5 [89.0, 98.6] |
| bge_large_en_v1_5 | structured | bge_reranker_large | 91.8 [84.9, 97.3] | 69.6 [60.9, 78.0] | 89.0 [82.2, 95.9] | 72.7 [64.2, 80.7] | 89.0 [82.2, 95.9] |
| bge_large_en_v1_5 | structured | none | 91.8 [84.9, 97.3] | 69.6 [60.9, 78.0] | — | — | 91.8 [84.9, 97.3] |
| bmretriever_410m | structured | bge_reranker_large | 90.4 [83.6, 97.3] | 66.4 [57.9, 74.7] | 89.0 [82.2, 95.9] | 72.7 [64.2, 80.7] | 89.0 [82.2, 95.9] |
| qwen3_embedding_0_6b | none | bge_reranker_large | 90.4 [83.6, 97.3] | 66.0 [57.2, 74.6] | 89.0 [82.2, 95.9] | 72.6 [64.1, 80.7] | 89.0 [82.2, 95.9] |
| qwen3_embedding_0_6b | none | none | 90.4 [83.6, 97.3] | 66.0 [57.2, 74.6] | — | — | 91.8 [84.9, 97.3] |
| bmretriever_410m | structured | none | 90.4 [83.6, 97.3] | 66.4 [57.9, 74.7] | — | — | 91.8 [84.9, 97.3] |
| medembed_large_v0_1 | structured | bge_reranker_large | 89.0 [80.8, 95.9] | 67.8 [58.6, 76.6] | 89.0 [82.2, 95.9] | 72.7 [64.2, 80.7] | 89.0 [82.2, 95.9] |
| bge_large_en_v1_5 | none | bge_reranker_large | 89.0 [80.8, 95.9] | 62.1 [53.1, 71.1] | 89.0 [82.2, 95.9] | 72.6 [64.1, 80.7] | 89.0 [82.2, 95.9] |
| bge_large_en_v1_5 | none | none | 89.0 [80.8, 95.9] | 62.1 [53.1, 71.1] | — | — | 89.0 [80.8, 95.9] |
| medembed_large_v0_1 | structured | none | 89.0 [80.8, 95.9] | 67.8 [58.6, 76.6] | — | — | 90.4 [83.6, 95.9] |
| bmretriever_410m | none | bge_reranker_large | 87.7 [79.5, 94.5] | 63.4 [54.8, 72.1] | 89.0 [82.2, 95.9] | 72.7 [64.2, 80.7] | 89.0 [82.2, 95.9] |
| medembed_large_v0_1 | none | bge_reranker_large | 87.7 [79.5, 94.5] | 64.7 [55.7, 73.6] | 89.0 [82.2, 95.9] | 72.6 [64.1, 80.7] | 89.0 [82.2, 95.9] |
| bge_m3 | structured | bge_reranker_large | 87.7 [79.5, 94.5] | 68.1 [59.1, 76.6] | 87.7 [79.5, 94.5] | 72.7 [64.2, 80.7] | 89.0 [82.2, 95.9] |
| bge_m3 | structured | none | 87.7 [79.5, 94.5] | 68.1 [59.1, 76.6] | — | — | 91.8 [84.9, 97.3] |
| bmretriever_410m | none | none | 87.7 [79.5, 94.5] | 63.4 [54.8, 72.1] | — | — | 89.0 [82.2, 95.9] |
| medembed_large_v0_1 | none | none | 87.7 [79.5, 94.5] | 64.7 [55.7, 73.6] | — | — | 89.0 [80.8, 95.9] |
| pubmedbert_msmarco | structured | bge_reranker_large | 86.3 [78.1, 93.2] | 62.6 [53.5, 71.6] | 89.0 [82.2, 95.9] | 72.7 [64.2, 80.7] | 89.0 [82.2, 95.9] |
| bge_m3 | none | bge_reranker_large | 86.3 [78.1, 93.2] | 63.9 [54.5, 72.9] | 87.7 [79.5, 94.5] | 72.6 [64.1, 80.7] | 89.0 [82.2, 95.9] |
| bge_m3 | none | none | 86.3 [78.1, 93.2] | 63.9 [54.5, 72.9] | — | — | 87.7 [79.5, 94.5] |
| pubmedbert_msmarco | structured | none | 86.3 [78.1, 93.2] | 62.6 [53.5, 71.6] | — | — | 89.0 [82.2, 95.9] |
| pubmedbert_msmarco | none | bge_reranker_large | 82.2 [72.6, 90.4] | 62.6 [53.1, 71.6] | 89.0 [82.2, 95.9] | 72.7 [64.2, 80.7] | 89.0 [82.2, 95.9] |
| pubmedbert_msmarco | none | none | 82.2 [72.6, 90.4] | 62.6 [53.1, 71.6] | — | — | 83.6 [75.3, 91.8] |
| medcpt | structured | bge_reranker_large | 78.1 [68.5, 87.7] | 53.4 [43.9, 62.7] | 89.0 [82.2, 95.9] | 72.7 [64.2, 80.7] | 89.0 [82.2, 95.9] |
| medcpt | structured | none | 78.1 [68.5, 87.7] | 53.4 [43.9, 62.7] | — | — | 80.8 [71.2, 89.0] |
| medcpt | none | bge_reranker_large | 76.7 [67.1, 86.3] | 48.0 [38.9, 57.0] | 89.0 [82.2, 95.9] | 72.7 [64.2, 80.7] | 89.0 [82.2, 95.9] |
| medcpt | none | none | 76.7 [67.1, 86.3] | 48.0 [38.9, 57.0] | — | — | 76.7 [67.1, 86.3] |

## Tag breakdown (recall@10 before / after rerank)

| Embedder | Header | Reranker | table n | table pre | table post | numeric pre | numeric post | spans pre | spans post |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen3_embedding_0_6b | structured | bge_reranker_large | 19 | 94.7 | 68.4 | 87.5 | 81.2 | 88.9 | 77.8 |
| qwen3_embedding_0_6b | structured | none | 19 | 94.7 | — | 87.5 | — | 88.9 | — |
| bge_large_en_v1_5 | structured | bge_reranker_large | 19 | 79.0 | 68.4 | 93.8 | 81.2 | 77.8 | 77.8 |
| bge_large_en_v1_5 | structured | none | 19 | 79.0 | — | 93.8 | — | 77.8 | — |
| bmretriever_410m | structured | bge_reranker_large | 19 | 79.0 | 68.4 | 87.5 | 81.2 | 100.0 | 77.8 |
| qwen3_embedding_0_6b | none | bge_reranker_large | 19 | 79.0 | 68.4 | 87.5 | 81.2 | 88.9 | 77.8 |
| qwen3_embedding_0_6b | none | none | 19 | 79.0 | — | 87.5 | — | 88.9 | — |
| bmretriever_410m | structured | none | 19 | 79.0 | — | 87.5 | — | 100.0 | — |
| medembed_large_v0_1 | structured | bge_reranker_large | 19 | 79.0 | 68.4 | 87.5 | 81.2 | 77.8 | 77.8 |
| bge_large_en_v1_5 | none | bge_reranker_large | 19 | 68.4 | 68.4 | 93.8 | 81.2 | 77.8 | 77.8 |
| bge_large_en_v1_5 | none | none | 19 | 68.4 | — | 93.8 | — | 77.8 | — |
| medembed_large_v0_1 | structured | none | 19 | 79.0 | — | 87.5 | — | 77.8 | — |
| bmretriever_410m | none | bge_reranker_large | 19 | 73.7 | 68.4 | 87.5 | 81.2 | 88.9 | 77.8 |
| medembed_large_v0_1 | none | bge_reranker_large | 19 | 73.7 | 68.4 | 87.5 | 81.2 | 77.8 | 77.8 |
| bge_m3 | structured | bge_reranker_large | 19 | 68.4 | 63.2 | 75.0 | 81.2 | 88.9 | 77.8 |
| bge_m3 | structured | none | 19 | 68.4 | — | 75.0 | — | 88.9 | — |
| bmretriever_410m | none | none | 19 | 73.7 | — | 87.5 | — | 88.9 | — |
| medembed_large_v0_1 | none | none | 19 | 73.7 | — | 87.5 | — | 77.8 | — |
| pubmedbert_msmarco | structured | bge_reranker_large | 19 | 63.2 | 68.4 | 81.2 | 81.2 | 77.8 | 77.8 |
| bge_m3 | none | bge_reranker_large | 19 | 63.2 | 63.2 | 68.8 | 81.2 | 77.8 | 77.8 |
| bge_m3 | none | none | 19 | 63.2 | — | 68.8 | — | 77.8 | — |
| pubmedbert_msmarco | structured | none | 19 | 63.2 | — | 81.2 | — | 77.8 | — |
| pubmedbert_msmarco | none | bge_reranker_large | 19 | 42.1 | 68.4 | 81.2 | 81.2 | 66.7 | 77.8 |
| pubmedbert_msmarco | none | none | 19 | 42.1 | — | 81.2 | — | 66.7 | — |
| medcpt | structured | bge_reranker_large | 19 | 57.9 | 68.4 | 87.5 | 81.2 | 66.7 | 77.8 |
| medcpt | structured | none | 19 | 57.9 | — | 87.5 | — | 66.7 | — |
| medcpt | none | bge_reranker_large | 19 | 68.4 | 68.4 | 93.8 | 81.2 | 66.7 | 77.8 |
| medcpt | none | none | 19 | 68.4 | — | 93.8 | — | 66.7 | — |

## Out-of-corpus false retrieves

| Embedder | Header | Reranker | false top-5 | false top-1 | mean top-1 diagnostic | note |
| --- | --- | --- | --- | --- | --- | --- |
| qwen3_embedding_0_6b | structured | bge_reranker_large | 0/7 | 0/7 | n/a | threshold applied (min_rerank=0.30) |
| qwen3_embedding_0_6b | structured | none | 7/7 | 7/7 | 0.497 | no threshold; top-5 exposure by construction (diagnostic only) |
| bge_large_en_v1_5 | structured | bge_reranker_large | 0/7 | 0/7 | n/a | threshold applied (min_rerank=0.30) |
| bge_large_en_v1_5 | structured | none | 7/7 | 7/7 | 0.632 | no threshold; top-5 exposure by construction (diagnostic only) |
| bmretriever_410m | structured | bge_reranker_large | 0/7 | 0/7 | n/a | threshold applied (min_rerank=0.30) |
| qwen3_embedding_0_6b | none | bge_reranker_large | 0/7 | 0/7 | n/a | threshold applied (min_rerank=0.30) |
| qwen3_embedding_0_6b | none | none | 7/7 | 7/7 | 0.523 | no threshold; top-5 exposure by construction (diagnostic only) |
| bmretriever_410m | structured | none | 7/7 | 7/7 | 0.972 | no threshold; top-5 exposure by construction (diagnostic only) |
| medembed_large_v0_1 | structured | bge_reranker_large | 0/7 | 0/7 | n/a | threshold applied (min_rerank=0.30) |
| bge_large_en_v1_5 | none | bge_reranker_large | 0/7 | 0/7 | n/a | threshold applied (min_rerank=0.30) |
| bge_large_en_v1_5 | none | none | 7/7 | 7/7 | 0.635 | no threshold; top-5 exposure by construction (diagnostic only) |
| medembed_large_v0_1 | structured | none | 7/7 | 7/7 | 0.646 | no threshold; top-5 exposure by construction (diagnostic only) |
| bmretriever_410m | none | bge_reranker_large | 0/7 | 0/7 | n/a | threshold applied (min_rerank=0.30) |
| medembed_large_v0_1 | none | bge_reranker_large | 0/7 | 0/7 | n/a | threshold applied (min_rerank=0.30) |
| bge_m3 | structured | bge_reranker_large | 0/7 | 0/7 | n/a | threshold applied (min_rerank=0.30) |
| bge_m3 | structured | none | 7/7 | 7/7 | 0.541 | no threshold; top-5 exposure by construction (diagnostic only) |
| bmretriever_410m | none | none | 7/7 | 7/7 | 0.974 | no threshold; top-5 exposure by construction (diagnostic only) |
| medembed_large_v0_1 | none | none | 7/7 | 7/7 | 0.660 | no threshold; top-5 exposure by construction (diagnostic only) |
| pubmedbert_msmarco | structured | bge_reranker_large | 0/7 | 0/7 | n/a | threshold applied (min_rerank=0.30) |
| bge_m3 | none | bge_reranker_large | 1/7 | 1/7 | n/a | threshold applied (min_rerank=0.30) |
| bge_m3 | none | none | 7/7 | 7/7 | 0.545 | no threshold; top-5 exposure by construction (diagnostic only) |
| pubmedbert_msmarco | structured | none | 7/7 | 7/7 | 0.905 | no threshold; top-5 exposure by construction (diagnostic only) |
| pubmedbert_msmarco | none | bge_reranker_large | 0/7 | 0/7 | n/a | threshold applied (min_rerank=0.30) |
| pubmedbert_msmarco | none | none | 7/7 | 7/7 | 0.908 | no threshold; top-5 exposure by construction (diagnostic only) |
| medcpt | structured | bge_reranker_large | 0/7 | 0/7 | n/a | threshold applied (min_rerank=0.30) |
| medcpt | structured | none | 7/7 | 7/7 | 0.824 | no threshold; top-5 exposure by construction (diagnostic only) |
| medcpt | none | bge_reranker_large | 0/7 | 0/7 | n/a | threshold applied (min_rerank=0.30) |
| medcpt | none | none | 7/7 | 7/7 | 0.849 | no threshold; top-5 exposure by construction (diagnostic only) |

## Paired comparison vs baseline

| Embedder | Header | Reranker | Metric | base hits | cur hits | gained | lost | net | diff pp [95% CI] | McNemar p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen3_embedding_0_6b | structured | bge_reranker_large | recall_at_10_before_rerank | 63 | 69 | 8 | 2 | 6 | +8.2 [+0.0, +16.4] | 0.1094 |
| qwen3_embedding_0_6b | structured | bge_reranker_large | recall_at_5_before_rerank | 57 | 65 | 9 | 1 | 8 | +11.0 [+2.7, +19.2] | 0.0215 |
| qwen3_embedding_0_6b | structured | bge_reranker_large | recall_at_10_after_rerank | 65 | 65 | 0 | 0 | 0 | +0.0 [+0.0, +0.0] | 1.0000 |
| qwen3_embedding_0_6b | structured | bge_reranker_large | answer_in_context | 65 | 65 | 0 | 0 | 0 | +0.0 [+0.0, +0.0] | 1.0000 |
| qwen3_embedding_0_6b | structured | none | recall_at_10_before_rerank | 63 | 69 | 8 | 2 | 6 | +8.2 [+0.0, +16.4] | 0.1094 |
| qwen3_embedding_0_6b | structured | none | recall_at_5_before_rerank | 57 | 65 | 9 | 1 | 8 | +11.0 [+2.7, +19.2] | 0.0215 |
| qwen3_embedding_0_6b | structured | none | answer_in_context | 65 | 69 | 6 | 2 | 4 | +5.5 [-1.4, +13.7] | 0.2891 |
| bge_large_en_v1_5 | structured | bge_reranker_large | recall_at_10_before_rerank | 63 | 67 | 4 | 0 | 4 | +5.5 [+1.4, +11.0] | 0.1250 |
| bge_large_en_v1_5 | structured | bge_reranker_large | recall_at_5_before_rerank | 57 | 61 | 5 | 1 | 4 | +5.5 [-1.4, +12.3] | 0.2188 |
| bge_large_en_v1_5 | structured | bge_reranker_large | recall_at_10_after_rerank | 65 | 65 | 0 | 0 | 0 | +0.0 [+0.0, +0.0] | 1.0000 |
| bge_large_en_v1_5 | structured | bge_reranker_large | answer_in_context | 65 | 65 | 0 | 0 | 0 | +0.0 [+0.0, +0.0] | 1.0000 |
| bge_large_en_v1_5 | structured | none | recall_at_10_before_rerank | 63 | 67 | 4 | 0 | 4 | +5.5 [+1.4, +11.0] | 0.1250 |
| bge_large_en_v1_5 | structured | none | recall_at_5_before_rerank | 57 | 61 | 5 | 1 | 4 | +5.5 [-1.4, +12.3] | 0.2188 |
| bge_large_en_v1_5 | structured | none | answer_in_context | 65 | 67 | 3 | 1 | 2 | +2.7 [-2.7, +8.2] | 0.6250 |
| bmretriever_410m | structured | bge_reranker_large | recall_at_10_before_rerank | 63 | 66 | 7 | 4 | 3 | +4.1 [-4.1, +12.4] | 0.5488 |
| bmretriever_410m | structured | bge_reranker_large | recall_at_5_before_rerank | 57 | 64 | 9 | 2 | 7 | +9.6 [+1.4, +17.8] | 0.0654 |
| bmretriever_410m | structured | bge_reranker_large | recall_at_10_after_rerank | 65 | 65 | 0 | 0 | 0 | +0.0 [+0.0, +0.0] | 1.0000 |
| bmretriever_410m | structured | bge_reranker_large | answer_in_context | 65 | 65 | 0 | 0 | 0 | +0.0 [+0.0, +0.0] | 1.0000 |
| qwen3_embedding_0_6b | none | bge_reranker_large | recall_at_10_before_rerank | 60 | 66 | 8 | 2 | 6 | +8.2 [+0.0, +16.4] | 0.1094 |
| qwen3_embedding_0_6b | none | bge_reranker_large | recall_at_5_before_rerank | 57 | 61 | 6 | 2 | 4 | +5.5 [-1.4, +13.7] | 0.2891 |
| qwen3_embedding_0_6b | none | bge_reranker_large | recall_at_10_after_rerank | 65 | 65 | 0 | 0 | 0 | +0.0 [+0.0, +0.0] | 1.0000 |
| qwen3_embedding_0_6b | none | bge_reranker_large | answer_in_context | 65 | 65 | 0 | 0 | 0 | +0.0 [+0.0, +0.0] | 1.0000 |
| qwen3_embedding_0_6b | none | none | recall_at_10_before_rerank | 60 | 66 | 8 | 2 | 6 | +8.2 [+0.0, +16.4] | 0.1094 |
| qwen3_embedding_0_6b | none | none | recall_at_5_before_rerank | 57 | 61 | 6 | 2 | 4 | +5.5 [-1.4, +13.7] | 0.2891 |
| qwen3_embedding_0_6b | none | none | answer_in_context | 61 | 67 | 7 | 1 | 6 | +8.2 [+1.4, +16.4] | 0.0703 |
| bmretriever_410m | structured | none | recall_at_10_before_rerank | 63 | 66 | 7 | 4 | 3 | +4.1 [-4.1, +12.4] | 0.5488 |
| bmretriever_410m | structured | none | recall_at_5_before_rerank | 57 | 64 | 9 | 2 | 7 | +9.6 [+1.4, +17.8] | 0.0654 |
| bmretriever_410m | structured | none | answer_in_context | 65 | 67 | 5 | 3 | 2 | +2.7 [-4.1, +11.0] | 0.7266 |
| medembed_large_v0_1 | structured | bge_reranker_large | recall_at_10_before_rerank | 63 | 65 | 3 | 1 | 2 | +2.7 [-2.7, +8.2] | 0.6250 |
| medembed_large_v0_1 | structured | bge_reranker_large | recall_at_5_before_rerank | 57 | 59 | 4 | 2 | 2 | +2.7 [-4.1, +9.6] | 0.6875 |
| medembed_large_v0_1 | structured | bge_reranker_large | recall_at_10_after_rerank | 65 | 65 | 0 | 0 | 0 | +0.0 [+0.0, +0.0] | 1.0000 |
| medembed_large_v0_1 | structured | bge_reranker_large | answer_in_context | 65 | 65 | 0 | 0 | 0 | +0.0 [+0.0, +0.0] | 1.0000 |
| bge_large_en_v1_5 | none | bge_reranker_large | recall_at_10_before_rerank | 60 | 65 | 5 | 0 | 5 | +6.9 [+1.4, +13.7] | 0.0625 |
| bge_large_en_v1_5 | none | bge_reranker_large | recall_at_5_before_rerank | 57 | 57 | 6 | 6 | 0 | +0.0 [-9.6, +9.6] | 1.0000 |
| bge_large_en_v1_5 | none | bge_reranker_large | recall_at_10_after_rerank | 65 | 65 | 0 | 0 | 0 | +0.0 [+0.0, +0.0] | 1.0000 |
| bge_large_en_v1_5 | none | bge_reranker_large | answer_in_context | 65 | 65 | 0 | 0 | 0 | +0.0 [+0.0, +0.0] | 1.0000 |
| bge_large_en_v1_5 | none | none | recall_at_10_before_rerank | 60 | 65 | 5 | 0 | 5 | +6.9 [+1.4, +13.7] | 0.0625 |
| bge_large_en_v1_5 | none | none | recall_at_5_before_rerank | 57 | 57 | 6 | 6 | 0 | +0.0 [-9.6, +9.6] | 1.0000 |
| bge_large_en_v1_5 | none | none | answer_in_context | 61 | 65 | 5 | 1 | 4 | +5.5 [+0.0, +12.3] | 0.2188 |
| medembed_large_v0_1 | structured | none | recall_at_10_before_rerank | 63 | 65 | 3 | 1 | 2 | +2.7 [-2.7, +8.2] | 0.6250 |
| medembed_large_v0_1 | structured | none | recall_at_5_before_rerank | 57 | 59 | 4 | 2 | 2 | +2.7 [-4.1, +9.6] | 0.6875 |
| medembed_large_v0_1 | structured | none | answer_in_context | 65 | 66 | 3 | 2 | 1 | +1.4 [-4.1, +6.9] | 1.0000 |
| bmretriever_410m | none | bge_reranker_large | recall_at_10_before_rerank | 60 | 64 | 7 | 3 | 4 | +5.5 [-2.7, +13.7] | 0.3438 |
| bmretriever_410m | none | bge_reranker_large | recall_at_5_before_rerank | 57 | 61 | 8 | 4 | 4 | +5.5 [-4.1, +15.1] | 0.3877 |
| bmretriever_410m | none | bge_reranker_large | recall_at_10_after_rerank | 65 | 65 | 0 | 0 | 0 | +0.0 [+0.0, +0.0] | 1.0000 |
| bmretriever_410m | none | bge_reranker_large | answer_in_context | 65 | 65 | 0 | 0 | 0 | +0.0 [+0.0, +0.0] | 1.0000 |
| medembed_large_v0_1 | none | bge_reranker_large | recall_at_10_before_rerank | 60 | 64 | 7 | 3 | 4 | +5.5 [-2.7, +13.7] | 0.3438 |
| medembed_large_v0_1 | none | bge_reranker_large | recall_at_5_before_rerank | 57 | 59 | 6 | 4 | 2 | +2.7 [-5.5, +11.0] | 0.7539 |
| medembed_large_v0_1 | none | bge_reranker_large | recall_at_10_after_rerank | 65 | 65 | 0 | 0 | 0 | +0.0 [+0.0, +0.0] | 1.0000 |
| medembed_large_v0_1 | none | bge_reranker_large | answer_in_context | 65 | 65 | 0 | 0 | 0 | +0.0 [+0.0, +0.0] | 1.0000 |
| bge_m3 | structured | bge_reranker_large | recall_at_10_before_rerank | 63 | 64 | 2 | 1 | 1 | +1.4 [-2.7, +5.5] | 1.0000 |
| bge_m3 | structured | bge_reranker_large | recall_at_5_before_rerank | 57 | 61 | 5 | 1 | 4 | +5.5 [+0.0, +12.3] | 0.2188 |
| bge_m3 | structured | bge_reranker_large | recall_at_10_after_rerank | 65 | 64 | 0 | 1 | -1 | -1.4 [-4.1, +0.0] | 1.0000 |
| bge_m3 | structured | bge_reranker_large | answer_in_context | 65 | 65 | 0 | 0 | 0 | +0.0 [+0.0, +0.0] | 1.0000 |
| bge_m3 | structured | none | recall_at_10_before_rerank | 63 | 64 | 2 | 1 | 1 | +1.4 [-2.7, +5.5] | 1.0000 |
| bge_m3 | structured | none | recall_at_5_before_rerank | 57 | 61 | 5 | 1 | 4 | +5.5 [+0.0, +12.3] | 0.2188 |
| bge_m3 | structured | none | answer_in_context | 65 | 67 | 3 | 1 | 2 | +2.7 [-2.7, +8.2] | 0.6250 |
| bmretriever_410m | none | none | recall_at_10_before_rerank | 60 | 64 | 7 | 3 | 4 | +5.5 [-2.7, +13.7] | 0.3438 |
| bmretriever_410m | none | none | recall_at_5_before_rerank | 57 | 61 | 8 | 4 | 4 | +5.5 [-4.1, +15.1] | 0.3877 |
| bmretriever_410m | none | none | answer_in_context | 61 | 65 | 7 | 3 | 4 | +5.5 [-2.7, +13.7] | 0.3438 |
| medembed_large_v0_1 | none | none | recall_at_10_before_rerank | 60 | 64 | 7 | 3 | 4 | +5.5 [-2.7, +13.7] | 0.3438 |
| medembed_large_v0_1 | none | none | recall_at_5_before_rerank | 57 | 59 | 6 | 4 | 2 | +2.7 [-5.5, +11.0] | 0.7539 |
| medembed_large_v0_1 | none | none | answer_in_context | 61 | 65 | 6 | 2 | 4 | +5.5 [-1.4, +13.7] | 0.2891 |
| bge_m3 | none | bge_reranker_large | recall_at_10_before_rerank | 60 | 63 | 5 | 2 | 3 | +4.1 [-2.7, +11.0] | 0.4531 |
| bge_m3 | none | bge_reranker_large | recall_at_5_before_rerank | 57 | 57 | 6 | 6 | 0 | +0.0 [-9.6, +9.6] | 1.0000 |
| bge_m3 | none | bge_reranker_large | recall_at_10_after_rerank | 65 | 64 | 0 | 1 | -1 | -1.4 [-4.1, +0.0] | 1.0000 |
| bge_m3 | none | bge_reranker_large | answer_in_context | 65 | 65 | 0 | 0 | 0 | +0.0 [+0.0, +0.0] | 1.0000 |
| bge_m3 | none | none | recall_at_10_before_rerank | 60 | 63 | 5 | 2 | 3 | +4.1 [-2.7, +11.0] | 0.4531 |
| bge_m3 | none | none | recall_at_5_before_rerank | 57 | 57 | 6 | 6 | 0 | +0.0 [-9.6, +9.6] | 1.0000 |
| bge_m3 | none | none | answer_in_context | 61 | 64 | 5 | 2 | 3 | +4.1 [-2.7, +11.0] | 0.4531 |
| medcpt | structured | bge_reranker_large | recall_at_10_before_rerank | 63 | 57 | 3 | 9 | -6 | -8.2 [-17.8, +0.0] | 0.1460 |
| medcpt | structured | bge_reranker_large | recall_at_5_before_rerank | 57 | 48 | 4 | 13 | -9 | -12.3 [-23.3, -1.4] | 0.0490 |
| medcpt | structured | bge_reranker_large | recall_at_10_after_rerank | 65 | 65 | 0 | 0 | 0 | +0.0 [+0.0, +0.0] | 1.0000 |
| medcpt | structured | bge_reranker_large | answer_in_context | 65 | 65 | 0 | 0 | 0 | +0.0 [+0.0, +0.0] | 1.0000 |
| medcpt | structured | none | recall_at_10_before_rerank | 63 | 57 | 3 | 9 | -6 | -8.2 [-17.8, +0.0] | 0.1460 |
| medcpt | structured | none | recall_at_5_before_rerank | 57 | 48 | 4 | 13 | -9 | -12.3 [-23.3, -1.4] | 0.0490 |
| medcpt | structured | none | answer_in_context | 65 | 59 | 2 | 8 | -6 | -8.2 [-16.4, +0.0] | 0.1094 |
| medcpt | none | bge_reranker_large | recall_at_10_before_rerank | 60 | 56 | 6 | 10 | -4 | -5.5 [-16.4, +5.5] | 0.4545 |
| medcpt | none | bge_reranker_large | recall_at_5_before_rerank | 57 | 50 | 5 | 12 | -7 | -9.6 [-20.5, +1.4] | 0.1435 |
| medcpt | none | bge_reranker_large | recall_at_10_after_rerank | 65 | 65 | 0 | 0 | 0 | +0.0 [+0.0, +0.0] | 1.0000 |
| medcpt | none | bge_reranker_large | answer_in_context | 65 | 65 | 0 | 0 | 0 | +0.0 [+0.0, +0.0] | 1.0000 |
| medcpt | none | none | recall_at_10_before_rerank | 60 | 56 | 6 | 10 | -4 | -5.5 [-16.4, +5.5] | 0.4545 |
| medcpt | none | none | recall_at_5_before_rerank | 57 | 50 | 5 | 12 | -7 | -9.6 [-20.5, +1.4] | 0.1435 |
| medcpt | none | none | answer_in_context | 61 | 56 | 6 | 11 | -5 | -6.9 [-17.8, +4.1] | 0.3323 |

### Gained / lost question ids (recall@10 before rerank)

- qwen3_embedding_0_6b / structured / bge_reranker_large: gained=['AKI-19', 'AKI-24', 'AKI-25', 'ARDS-05', 'MEN-03', 'MEN-13', 'SPAN-06', 'VAP-02']; lost=['PE-08', 'VAP-05']
- qwen3_embedding_0_6b / structured / none: gained=['AKI-19', 'AKI-24', 'AKI-25', 'ARDS-05', 'MEN-03', 'MEN-13', 'SPAN-06', 'VAP-02']; lost=['PE-08', 'VAP-05']
- bge_large_en_v1_5 / structured / bge_reranker_large: gained=['AKI-19', 'AKI-24', 'AKI-25', 'VAP-02']; lost=[]
- bge_large_en_v1_5 / structured / none: gained=['AKI-19', 'AKI-24', 'AKI-25', 'VAP-02']; lost=[]
- bmretriever_410m / structured / bge_reranker_large: gained=['AKI-19', 'AKI-24', 'AKI-25', 'ARDS-05', 'SPAN-06', 'SPAN-11', 'VAP-02']; lost=['AKI-27', 'MEN-11', 'PE-08', 'VAP-05']
- qwen3_embedding_0_6b / none / bge_reranker_large: gained=['AKI-19', 'AKI-24', 'AKI-25', 'AKI-27', 'ARDS-05', 'PE-14', 'SPAN-06', 'SPAN-13']; lost=['PE-08', 'VAP-05']
- qwen3_embedding_0_6b / none / none: gained=['AKI-19', 'AKI-24', 'AKI-25', 'AKI-27', 'ARDS-05', 'PE-14', 'SPAN-06', 'SPAN-13']; lost=['PE-08', 'VAP-05']
- bmretriever_410m / structured / none: gained=['AKI-19', 'AKI-24', 'AKI-25', 'ARDS-05', 'SPAN-06', 'SPAN-11', 'VAP-02']; lost=['AKI-27', 'MEN-11', 'PE-08', 'VAP-05']
- medembed_large_v0_1 / structured / bge_reranker_large: gained=['AKI-19', 'AKI-24', 'AKI-25']; lost=['VAP-05']
- bge_large_en_v1_5 / none / bge_reranker_large: gained=['AKI-19', 'AKI-24', 'AKI-25', 'PE-14', 'SPAN-13']; lost=[]
- bge_large_en_v1_5 / none / none: gained=['AKI-19', 'AKI-24', 'AKI-25', 'PE-14', 'SPAN-13']; lost=[]
- medembed_large_v0_1 / structured / none: gained=['AKI-19', 'AKI-24', 'AKI-25']; lost=['VAP-05']
- bmretriever_410m / none / bge_reranker_large: gained=['AKI-19', 'AKI-24', 'AKI-25', 'ARDS-05', 'PE-14', 'SPAN-06', 'SPAN-13']; lost=['PE-08', 'SSC-13', 'VAP-05']
- medembed_large_v0_1 / none / bge_reranker_large: gained=['AKI-19', 'AKI-24', 'AKI-25', 'AKI-27', 'ARDS-05', 'PE-14', 'SPAN-13']; lost=['AKI-13', 'AKI-15', 'VAP-05']
- bge_m3 / structured / bge_reranker_large: gained=['ARDS-05', 'SPAN-06']; lost=['VAP-05']
- bge_m3 / structured / none: gained=['ARDS-05', 'SPAN-06']; lost=['VAP-05']
- bmretriever_410m / none / none: gained=['AKI-19', 'AKI-24', 'AKI-25', 'ARDS-05', 'PE-14', 'SPAN-06', 'SPAN-13']; lost=['PE-08', 'SSC-13', 'VAP-05']
- medembed_large_v0_1 / none / none: gained=['AKI-19', 'AKI-24', 'AKI-25', 'AKI-27', 'ARDS-05', 'PE-14', 'SPAN-13']; lost=['AKI-13', 'AKI-15', 'VAP-05']
- bge_m3 / none / bge_reranker_large: gained=['AKI-27', 'ARDS-05', 'PE-14', 'SPAN-06', 'SPAN-13']; lost=['SPAN-07', 'VAP-05']
- bge_m3 / none / none: gained=['AKI-27', 'ARDS-05', 'PE-14', 'SPAN-06', 'SPAN-13']; lost=['SPAN-07', 'VAP-05']
- medcpt / structured / bge_reranker_large: gained=['AKI-25', 'ARDS-05', 'VAP-02']; lost=['MEN-11', 'PE-06', 'PE-07', 'SPAN-02', 'SSC-04', 'SSC-10', 'SSC-13', 'VAP-01', 'VAP-11']
- medcpt / structured / none: gained=['AKI-25', 'ARDS-05', 'VAP-02']; lost=['MEN-11', 'PE-06', 'PE-07', 'SPAN-02', 'SSC-04', 'SSC-10', 'SSC-13', 'VAP-01', 'VAP-11']
- medcpt / none / bge_reranker_large: gained=['AKI-19', 'AKI-24', 'AKI-25', 'AKI-27', 'PE-14', 'SPAN-13']; lost=['MEN-11', 'PE-07', 'PE-08', 'SPAN-02', 'SSC-03', 'SSC-04', 'SSC-10', 'SSC-13', 'VAP-01', 'VAP-11']
- medcpt / none / none: gained=['AKI-19', 'AKI-24', 'AKI-25', 'AKI-27', 'PE-14', 'SPAN-13']; lost=['MEN-11', 'PE-07', 'PE-08', 'SPAN-02', 'SSC-03', 'SSC-04', 'SSC-10', 'SSC-13', 'VAP-01', 'VAP-11']

## Decision rule (pre-registered)

| Embedder | Header | Reranker | gain pp | CI low | CI high | half-width pp | +3pp | CI>0 | no table loss | OOC top5=0 | VRAM ok | p95 ok | eligible | needs E5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen3_embedding_0_6b | structured | bge_reranker_large | 8.22 | 0.0 | 16.4 | 8.22 | yes | no | yes | yes | yes | yes | no | yes |
| qwen3_embedding_0_6b | structured | none | 8.22 | 0.0 | 16.4 | 8.22 | yes | no | yes | n/a | yes | yes | no | yes |
| bge_large_en_v1_5 | structured | bge_reranker_large | 5.48 | 1.4 | 11.0 | 4.79 | yes | yes | yes | yes | yes | yes | yes | no |
| bge_large_en_v1_5 | structured | none | 5.48 | 1.4 | 11.0 | 4.79 | yes | yes | yes | n/a | yes | yes | no | no |
| bmretriever_410m | structured | bge_reranker_large | 4.11 | -4.1 | 12.4 | 8.24 | yes | no | yes | yes | yes | yes | no | yes |
| qwen3_embedding_0_6b | none | bge_reranker_large | 8.22 | 0.0 | 16.4 | 8.22 | yes | no | yes | yes | yes | yes | no | yes |
| qwen3_embedding_0_6b | none | none | 8.22 | 0.0 | 16.4 | 8.22 | yes | no | yes | n/a | yes | yes | no | yes |
| bmretriever_410m | structured | none | 4.11 | -4.1 | 12.4 | 8.24 | yes | no | yes | n/a | yes | yes | no | yes |
| medembed_large_v0_1 | structured | bge_reranker_large | 2.74 | -2.7 | 8.2 | 5.48 | no | no | yes | yes | yes | yes | no | no |
| bge_large_en_v1_5 | none | bge_reranker_large | 6.85 | 1.4 | 13.7 | 6.16 | yes | yes | yes | yes | yes | yes | yes | yes |
| bge_large_en_v1_5 | none | none | 6.85 | 1.4 | 13.7 | 6.16 | yes | yes | yes | n/a | yes | yes | no | yes |
| medembed_large_v0_1 | structured | none | 2.74 | -2.7 | 8.2 | 5.48 | no | no | yes | n/a | yes | yes | no | no |
| bmretriever_410m | none | bge_reranker_large | 5.48 | -2.7 | 13.7 | 8.22 | yes | no | yes | yes | yes | yes | no | yes |
| medembed_large_v0_1 | none | bge_reranker_large | 5.48 | -2.7 | 13.7 | 8.22 | yes | no | yes | yes | yes | yes | no | yes |
| bge_m3 | structured | bge_reranker_large | 1.37 | -2.7 | 5.5 | 4.11 | no | no | no | yes | yes | yes | no | no |
| bge_m3 | structured | none | 1.37 | -2.7 | 5.5 | 4.11 | no | no | yes | n/a | yes | yes | no | no |
| bmretriever_410m | none | none | 5.48 | -2.7 | 13.7 | 8.22 | yes | no | yes | n/a | yes | yes | no | yes |
| medembed_large_v0_1 | none | none | 5.48 | -2.7 | 13.7 | 8.22 | yes | no | yes | n/a | yes | yes | no | yes |
| pubmedbert_msmarco | structured | bge_reranker_large | baseline | — | — | — | — | — | — | — | — | — | baseline | — |
| bge_m3 | none | bge_reranker_large | 4.11 | -2.7 | 11.0 | 6.85 | yes | no | no | no | yes | yes | no | yes |
| bge_m3 | none | none | 4.11 | -2.7 | 11.0 | 6.85 | yes | no | yes | n/a | yes | yes | no | yes |
| pubmedbert_msmarco | structured | none | baseline | — | — | — | — | — | — | — | — | — | baseline | — |
| pubmedbert_msmarco | none | bge_reranker_large | baseline | — | — | — | — | — | — | — | — | — | baseline | — |
| pubmedbert_msmarco | none | none | baseline | — | — | — | — | — | — | — | — | — | baseline | — |
| medcpt | structured | bge_reranker_large | -8.22 | -17.8 | 0.0 | 8.90 | no | no | no | yes | yes | yes | no | yes |
| medcpt | structured | none | -8.22 | -17.8 | 0.0 | 8.90 | no | no | no | n/a | yes | yes | no | yes |
| medcpt | none | bge_reranker_large | -5.48 | -16.4 | 5.5 | 10.96 | no | no | yes | yes | yes | yes | no | yes |
| medcpt | none | none | -5.48 | -16.4 | 5.5 | 10.96 | no | no | yes | n/a | yes | yes | no | yes |

Budgets: peak VRAM <= 15360 MB, query p95 <= 12000 ms, recall@10 gain >= 3 pp, CI half-width > 6 pp triggers E5.

## Shortlist for E3

- pubmedbert_msmarco (baseline) config=pubmedbert_msmarco|header=structured|rerank=bge_reranker_large R@10 pre=86.3 R@10 post=89.0 MRR=0.7266
- qwen3_embedding_0_6b (candidate) config=qwen3_embedding_0_6b|header=structured|rerank=bge_reranker_large R@10 pre=94.5 R@10 post=89.0 MRR=0.7267
- bge_large_en_v1_5 (candidate) config=bge_large_en_v1_5|header=structured|rerank=bge_reranker_large R@10 pre=91.8 R@10 post=89.0 MRR=0.7267

## Notes

- Dev split only; no test-split questions were scored.
- Live Colab embeddings and reranker were used; the offline proxy was not used (proxy, not for decisions).
- No database writes and no migration were performed.
- Header modes share the same unit set; only the vector embedding input changes (structured header vs plain text).
- Setting (a) has no reranker threshold, so OOC top-5 exposure is by construction and reported as a diagnostic only.
- Combined from separate per-embedder live runs; paired comparisons and decisions were recomputed on the merged config set.

## E2 caveats and interpretation

- All 28 configs (7 embedders x 2 header modes x 2 rerank settings) were produced with live Colab inference on the dev split; baseline pubmedbert_msmarco reproduced the Task 3 reference exactly (no header: recall@5/10 before 0.7808/0.8219, after 0.8630/0.8904, MRR 0.7267).
- Cold-timing caveat: several resume runs served unit embeddings and query embeddings from the SQLite cache, so peak VRAM / p95 query latency / embedding ms per 1,000 units are missing or carried from a sibling setting for some configs (marked embed_timing_carried_from / peak_vram_mb_carried_from in the JSON). In particular bge_m3 structured-header configs have p95=35 ms and VRAM=0 (warm-cache artifact) and are not valid latency/VRAM measurements. Recall, MRR, CIs, tag breakdown, and OOC false top-5 are unaffected by caching because cached vectors/scores are numerically identical to fresh ones.
- qwen3_embedding_0_6b structured has the highest recall@10 before rerank (94.5%, +8.22 pp vs baseline structured), but its paired bootstrap 95% CI is [0.0, 16.4] pp (half-width 8.2 pp > 6 pp, lower bound 0.0), so per the pre-registered rule it is NOT eligible yet and triggers E5 synthetic-question screening before selection.
- bge_large_en_v1_5 structured is the only config passing every pre-registered check without E5: recall@10 before rerank 91.8% (+5.48 pp vs baseline structured), CI [1.4, 11.0] pp positive, half-width 4.8 pp <= 6 pp, table tag 79.0% >= 63.2% baseline, OOC false top-5 = 0, p95 4,318 ms <= 12,000 ms, peak VRAM 1,808 MB <= 15,360 MB.
- Post-rerank recall@10 is ~89.0% for nearly every embedder with the current bge_reranker_large (calibrated 0.30): the reranker is now the bottleneck, which E3 must address (calibration/selection, never reuse 0.30 for a new reranker).
