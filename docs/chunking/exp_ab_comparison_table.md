| Config | Thr | R@5 | R@10 | MRR | Table R@10 | OOC false top-5 | Ans. false-reject | AIC % | p95 ms | VRAM MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw Qwen3 RRF, no gate (K=160) | none | 86.3 | 95.9 | 0.7362 | 94.7 | 7 | 0.0 | 90.41 | 10 | 1146 |
| Qwen3 + bge_reranker_large K=160 (E3 baseline) | 0.56 | 86.3 | 89.0 | 0.7266 | 68.4 | 0 | 1.4 | 89.04 | 3437 | 3461 |
| Qwen3 + bge_reranker_v2_m3 K=160 (E3) | 0.48 | 83.6 | 90.4 | 0.6422 | 73.7 | 0 | 0.0 | 87.67 | 3364 | 2323 |
| Exp A: Qwen3 raw RRF + decoupled bge max-rerank gate top-5 | 0.15 | 86.3 | 95.9 | 0.7362 | 94.7 | 0 | 0.0 | 90.41 | 150 | 3461 |
| Exp A: Qwen3 raw RRF + cosine floor gate (no reranker) | 0.61 | 86.3 | 95.9 | 0.7362 | 94.7 | 0 | 0.0 | 90.41 | 10 | 1146 |
| Exp A: Qwen3 raw RRF + BM25+cosine floor gate (no reranker) | 0.49 | 86.3 | 95.9 | 0.7362 | 94.7 | 0 | 0.0 | 90.41 | 10 | 1146 |
| Exp A: Qwen3 raw RRF + BM25-only floor gate (no reranker) | 17.38 | 86.3 | 95.9 | 0.7362 | 94.7 | 0 | 5.5 | 86.30 | 10 | 1146 |
| Exp A: weighted RRF w=0.6 k=20 K=160 + bge gate | 0.15 | 87.7 | 95.9 | 0.7404 | 89.5 | 0 | 0.0 | 91.78 | 3437 | 3461 |
| Exp A: linear blend w=0.7 K=160 + gate | 0.74 | 86.3 | 95.9 | 0.7367 | 89.5 | 0 | 0.0 | 90.41 | 3437 | 3461 |
| Exp A: bge pure rerank K=20 | 0.15 | 87.7 | 91.8 | 0.7237 | 73.7 | 0 | 0.0 | 90.41 | 464 | 3461 |
| Exp A: weighted RRF w=0.6 k=20 K=20 + bge gate (best Exp A) | 0.15 | 87.7 | 95.9 | 0.7368 | 89.5 | 0 | 0.0 | 94.52 | 464 | 3461 |
| Exp B: Qwen3-Reranker-0.6B standalone K=160 | 0.63 | 84.9 | 94.5 | 0.6632 | 84.2 | 0 | 0.0 | 90.41 | 40632 | 2816 |
| Exp B: Qwen3-Reranker-0.6B standalone K=50 | 0.63 | 84.9 | 94.5 | 0.6635 | 84.2 | 0 | 0.0 | 90.41 | 13770 | 2816 |
| Exp B: Qwen3-Reranker-0.6B standalone K=30 | 0.63 | 84.9 | 93.2 | 0.6622 | 79.0 | 0 | 0.0 | 90.41 | 8587 | 2816 |
| Exp B: Qwen3-Reranker-0.6B standalone K=20 | 0.63 | 84.9 | 93.2 | 0.6621 | 79.0 | 0 | 0.0 | 91.78 | 5852 | 2816 |
| Exp B: Qwen3-Reranker + weighted RRF w=0.6 k=20 K=160 | 0.63 | 90.4 | 97.3 | 0.7153 | 94.7 | 0 | 0.0 | 93.15 | 40632 | 2816 |
| Exp B: Qwen3-Reranker + weighted RRF w=0.6 k=20 K=50 | 0.63 | 90.4 | 97.3 | 0.7150 | 94.7 | 0 | 0.0 | 93.15 | 13770 | 2816 |
| Exp B: Qwen3-Reranker + weighted RRF w=0.6 k=20 K=30 | 0.63 | 90.4 | 97.3 | 0.7134 | 94.7 | 0 | 0.0 | 93.15 | 8587 | 2816 |
| Exp B: Qwen3-Reranker + weighted RRF w=0.6 k=20 K=20 | 0.63 | 87.7 | 97.3 | 0.7059 | 94.7 | 0 | 0.0 | 93.15 | 5852 | 2816 |
| Exp B: Qwen3-Reranker + linear blend w=0.7 K=160 | 0.81 | 89.0 | 97.3 | 0.7330 | 94.7 | 0 | 0.0 | 89.04 | 40632 | 2816 |
| Exp B: Qwen3-Reranker + linear blend w=0.7 K=50 | 0.8 | 87.7 | 97.3 | 0.7317 | 94.7 | 0 | 0.0 | 89.04 | 13770 | 2816 |
| Exp B: Qwen3-Reranker + linear blend w=0.7 K=30 | 0.8 | 87.7 | 97.3 | 0.7307 | 94.7 | 0 | 0.0 | 84.93 | 8587 | 2816 |
| Exp B: Qwen3-Reranker + linear blend w=0.7 K=20 | 0.8 | 87.7 | 95.9 | 0.7295 | 94.7 | 0 | 0.0 | 83.56 | 5852 | 2816 |
