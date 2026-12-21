# E1 tokenizer-only truncation check (S2 embeddable units)

- Chunk profile: `structure_v3|target=220|header=basic|max=500`
- Units: 2973 non-parent S2 embeddable units (2396 evidence-eligible under `NON_EVIDENCE_POLICY=exclude`)
- Method: tokenizer files only at each pinned revision (no model weights); document prefix applied; `add_special_tokens=True`, no truncation, token count compared with the profile's document max length (BMRetriever counts against `max_length - 1` because the server appends EOS after truncation).

| Profile | Status | Loader | Document model | Rev (8) | Limit | Truncated all | Truncated eligible | p50 | p95 | Max |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `pubmedbert_msmarco` | active | sentence_transformers | `pritamdeka/S-PubMedBert-MS-MARCO` | `96786c70` | 350 | 0/2973 (0.00%) | 0/2396 (0.00%) | 197 | 288 | 340 |
| `bge_large_en_v1_5` | candidate | sentence_transformers | `BAAI/bge-large-en-v1.5` | `d4aa6901` | 512 | 0/2973 (0.00%) | 0/2396 (0.00%) | 216 | 324 | 491 |
| `bge_m3` | candidate | sentence_transformers | `BAAI/bge-m3` | `5617a9f6` | 8192 | 0/2973 (0.00%) | 0/2396 (0.00%) | 237 | 358 | 573 |
| `bmretriever_410m` | candidate | transformers | `BMRetriever/BMRetriever-410M` | `e3569bfb` | 512 | 1/2973 (0.03%) | 1/2396 (0.04%) | 235 | 345 | 547 |
| `medcpt` | candidate | transformers | `ncbi/MedCPT-Article-Encoder` | `d05a736d` | 512 | 0/2973 (0.00%) | 0/2396 (0.00%) | 197 | 288 | 340 |
| `medembed_large_v0_1` | candidate | sentence_transformers | `abhinand/MedEmbed-large-v0.1` | `963121bf` | 512 | 0/2973 (0.00%) | 0/2396 (0.00%) | 216 | 324 | 491 |
| `qwen3_embedding_0_6b` | candidate | sentence_transformers | `Qwen/Qwen3-Embedding-0.6B` | `97b0c614` | 32768 | 0/2973 (0.00%) | 0/2396 (0.00%) | 241 | 355 | 548 |

## Worst over-limit units

- `pubmedbert_msmarco`: none over limit
- `bge_large_en_v1_5`: none over limit
- `bge_m3`: none over limit
- `bmretriever_410m` (limit 511): `KDIGO-2026-AKI-AKD-Guideline-Public-Review-Draft-March-2026.pdf#1732`=547
- `medcpt`: none over limit
- `medembed_large_v0_1`: none over limit
- `qwen3_embedding_0_6b`: none over limit
