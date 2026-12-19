# Chunk quality baseline (Phase C0)

Generated 2026-12-19 from `scripts/chunk_audit.py` (mode `pdf`, 8 PDFs,
993 text-bearing pages, chunker version 2, default settings). This measures
candidate chunks produced by the current deterministic parser + chunker; no
semantic/LLM enrichment was used and no database rows or files were modified.

## Source and method

- The MongoDB `clinical_rag` workspace collections were empty, so the baseline
  uses the 8 guideline PDFs found in the existing uploads volume. They were
  parsed and chunked in memory by `build_document_from_pdf`, which replicates
  `services/api/app/services/documents.py` (repair, tables) and
  `chunk_document` (plan defaults, `maxTokens=500`, context headers).
- Chunk text is always the verbatim normalized text emitted by the chunker;
  the report stores only counts and <=70-character single-line excerpts.
- Embedder tokenizer: real `AutoTokenizer("pritamdeka/S-PubMedBert-MS-MARCO")`.
  Real limit **350** from `sentence_bert_config.json` (verified, not an
  estimate; `tokenizer.model_max_length` is huge and is not used).
- Reranker tokenizer: real `AutoTokenizer("BAAI/bge-reranker-large")`;
  512-token limit from `services/inference/server.py`
  (`CrossEncoder(max_length=512)`). Rerank inputs are also sliced to 2000
  characters in `server.py` even though API config `rerank_max_chars=4000`.
- Counts use `add_special_tokens=True, truncation=False`. No estimate fallback
  was active in this run (`"estimated": false`).
- Definitions: embedding input is `chunker.embedding_input(chunk,
  include_header=settings.embedding_include_header)` with
  `embedding_include_header=false` (truncated when tokens > 350). Rerank input
  is stored `embeddingText`, else `chunker.embedding_text(chunk)` (over-limit
  when document tokens > 512 or chars > 2000; query tokens consume part of the
  real CrossEncoder budget, so this document-only check is a lower bound).
  `tiny`: raw chunk text < 40 wordpiece tokens. `huge`: embedding input > 500
  tokens (`chunk_max_tokens`). `heading-only`: `len(text.strip()) < 80` and
  `chunker.is_heading(text.strip())`. Duplicate: normalized-whitespace text
  already seen (within document for per-doc rows; across all documents for
  OVERALL). `section null`: missing/empty `section`. `section running-header`:
  matches detected boilerplate keys or copyright/URL/download/page-number/
  journal-header patterns. `section sentence-like`: > 8 words, > 80 chars,
  terminal `.!?;`, recommendation phrasing, or >= 5 words starting with a
  sentence opener. `rec units detected`: unique `(page, recommendation id)`
  on chunks tagged by the chunker. `rec phrase lines`: source page lines
  matching the phrase regex (`we recommend`, `we suggest`, `should be`,
  `is/are recommended`, `recommended for`, `suggest that`); undetected means
  the line is not contained in any recommendation-tagged chunk for that page.
  Full definitions are stored in the JSON report under `definitions`.
- `font-size heading proxy` is a diagnostic only (body-size mode; line
  size > ~1.15× body or bold enlarged short line): it is a pre-C1 proxy, not
  the C1 font-aware heading detector.

Reproduce (PowerShell, paths relative to repo root):

```powershell
.\services\api\.venv\Scripts\python.exe scripts\chunk_audit.py `
  --pdf-dir <folder-with-pdfs> --json <report.json>
```

## Corpus

| Short name | File (uploads volume) | Pages (with text) |
|---|---|---:|
| WHO malaria | `63092d4ef67d4b5bbfdba9e248415f91.pdf` | 494 (493) |
| WHO advanced HIV | `7ed3e38d8eb843f195c9d8b1988492e1.pdf` | 83 |
| WHO cervical pre-cancer | `9a4be6cd566f4d81920d48b5e66b4da0.pdf` | 69 |
| ESC ventricular arrhythmias 2022 | `7b8cc28e2ac6468abdc132789fe145db.pdf` | 130 |
| IDSA complicated intra-abdominal infection 2010 | `be9473697a864b2eb198d2a99c6edff1.pdf` | 32 |
| ESC/EAS dyslipidaemia focused update 2025 | `c2d2d61abd204af1b4245c7c7583fd9b.pdf` | 20 |
| ESC endocarditis 2023 | `d7951d61bf514d9bab9e804d3f93be2e.pdf` | 95 |
| ESC atrial fibrillation 2024 | `de54ea0036c048248f08dad6f67ec2f2.pdf` | 71 |

## Chunks, token lengths and truncation

Embed tokens are `min / median / p90 / max` of the embedding input. Cut
values are `max(0, tokens - 350)`. Rerank over-limit = document input exceeds
512 tokens or 2000 chars.

| Document (pages) | Chunks | Normal / table / rec | Embed tokens (min/p50/p90/max) | Embed >350 (%) | Avg cut all / truncated | Rerank >512 tok (%) | Rerank >2000 chars (%) | Rerank over limit (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| WHO malaria (493) | 1325 | 1022 / 303 / 0 | 5 / 307 / 501 / 5236 | 584 (44.1%) | 57.3 / 130.0 | 473 (35.7%) | 463 (34.9%) | 518 (39.1%) |
| WHO advanced HIV (83) | 189 | 163 / 26 / 0 | 3 / 283 / 642 / 5577 | 78 (41.3%) | 114.2 / 276.7 | 69 (36.5%) | 73 (38.6%) | 79 (41.8%) |
| WHO cervical pre-cancer (69) | 108 | 97 / 11 / 0 | 5 / 195.5 / 457 / 920 | 22 (20.4%) | 28.6 / 140.2 | 14 (13.0%) | 15 (13.9%) | 17 (15.7%) |
| ESC ventricular arrhythmias 2022 (130) | 483 | 363 / 120 / 0 | 19 / 335 / 736 / 2824 | 229 (47.4%) | 127.6 / 269.1 | 206 (42.6%) | 189 (39.1%) | 211 (43.7%) |
| IDSA intra-abdominal infection 2010 (32) | 188 | 70 / 2 / 116 | 21 / 86.5 / 501 / 737 | 37 (19.7%) | 35.6 / 181.1 | 35 (18.6%) | 33 (17.6%) | 35 (18.6%) |
| ESC/EAS dyslipidaemia update 2025 (20) | 78 | 68 / 10 / 0 | 47 / 406.5 / 901 / 1194 | 42 (53.9%) | 167.8 / 311.6 | 36 (46.1%) | 34 (43.6%) | 36 (46.1%) |
| ESC endocarditis 2023 (95) | 365 | 295 / 70 / 0 | 24 / 377 / 925 / 3641 | 189 (51.8%) | 186.7 / 360.6 | 178 (48.8%) | 157 (43.0%) | 182 (49.9%) |
| ESC atrial fibrillation 2024 (71) | 253 | 180 / 73 / 0 | 39 / 292 / 534 / 3628 | 111 (43.9%) | 93.4 / 212.9 | 104 (41.1%) | 102 (40.3%) | 108 (42.7%) |
| **OVERALL (993)** | **2989** | **2258 / 615 / 116** | **3 / 295 / 574 / 5577** | **1292 (43.2%)** | **91.6 / 211.9** | **1115 (37.3%)** | **1066 (35.7%)** | **1186 (39.7%)** |

Chunk types are mutually exclusive: `table` = table flag/bbox present
(takes precedence in the type column), `recommendation` = tagged with a
recommendation number/grade (and not table), otherwise `normal`. Overall
43.2% of chunks exceed the embedder's
350-token limit (1292 chunks, average 92 tokens cut across all chunks and 212
tokens cut among truncated chunks). 39.7% exceed at least one rerank limit.

## Section quality, headings, recommendation detection and chunk hygiene

Heading-like lines use `chunker.is_heading`, which is very permissive in the
current baseline; compare it with the independent font-size proxy per page.

| Document | Section null (%) | Section running-header (%) | Section sentence-like (%) | Heading-like lines/page | Font-size heading proxy/page | Tiny <40 tok (%) | Huge >500 tok (%) | Heading-only | Duplicates | Rec units detected | Rec phrase lines | Phrase lines undetected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WHO malaria | 369 (27.9%) | 31 (2.3%) | 5 (0.4%) | 8.14 | 11.38 | 37 (2.8%) | 133 (10.0%) | 0 | 0 | 0 | 587 | 587 |
| WHO advanced HIV | 68 (36.0%) | 0 (0.0%) | 5 (2.6%) | 4.70 | 7.98 | 14 (7.4%) | 27 (14.3%) | 0 | 0 | 0 | 156 | 156 |
| WHO cervical pre-cancer | 23 (21.3%) | 0 (0.0%) | 4 (3.7%) | 13.58 | 7.51 | 3 (2.8%) | 4 (3.7%) | 1 | 0 | 0 | 21 | 21 |
| ESC ventricular arrhythmias 2022 | 127 (26.3%) | 88 (18.2%) | 6 (1.2%) | 22.76 | 2.69 | 5 (1.0%) | 136 (28.2%) | 0 | 0 | 0 | 563 | 563 |
| IDSA intra-abdominal infection 2010 | 38 (20.2%) | 0 (0.0%) | 1 (0.5%) | 7.44 | 0.41 | 33 (17.6%) | 19 (10.1%) | 0 | 0 | 115 | 166 | 92 |
| ESC/EAS dyslipidaemia update 2025 | 36 (46.1%) | 1 (1.3%) | 1 (1.3%) | 12.65 | 13.20 | 0 (0.0%) | 26 (33.3%) | 0 | 0 | 0 | 37 | 37 |
| ESC endocarditis 2023 | 142 (38.9%) | 1 (0.3%) | 0 (0.0%) | 14.08 | 5.78 | 4 (1.1%) | 131 (35.9%) | 0 | 0 | 0 | 400 | 400 |
| ESC atrial fibrillation 2024 | 76 (30.0%) | 1 (0.4%) | 0 (0.0%) | 19.96 | 8.04 | 1 (0.4%) | 39 (15.4%) | 0 | 0 | 0 | 328 | 328 |
| **OVERALL** | **879 (29.4%)** | **122 (4.1%)** | **22 (0.7%)** | **11.62** | **8.60** | **97 (3.2%)** | **515 (17.2%)** | **1** | **0** | **115** | **2258** | **2184** |

Notes: 122 running-header-like sections are concentrated in ESC ventricular
arrhythmias 2022 (88) and WHO malaria (31). Recommendation detection tags
only 115 units (all in the IDSA 2010 PDF, which uses graded `(A-I)`-style
numbering); 2184 of 2258 phrase-like lines are not contained in a
recommendation-tagged chunk. Candidate-stage duplicates are zero because
`chunk_pages`/`chunk_document` already dedupe by normalized text; this metric
must be rechecked in workspace mode after future regressions. The heading-only
count is 1 (WHO cervical pre-cancer).

## Worst 10 examples (short single-line excerpts)

Severity ranks embedding token cut first, then rerank token/char overage,
then section/quality flags. All examples are normal chunks; page is the
1-based PDF page.

| # | Document | Page | Chunk idx | Type | Embed tok | Cut tok | Rerank tok / chars | Flags | Excerpt (<=70 chars) |
|---|---|---:|---:|---|---:|---:|---:|---|---|
| 1 | WHO advanced HIV | 4 | 3 | normal | 5577 | 5227 | 765 / 7077 | embed cut, rerank tok, rerank chars, section null, huge | `iii Contents Acknowledgements.........................................` |
| 2 | WHO malaria | 3 | 3 | normal | 5236 | 4886 | 802 / 6608 | embed cut, rerank tok, rerank chars, huge | `WHO guidelines for malaria - 10 September 2026 - World Health Organ...` |
| 3 | WHO malaria | 4 | 4 | normal | 5193 | 4843 | 853 / 6717 | embed cut, rerank tok, rerank chars, section null, huge | `5.2.1.4.2 Young children and infants..................................` |
| 4 | ESC endocarditis 2023 | 3 | 8 | normal | 3641 | 3291 | 846 / 5404 | embed cut, rerank tok, rerank chars, section null, huge | `Osteoarticular infective endocarditis-related infections ..... 46 9...` |
| 5 | ESC atrial fibrillation 2024 | 3 | 6 | normal | 3628 | 3278 | 884 / 5414 | embed cut, rerank tok, rerank chars, section null, huge | `ESC Guidelines 7.2.6. Anticoagulation in patients undergoing cathet...` |
| 6 | ESC atrial fibrillation 2024 | 3 | 5 | normal | 3403 | 3053 | 790 / 5112 | embed cut, rerank tok, rerank chars, section null, huge | `Table of contents 1. Preamble ........................................` |
| 7 | ESC endocarditis 2023 | 3 | 7 | normal | 3365 | 3015 | 905 / 5420 | embed cut, rerank tok, rerank chars, section null, huge | `5.5.2. The new 2023 European Society of Cardiology diagnostic algor...` |
| 8 | ESC ventricular arrhythmias 2022 | 3 | 9 | normal | 2824 | 2474 | 838 / 4717 | embed cut, rerank tok, rerank chars, section null, huge | `ESC Guidelines 3999 7.1.1.3.4. Management of patients with haemodyn...` |
| 9 | ESC ventricular arrhythmias 2022 | 3 | 8 | normal | 2735 | 2385 | 795 / 4616 | embed cut, rerank tok, rerank chars, section null, huge | `5.1.4. Genetic testing ...............................................` |
| 10 | WHO advanced HIV | 5 | 4 | normal | 2121 | 1771 | 799 / 4472 | embed cut, rerank tok, rerank chars, huge | `Acknowledgements WHO gratefully acknowledges the contributions of m...` |

## Facts check and baseline interpretation

- Chunker config facts: `CHUNK_MAX_TOKENS=500` default, `CHUNKER_VERSION="2"`,
  `chunk_context_headers=true`, `embedding_include_header=false`,
  `rerank_max_chars=4000`. The chunker clamps `maxTokens` to <=500.
- Embedder limit is **350**, not 512 (`sentence_bert_config.json`), while
  `_tok` estimates tokens as `words / 0.75` (~1.33 tokens/word). This explains
  widespread truncation; chunks permitted at ~500 `_tok` tokens are far above
  the real 350 wordpiece limit.
- Root cause of the extreme chunks is visible in the worst examples: table-of-
  contents lines use long dotted leaders. `_tok` counts a dotted leader as one
  "word", so an entire contents page (e.g. 216 words, `_tok=288`) passes as
  under 500 and is emitted as one chunk, while the real tokenizer counts every
  dot and produces 5577 wordpieces. This is a chunker boundary defect, not a
  tokenizer-audit artifact.
- Rerank limit check is document-only tokens >512 and chars >2000. Because
  CrossEncoder adds query tokens to the 512 budget and `server.py` slices
  documents to 2000 chars, actual truncation is at least the reported 39.7%
  over-limit rate and can be higher.
- Section null is 29.4% overall; the heuristic section reset at page start
  (`split_page`) reproduces on synthetic multi-page input and contributes to
  this rate. Running-header-like sections are 4.1% overall.
- Recommendation detection: `_recommendation_segments` requires numbered
  lines followed by a grade in `(A-I)` style; this reproduces the earlier
  finding that a KDIGO-style `1. ... (1A)` line is not tagged. The 8-doc
  corpus has only IDSA-style detections (115); ESC prose and WHO lines are
  largely untagged (2184 phrase lines undetected).
- Heading-like line heuristics are noisy in both directions; the font proxy
  is a pre-C1 diagnostic and should not be treated as ground truth.
- Test suite: `services/api/tests/test_chunk_audit.py` covers synthetic
  chunks, tokenizer estimate fallback labelling, percentile math, synthetic
  PDF in-memory parse/chunk verbatim checks and workspace MongoDB loading.
  No behavior change to chunker, pipeline, thresholds, verifier, or tests
  unrelated to C0.
