# Chunk quality baseline v3 (structure_v3 audit, Task 2)

Generated 2026-12-20 from `scripts/chunk_audit.py` (mode `pdf`, 6 ICU PDFs,
690 text-bearing pages, chunker version 3, strategy `structure_v3`,
`chunk_target_tokens=220`, `embedding_include_header=false`,
`embedding_header_content=basic`, parent expansion off). This measures the
units produced by the deterministic parser + structure-first chunker; no
semantic/LLM enrichment was used and no database rows or files were modified.
No chunker fixes were applied in this task.

## Source and method

- The same 6 ICU guideline PDFs used for the C4 bake-off were parsed and
  chunked in memory by `build_document_from_pages` (PDF audit mode), which
  replicates `services/api/app/services/documents.py` and
  `chunk_document` (plan defaults, context headers). Only the six PDFs were
  passed with explicit `--pdf` flags; the downloads folder also contains
  other guidelines that are not part of this baseline.
- Chunk text is always the verbatim normalized text emitted by the chunker;
  the report stores only counts and <=70-character single-line excerpts.
- Embedder tokenizer: real `AutoTokenizer("pritamdeka/S-PubMedBert-MS-MARCO")`.
  Real limit **350** from `sentence_bert_config.json` (verified, not an
  estimate).
- Reranker tokenizer: real `AutoTokenizer("BAAI/bge-reranker-large")`;
  512-token limit from `services/inference/server.py`
  (`CrossEncoder(max_length=512)`). Rerank inputs are also sliced to 2000
  characters in `server.py`.
- Counts use `add_special_tokens=True, truncation=False`. No estimate fallback
  was active in this run (`"estimated": false`).
- Definitions carried over from BASELINE_v2: embedding input is
  `chunker.embedding_input(chunk, include_header=false)` (truncated when
  tokens > 350). Rerank input is stored `embeddingText`, else
  `chunker.embedding_text(chunk)` (over-limit when document tokens > 512 or
  chars > 2000). `tiny`: raw chunk text < 40 wordpiece tokens. `huge`:
  embedding input > 500 tokens (`chunk_max_tokens`). `heading-only`:
  `len(text.strip()) < 80` and `chunker.is_heading(text.strip())`. Duplicate:
  normalized-whitespace text already seen (within document for per-doc rows;
  across all documents for OVERALL). `section null`: missing/empty `section`.
  `section running-header`: matches detected boilerplate keys or
  copyright/URL/download/page-number/journal-header patterns. `section
  sentence-like`: > 8 words, > 80 chars, terminal `.!?;`, recommendation
  phrasing, or >= 5 words starting with a sentence opener. `rec units
  detected`: unique `(page, recommendation id)` on chunks tagged by the
  chunker. `rec phrase lines`: source page lines matching the phrase regex
  (`we recommend`, `we suggest`, `should be`, `is/are recommended`,
  `recommended for`, `suggest that`); undetected means the line is not
  contained in any recommendation-tagged chunk for that page.
- New Task 2 definitions (all additive in the audit script; no chunker or
  policy change):
  - `SectionPath empty (%)`: `chunk['sectionPath']` is absent, empty, or has
    only blank entries. For v3 units this is the structural analogue of
    `section null`.
  - `Rec units`: embeddable units with `unitType=rec` or a recommendation
    id/grade, grouped by `chunk['gradeSystem']` (`idsa`, `kdigo`, `ssc`,
    `esc`, `generic`, `unset`).
  - `Embed over limit`: embedding input tokens > 350 (must be 0 for v3).
  - `Rerank over limit (%)`: rerank input > 512 tokens or > 2000 chars.
  - `Rec units without grade` / `Non-rec gradeMissing`: `flags.gradeMissing`
    split by whether the unit is a recommendation unit.
  - Non-evidence categories: deterministic
    `app/rag/evidence_eligibility.py` classifier (`cover`, `toc`,
    `references`, `acknowledgements`, `abbreviations`, `index`). Tables are
    never classified as non-evidence. These are **audit counts only** in this
    task; the classifier is not wired into indexing or retrieval yet (Task 3).
  - `headingUncertain`: `chunk['flags']['headingUncertain']`.
  - Full definitions are stored in the JSON report under `definitions`.
- `font-size heading proxy` is a diagnostic only (body-size mode; line
  size > ~1.15x body or bold enlarged short line).

Reproduce (PowerShell, paths relative to repo root):

```powershell
.\services\api\.venv\Scripts\python.exe scripts\chunk_audit.py `
  --pdf <ARDS.pdf> --pdf <KDIGO-AKI.pdf> --pdf <meningitis.pdf> `
  --pdf <PE-ESC-2019.pdf> --pdf <SSC-2026.pdf> --pdf <VAP-IDSA.pdf> `
  --chunker-strategy structure_v3 --json <report.json>
```

## Corpus

| Short name | File | Pages (with text) |
|---|---|---:|
| ARDS | `ARDS.pdf` | 11 (11) |
| KDIGO AKI/AKD | `KDIGO-2026-AKI-AKD-Guideline-Public-Review-Draft-March-2026.pdf` | 499 (499) |
| Meningitis IDSA | `meningitis IDSA.pdf` | 18 (18) |
| PE ESC 2019 | `pulmonary embolism ESC 2019.pdf` | 54 (54) |
| SSC 2026 | `Surviving-Sepsis-Campaign_international-guidelines-for-management-of-sepsis-and-septic-shock-2026_Intensive-Care-Med.pdf` | 57 (57) |
| VAP IDSA | `VAP. IDSA.pdf` | 51 (51) |

Total: 4203 stored units = 2973 embeddable units (2305 normal / 157 table /
511 rec) + 1230 parent units (stored, not embedded or reranked).

## Chunks, token lengths and truncation

Embed tokens are `min / median / p90 / max` of the embedding input. Cut
values are `max(0, tokens - 350)`. Rerank over-limit = document input exceeds
512 tokens or 2000 chars.

| Document (pages) | Chunks | Normal / table / rec | Embed tokens (min/p50/p90/max) | Embed >350 (%) | Avg cut all / truncated | Rerank >512 tok (%) | Rerank >2000 chars (%) | Rerank over limit (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ARDS (11) | 116 | 90 / 0 / 26 | 11 / 194.5 / 263 / 298 | 0 (0.0%) | 0.0 / 0.0 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| KDIGO AKI/AKD (499) | 1492 | 1207 / 126 / 159 | 3 / 196 / 270 / 340 | 0 (0.0%) | 0.0 / 0.0 | 2 (0.1%) | 1 (0.1%) | 3 (0.2%) |
| Meningitis IDSA (18) | 136 | 90 / 7 / 39 | 17 / 182.5 / 294 / 340 | 0 (0.0%) | 0.0 / 0.0 | 1 (0.7%) | 2 (1.5%) | 3 (2.2%) |
| PE ESC 2019 (54) | 488 | 285 / 20 / 183 | 3 / 89 / 259 / 300 | 0 (0.0%) | 0.0 / 0.0 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| SSC 2026 (57) | 347 | 281 / 4 / 62 | 3 / 205 / 274 / 300 | 0 (0.0%) | 0.0 / 0.0 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| VAP IDSA (51) | 394 | 352 / 0 / 42 | 15 / 223 / 273 / 300 | 0 (0.0%) | 0.0 / 0.0 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| **OVERALL (690)** | **2973** | **2305 / 157 / 511** | **3 / 197 / 270 / 340** | **0 (0.0%)** | **0.0 / 0.0** | **3 (0.1%)** | **3 (0.1%)** | **6 (0.2%)** |

Units over the embedder limit are **0 in every document** (goal met; v2 was
43.2%). Only 6 units exceed a rerank limit: 3 KDIGO units (two tables at
340 tokens/584 and 333 tokens/582, plus one 1203-char table) and 3
meningitis units (including p9 at 324 tokens/517 and p1 at 340
tokens/2050 chars). All other units are within both limits.

## Section quality, headings, recommendation detection and chunk hygiene

Heading-like lines use `chunker.is_heading`, which is permissive; compare it
with the independent font-size proxy per page. `SectionPath empty` is
reported next to `Section null` because v3 stores the heading path as a list.

| Document | Section null (%) | SectionPath empty (%) | Section running-header (%) | Section sentence-like (%) | Heading-like lines/page | Font-size heading proxy/page | Tiny <40 tok (%) | Huge >500 tok (%) | Heading-only | Duplicates | Rec units detected | Rec phrase lines | Phrase lines undetected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ARDS | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 12.73 | 5.73 | 21 (18.1%) | 0 (0.0%) | 1 | 0 | 26 | 13 | 5 |
| KDIGO AKI/AKD | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 8 (0.9%) | 3.07 | 3.66 | 137 (9.2%) | 0 (0.0%) | 4 | 0 | 141 | 304 | 250 |
| Meningitis IDSA | 14 (10.3%) | 14 (10.3%) | 0 (0.0%) | 5 (3.7%) | 4.28 | 2.22 | 18 (13.2%) | 0 (0.0%) | 0 | 0 | 39 | 37 | 31 |
| PE ESC 2019 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 10.04 | 1.96 | 159 (32.6%) | 0 (0.0%) | 2 | 0 | 183 | 157 | 31 |
| SSC 2026 | 1 (0.3%) | 1 (0.3%) | 0 (0.0%) | 0 (0.0%) | 2.77 | 1.95 | 26 (7.5%) | 0 (0.0%) | 3 | 0 | 62 | 59 | 59 |
| VAP IDSA | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 3.98 | 2.04 | 14 (3.6%) | 0 (0.0%) | 0 | 0 | 30 | 155 | 118 |
| **OVERALL** | **15 (0.5%)** | **15 (0.5%)** | **0 (0.0%)** | **18 (0.6%)** | **3.85** | **3.26** | **375 (12.6%)** | **0 (0.0%)** | **10** | **23** | **481** | **725** | **494** |

Notes:
- `Section null` and `SectionPath empty` coincide in this corpus: 14
  meningitis units on p2 (page-start units whose heading was not recovered)
  and 1 SSC unit on p1. Every other unit has a non-empty heading path.
- No unit has a running-header section (v2: 4.1%). Sentence-like sections
  are 18 units (0.6%), concentrated in KDIGO (8) and meningitis (5).
- `Tiny <40 tok` is 12.6% overall (v2: 3.2%). Most are KDIGO recommendation
  fragments (split Practice Points / recommendation continuations) and PE
  ESC recommendation table rows (PE alone is 32.6%). No fix in this task.
- `Duplicates` are 0 within every document; the 23 overall are identical
  units repeated across documents (e.g. shared boilerplate).
- `Rec units detected` (481) is the existing unique `(page, recommendation
  id)` count; the unit-level count is 511 (see next table). The gap comes
  from rec units that share a page and have no distinct recommendation id
  (KDIGO 18, VAP 12).
- Phrase lines undetected are 494 of 725 (68.1%) versus 2184 of 2258
  (96.7%) in v2. 231 phrase lines (31.9%) are now covered by a
  recommendation-tagged unit.

## Recommendation adapter coverage, limits and grade flags

Adapter counts come from `chunk['gradeSystem']` on embeddable recommendation
units.

| Document | Rec units | IDSA | KDIGO | SSC | ESC | Generic | Unset | Embed over limit | Rerank over limit (%) | Rec units without grade | Non-rec gradeMissing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ARDS | 26 | 0 | 0 | 0 | 0 | 26 | 0 | 0 | 0 (0.0%) | 26 | 0 |
| KDIGO AKI/AKD | 159 | 0 | 159 | 0 | 0 | 0 | 0 | 0 | 3 (0.2%) | 124 | 0 |
| Meningitis IDSA | 39 | 39 | 0 | 0 | 0 | 0 | 0 | 0 | 3 (2.2%) | 0 | 0 |
| PE ESC 2019 | 183 | 0 | 0 | 0 | 0 | 183 | 0 | 0 | 0 (0.0%) | 183 | 0 |
| SSC 2026 | 62 | 0 | 0 | 62 | 0 | 0 | 0 | 0 | 0 (0.0%) | 0 | 0 |
| VAP IDSA | 42 | 0 | 0 | 42 | 0 | 0 | 0 | 0 | 0 (0.0%) | 0 | 0 |
| **OVERALL** | **511** | **39** | **159** | **104** | **0** | **209** | **0** | **0** | **6 (0.2%)** | **333** | **0** |

Notes:
- Adapter coverage: `idsa` 39 (meningitis only), `kdigo` 159 (KDIGO only),
  `ssc` 104 (SSC 62 + VAP 42), `generic` 209 (ARDS 26 + PE ESC 183). The
  `esc` adapter detects **0** units: the ESC PE recommendations are matched
  by the generic sentence adapter, so their Class/Level grading is not
  captured (`gradeSystem=generic`, `grade=""`). No `unset` recommendation
  units exist.
- `gradeMissing` (333) occurs **only on recommendation units**: 511 rec
  units minus 178 with a non-empty grade = 333, and 0 non-recommendation
  units carry the flag. By adapter: ARDS generic 26/26 ungraded, KDIGO
  kdigo 124/159 ungraded (35 graded, e.g. "2B"), PE ESC generic 183/183
  ungraded, meningitis IDSA 0/39 ungraded, SSC 0/62 ungraded, VAP 0/42
  ungraded. The ungraded KDIGO units are mostly Practice Points and
  recommendations whose grade is absent from the source text; the ungraded
  generic units include non-recommendation prose matched by the generic
  trigger regex (e.g. PE preamble sentences and ARDS TOC/overview lines),
  which is a separate adapter-precision issue to review later.

## Non-evidence candidates (Task 3 classifier counts, audit only)

Deterministic `app/rag/evidence_eligibility.py` labels per embeddable unit.
Tables are never labelled non-evidence. **No indexing/retrieval policy is
applied in this task**; these are the counts that Task 3 will filter.

| Document | Eligible | Non-evidence total (%) | Cover | TOC | References | Acknowledgements | Abbreviations | Index |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ARDS | 66 | 50 (43.1%) | 0 | 9 | 32 | 9 | 0 | 0 |
| KDIGO AKI/AKD | 1139 | 353 (23.7%) | 5 | 22 | 322 | 2 | 2 | 0 |
| Meningitis IDSA | 108 | 28 (20.6%) | 1 | 0 | 26 | 1 | 0 | 0 |
| PE ESC 2019 | 456 | 32 (6.6%) | 16 | 0 | 2 | 12 | 2 | 0 |
| SSC 2026 | 338 | 9 (2.6%) | 1 | 0 | 0 | 8 | 0 | 0 |
| VAP IDSA | 289 | 105 (26.6%) | 1 | 0 | 99 | 5 | 0 | 0 |
| **OVERALL** | **2396** | **577 (19.4%)** | **24** | **31** | **481** | **37** | **4** | **0** |

Notes:
- References are the largest group (481): KDIGO p392-499 (322 units), VAP
  p44-51 (99), ARDS p8-11 (32), meningitis p16-18 (26), PE p54 (2, ESC
  numbered style). SSC 2026 has no reference list in the PDF (it ends with
  author details/affiliations), so 0.
- TOC/front matter: ARDS p1 contents (9 units), KDIGO p2-9 contents/list of
  tables (22). Cover/front-matter units (24) are title pages, mastheads,
  preambles, copyright/correspondence blocks (PE 16, KDIGO 5, others 1 each).
- Acknowledgements (37) cover author/committee lists, affiliations,
  conflict-of-interest/disclosure blocks and reviewer society lists.
- Abbreviations lists: KDIGO p10-11 (2), PE p3 (2). Index: 0 (no PDF has an
  index page).
- The classifier is deterministic and tested on synthetic pages in
  `services/api/tests/test_evidence_eligibility.py`, including a
  false-positive test that a recommendation table with page numbers stays
  eligible.

## headingUncertain and gradeMissing findings

- `headingUncertain` is implemented (`app/rag/chunk_units.py` lines 469-477,
  propagated at lines 254, 808, 941, 1131) but is **0 in every document**
  (and in every bake-off strategy). Code path: with font metadata
  (`has_font_data=True`) it sets `uncertain=True` only when
  `structure.heading_level(style, body_size)` returns a level **and**
  `float(style.get("size") or 0) <= 0`. `_style_heading_level` returns
  `None` when `size <= 0`, so only the numbered/all-caps heading paths can
  satisfy it, and only if a line is aligned to a style record whose size is
  missing/0 while the page still has some font metadata. With no font
  metadata at all (`has_font_data=False`) the text-heuristic fallback sets
  `uncertain=True` for every heuristic heading. All six PDFs have complete
  per-line font sizes, so neither condition occurs and the flag is never
  raised. It is therefore "implemented but effectively unreachable on
  normal PDFs", not dead code; the 0 does not mean headings are certain.
- `gradeMissing` (333) is implemented at `chunk_units.py:868` and is set only
  for adapter-matched recommendation units whose grade is empty. All 333 are
  real recommendation units lacking a grade; **0 non-recommendation units**
  carry the flag. Per document: ARDS 26 (generic, all ungraded), KDIGO 124
  of 159 (kdigo; 35 graded), PE 183 (generic, all ungraded), meningitis 0,
  SSC 0, VAP 0. Some generic matches are non-clinical/preamble sentences
  (e.g. ARDS "Overview Introduction Methods..." TOC-like lines, PE
  "Guidelines and their recommendations should facilitate decision making"),
  so "real recommendation without grade" is 333 by unit type, but a manual
  review of generic adapter precision is still advisable.

## Worst 10 examples (short single-line excerpts)

Severity ranks embedding token cut first, then rerank token/char overage,
then section/quality flags. All examples are embeddable units (no parent);
page is the 1-based PDF page. No example has an embedding token cut.

| # | Document | Page | Chunk idx | Type | Embed tok | Cut tok | Rerank tok / chars | Flags | Excerpt (<=70 chars) |
|---|---|---:|---:|---|---:|---:|---:|---|---|
| 1 | KDIGO AKI/AKD | 320 | 1732 | table | 340 | 0 | 584 / 1203 | rerank_tokens>512 | `Table (page 320) \| \| \| \| \| \| \| \| \| CRRT key \| \| Operational definit...` |
| 2 | KDIGO AKI/AKD | 194 | 1389 | table | 333 | 0 | 582 / 1785 | rerank_tokens>512 | `Table (page 194) Infection \| World region where prevalent \| Common...` |
| 3 | Meningitis IDSA | 9 | 112 | normal | 324 | 0 | 517 / 1564 | rerank_tokens>512 | `Age <1 month Streptococcus agalactiae, Escherichia coli, Listeria A...` |
| 4 | Meningitis IDSA | 2 | 30 | normal | 39 | 0 | 56 / 170 | section_missing, tiny | `(e.g., mass lesion, stroke, and focal infection), an immunocompromi...` |
| 5 | SSC 2026 | 1 | 126 | normal | 28 | 0 | 72 / 184 | section_missing, tiny | `Intensive Care Med https://doi.org/10.1007/s00134-026-08361-1` |
| 6 | Meningitis IDSA | 1 | 24 | normal | 340 | 0 | 464 / 2050 | rerank_chars>2000, section_missing | `OBJECTIVES The objective of these practice guidelines is to provide...` |
| 7 | KDIGO AKI/AKD | 39 | 928 | recommendation | 33 | 0 | 64 / 225 | section_sentence_like, tiny | `(HVHF) compared with standard CRRT dose-intensity for critically il...` |
| 8 | KDIGO AKI/AKD | 37 | 905 | recommendation | 29 | 0 | 59 / 207 | section_sentence_like, tiny | `system inhibitors (RASi) to prevent AKI in adults having elective m...` |
| 9 | KDIGO AKI/AKD | 36 | 904 | recommendation | 24 | 0 | 53 / 197 | section_sentence_like, tiny | `system inhibitors (RASi) before procedures with iodinated radiocont...` |
| 10 | Meningitis IDSA | 15 | 123 | recommendation | 18 | 0 | 45 / 170 | section_sentence_like, tiny | `Criteria for outpatient antimicrobial therapy in patients with bact...` |

## Facts check, v3 goal check and baseline interpretation

- v3 goals from Prompt A:
  - `section-None < 5%`: **PASS** — 0.5% (15 of 2973 units; meningitis 10.3%
    is the only document above 1%).
  - `0 units over embedder limit`: **PASS** — 0 of 2973 (max embedding input
    340 tokens, limit 350).
- Rerank over-limit is 0.2% (6 units), down from 39.7% in v2.
- Recommendation detection improved substantially (511 rec units vs 115 in
  v2; 231 of 725 phrase lines detected vs 74 of 2258) but 494 phrase lines
  (68.1%) remain undetected, mainly KDIGO (250), VAP (118), SSC (59),
  meningitis (31), PE (31).
- Adapter gap: `esc` adapter detects 0 units on the ESC PE guideline; PE
  recommendations fall back to the generic adapter with no grade. The
  KDIGO 124 ungraded units are mostly Practice Points/ungraded
  recommendations, not a parser failure.
- Non-evidence text is still indexed at candidate level: 577 embeddable
  units (19.4%) are TOC, front matter, references, acknowledgements or
  abbreviations. Task 3 adds `NON_EVIDENCE_POLICY` (default `exclude`) and
  the `evidenceEligible`/`nonEvidenceType` labels; no policy is applied in
  Task 2.
- Tiny units increased to 375 (12.6%), dominated by KDIGO recommendation
  fragments and PE recommendation table rows; no fix in this task.
- The heading-like heuristic (3.85/page) and font-size proxy (3.26/page) are
  both noisy diagnostics, not ground truth.
- Test suite: `services/api/tests/test_chunk_audit.py` (7 tests, including a
  synthetic Task 2 rows test) and
  `services/api/tests/test_evidence_eligibility.py` (14 synthetic tests).
  No behavior change to chunker, pipeline, thresholds, verifier, or tests
  unrelated to Task 2.
