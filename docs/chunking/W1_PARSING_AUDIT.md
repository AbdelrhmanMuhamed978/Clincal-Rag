# W1 Parsing Audit — extraction fidelity on the 6 gold guideline PDFs

**Date:** 2026-12-26
**Scope:** PyMuPDF extraction + `pdf_repair.page_content` / `repair_rows` (the exact
production path in `services/api/app/services/documents.py:54-85`) against raw
PyMuPDF `page.get_text("text")`, on the 6 gold PDFs in `Dr.omnia/` (690 pages).
Dev split only for the gold-snippet check (80 questions, 73 answerable, 82 expected
snippets). Read-only: no repo file, DB or PDF was modified.
**Raw report:** `docs/chunking/w1_parsing_audit.json`

## Method

For every page of every PDF: `raw = page.get_text("text")`; `repaired, blocks =
pdf_repair.page_content(page, vocab)`; `page.find_tables()` + `repair_rows` exactly as
production does. Counted: empty pages, characters, symbol-font substitutions, ligature
fixes, hyphen line-breaks before/after repair, residual control characters, `<`/`>`
counts, table counts/rows/cells fixed, and pages where repaired length differs from raw
by more than ±10/25 % (loss/duplication smoke check). Gold check: normalised
(`chunker.normalize`) dev expected snippet contained in the raw vs repaired page text.

## Results per document

| Document | Pages | Empty pages | Raw chars | Repaired chars | Symbol fixes | Ligatures fixed | Hyphen breaks raw → left | Control raw → left | Tables (pages) | Table rows | Table cells fixed | Suspicious pages |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Surviving Sepsis 2026 | 57 | 0 | 252,214 | 250,752 | 0 | 0 | 833 → 0 | 0 → 0 | 5 (3) | 20 | 0 | 0 |
| KDIGO AKI 2026 (draft) | 499 | 0 | 1,225,020 | 1,222,990 | 0 | 0 | 361 → 0 | 0 → 0 | 121 (108) | 699 | 1 | 0 |
| Pulmonary embolism ESC 2019 | 54 | 0 | 253,511 | 253,399 | 0 | 3 | 2 → 0 | 0 → 0 | 37 (13) | 102 | 0 | 0 |
| ARDS | 11 | 0 | 71,848 | 71,999 | 0 | 181 | 15 → 0 | 1 → 1 | 0 | 0 | 0 | 0 |
| Meningitis IDSA | 18 | 0 | 98,257 | 97,970 | 69 | 238 | 300 → 1 | 20 → 1 | 9 (9) | 34 | 6 | 0 |
| VAP IDSA | 51 | 0 | 334,691 | 332,985 | 0 | 542 | 1,327 → 0 | 0 → 0 | 16 (4) | 30 | 0 | 0 |
| **Total** | **690** | **0** | **2,235,541** | **2,230,095** | **69** | **964** | **2,838 → 1** | **21 → 2** | **188 (137)** | **885** | **7** | **0** |

`<`/`>` symbol repairs: meningitis `lt` 0 → 13, `≥` 0 → 13 (all 69 symbol fixes are in
that one PDF, via the `MathTechnicalP01` / `Universal-GreekwithMathPi` font map).
No page lost or duplicated text (0 pages outside the ±10/25 % length band; repaired
total is 0.24 % shorter than raw, which is the hyphen/space normalisation).

## Gold-snippet containment (dev split, 82 expected snippets)

| Check | Snippets |
|---|---:|
| Contained in repaired page text | **71 / 82** |
| Contained in raw page text | 57 / 82 |
| In raw but not repaired | 2 |
| In neither | 9 |

The repair improves snippet fidelity by +14 snippets (ligature, hyphen and symbol fixes
make the text match). The 11 misses are all table content, not character loss:

- **9 "neither"**: table-row snippets (e.g. AKI stage rows `C3 | ≥3.0 times baseline…`,
  MEN-13, PE-06, PE-07, AKI-27). They live in the separate `tables` channel
  (`page.find_tables()` → `repair_rows`), not in body page text.
- **2 "in raw but not repaired"**: table-layout pages (PE-14 p.23, SPAN-13 p.18) where
  the column-aware block sort puts another cell's text between two lines of the same
  table cell; the characters are present, only the reading order is interleaved.

## Residual defects (do not change chunk text materially)

| Where | Text | What |
|---|---|---|
| ARDS p.11 (references) | `(\x013 ml/kg)` | control byte `\x01` in a reference; should read `≤3 ml/kg` (font not in the symbol map) |
| Meningitis p.1 (footer) | `\x02 2004 by the Infectious Diseases Society…` | control byte `\x02`; should read `© 2004` |
| Meningitis p.10 (table cell) | `chlor-\nβ-Lactamase positive` | hyphen kept because the next line starts with `β` (not `[A-Za-z0-9(]`); a compound, arguably correct |

## Verdict

Production parsing is faithful on this corpus: no empty pages, no block loss, all
symbol/ligature/hyphen repairs land, 188 tables recovered, and repaired page text
matches more dev gold snippets than raw extraction. The only text-changing defects left
are 2 control characters in boilerplate/reference text and 1 table-cell hyphen; none
affects a recommendation. **No parsing fix is required before W2/W3/W4.**
