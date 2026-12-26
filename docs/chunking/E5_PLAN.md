# E5 plan — dev-only synthetic screening questions (6-PDF corpus)

**Status:** draft plan, 2026-12-26. Not executed yet: no gold edits, no synthetic questions
generated, no `DECISION.md` update. `DECISION.md` stays provisional until E5 finishes.
**Scope:** existing 6 gold PDFs and current S2 structured index (2,396 units); **skip the
40-PDF `data/real-eval` set for now** (old corpus/index, assistant-drafted labels; see
`E5_PREP_QUESTION_SET.md`). Keep the **34-question test split frozen** (never add to it, never
tune on it, never score it without `--final` + explicit owner approval).

## 1. Goal and size

E4 rule: if the paired bootstrap 95% CI half-width for the decision metric exceeds 6.0 pp,
the candidate is not eligible yet and E5 synthetic screening must run before deciding. Current
`qwen3_embedding_0_6b` vs `pubmedbert_msmarco` pre-rerank R@10 on dev: +9.59 pp, CI
[+2.74, +17.81] pp, half-width 7.53 pp (n=73 answerable; 8 gained, 1 lost).

**Add ~60 dev-only questions on the existing 6 PDFs:**
- **52 answerable** synthetic questions (tagged `source="synthetic"`) spread across the 6
  guidelines, with expected document/page/snippet from the S2 units.
- **8 harder in-domain-sounding OOC** questions (tagged `source="synthetic"`), plausible
  clinical/ICU questions whose answers are **not** in the 6 PDFs (no expected units).

Resulting dev set: 73 + 52 = **125 answerable**, 7 + 8 = **15 OOC**, 140 total (existing 80
human-curated + 60 synthetic). Under the current discordance (sd 0.338, diff 9.59 pp), n=125
answerable gives an expected normal-approx half-width ≈ 5.9 pp (from 7.53 pp). This is close
to the 6.0 pp threshold; if the actual paired bootstrap half-width after generation is still
>6.0 pp, add a top-up batch of answerable questions (see §6). If a safer margin is wanted up
front, extend to 68–75 answerable (i.e. ~68–75 total new incl. OOC); the requested ~60 total
(52 answerable + 8 OOC) is the minimum first batch.

**Important:** synthetic items are for E5 **screening only**, labelled `source="synthetic"`,
reported separately, never mixed into human-reviewed headline metrics. Final adoption still
requires human-reviewed confirmation and the frozen test split.

## 2. Question schema and split discipline

Append to `docs/chunking/bakeoff_gold.json` (later, when executing), keeping existing fields:
`id`, `topic`, `question`, `answerable`, `needsTable`, `numeric`, `spansPages`, `expected`
(`documentId`, `page`, `textHash`, `text`), `reviewer`, `split`.

New fields for new items only:
- `"source": "synthetic"` (existing 114 items have no `source` field; treat as human-curated).
- `"generation": {"generator": "<model/version>", "prompt_version": "e5-v1", "source_unit_ids": [...], "created": "2026-12-27"}` (optional metadata; do not leak secrets).
- `"split": "dev"` explicitly on every new item.
- IDs: `E5-A01` … `E5-A52` (answerable), `E5-O01` … `E5-O08` (OOC). Do **not** rerun
  `assign_splits` (it would reshuffle existing questions); append with explicit `split="dev"`.
- `reviewer`: empty until human spot-check; fill for reviewed items.

**Test split guard:** do not edit any of the 34 `split="test"` questions; verify after append
that test counts are unchanged (31 answerable, 3 OOC; 7 table, 8 numeric, 4 spans) and all
new items are `split="dev"`.

## 3. Composition of the 52 answerable questions

Stratify across the 6 PDFs and unit types so the set is not dominated by one guideline/section:

| Guideline (6 gold PDFs) | Target answerable | Notes |
| --- | ---: | --- |
| Surviving Sepsis Campaign 2026 | 10 | recommendations, numeric thresholds/fluid/vasopressor, tables |
| ARDS (ATS/ESICM/SCCM) | 9 | ventilation targets, tables, numeric (tidal volume, plateau pressure) |
| KDIGO 2026 AKI/AKD draft | 9 | staging/creatinine/urine output, dosing, tables |
| VAP IDSA | 8 | antibiotic duration/selection, tables/numeric |
| Meningitis IDSA | 8 | dexamethasone timing/dosing, empiric therapy, spans pages |
| Pulmonary Embolism ESC 2019 | 8 | risk stratification, thrombolysis, tables/numeric |
| **Total** | **52** | |

Tag targets (approximate, comparable to current dev tags 19 table / 16 numeric / 9 spans):
**≥18 table-tag**, **≥16 numeric-tag**, **≥8 spans-pages-tag** (questions can carry multiple
tags). Include multi-unit/synthesis questions (answer requires combining 2 recommendations or
a recommendation + table), not only single-sentence lookups. Avoid questions whose answer is
only a heading or front-matter/non-evidence unit.

Generation prompts (LLM when available, e.g. MedGemma endpoint or other approved generator;
otherwise controlled templates for table/numeric items):
- Provide the source unit text + header/page/section; ask for one clinician-style question
  that is fully answerable from that unit, with a short verbatim answer snippet and the
  page/unit reference.
- Do not copy the question from a heading; avoid yes/no questions; avoid questions answerable
  by the question text alone; prefer numeric/threshold/dosing/timing/table questions.
- Require the answer snippet to be verbatim contiguous text from the unit (the existing gold
  match rule uses `textHash` prefix + normalized snippet matching in unit/page text).
- For table units, require the question to reference the table content and the expected
  snippet to be a table row/cell text present on the page.

## 4. Design of the 8 harder in-domain-sounding OOC questions

Purpose: stress the OOC gate with questions that sound like ICU/clinical guideline questions
and share vocabulary with the 6 PDFs, but whose answers are **not** in the corpus (current 7
OOC max cosine 0.5801; harder OOC should probe near/above that, ideally approaching the
answerable range 0.58–0.65, so the cosine floor's brittleness is actually tested).

Candidate topic archetypes (verify each against all 6 PDFs before accepting):
- pediatric/adolescent septic shock fluid bolus or vasopressor dosing (not covered by the
  adult SSC 2026 text);
- pregnancy/lactation critical illness: antibiotic dosing or thromboprophylaxis in pregnancy;
- thyroid storm management (thionamides, iodine, beta-blockade);
- pheochromocytoma preoperative alpha-blockade;
- malignant hyperthermia / dantrolene dosing;
- serotonin syndrome / neuroleptic malignant syndrome management;
- alcohol withdrawal benzodiazepine protocol in ICU;
- post-transplant immunosuppression or febrile neutropenia empiric therapy.

Harder-OOC acceptance checks:
1. **Not answerable from the 6 PDFs:** manual/source search across all 6 documents + check
   that no expected unit matches; flag if any guideline contains a direct answer.
2. **In-domain-sounding:** uses ICU/clinical terminology and guideline-question phrasing; not
   a trivially unrelated question.
3. **Hardness diagnostics (report, not hard gate):** max Qwen3 cosine, max BM25, max bge
   rerank score; aim for cosine ≥ current OOC max 0.5801 (and if possible >0.60), BM25 near
   answerable range, bge max score > current OOC max 0.0488. If an OOC question is too easy
   (very low cosine/BM25), revise it; if it looks answerable, replace it.
4. **No expected units** (`expected: []`), `answerable: false`.

## 5. Validation pipeline (before any evaluation)

Write a Temp validation script (not a repo edit; no DB writes) that checks every new item:
1. **Schema/IDs:** unique IDs, `split="dev"`, `source="synthetic"`, required fields; test
   split byte-identical; existing dev items unchanged.
2. **Gold grounding (answerable):** `match_expected_units` returns ≥1 unit for every expected
   entry; `documentId` exists; `page` matches unit page range; `textHash`/snippet matches the
   repaired page/unit text; snippet is verbatim contiguous; tags consistent with unit type
   (table unit for table-tag items; numeric values present for numeric tag).
3. **OOC:** no expected units; no answer found by source-text search for key terms/numbers;
   `answerable=false`.
4. **Duplicates/leakage:** normalized question text and embedding similarity vs existing 114
   questions; reject near-duplicates (>0.92 cosine or high token overlap); reject questions
   that copy the answer snippet verbatim or are answerable from the question alone.
5. **Difficulty/diagnostics:** report per-item max cosine/BM25/bge score (cached/offline
   scoring on the 6-PDF index) and the new OOC vs answerable score distributions; compare to
   current margins (bge gate 0.15: OOC max 0.0488, answerable min 0.2422; cosine floor 0.61:
   OOC max 0.5801, answerable min 0.6244).
6. **Human review:** human spot-check ~10–20% of answerable synthetic items (6–10 items) plus
   **all 8 OOC** by a domain reviewer; fill `reviewer`; fix/replace rejected items. Keep
   `source="synthetic"` on all.

## 6. Evaluation protocol (after validation)

1. Build the expanded dev gold = original 80 + 60 synthetic (all `split="dev"`); keep test
   frozen. Run the same structured-header pre-rerank RRF evaluation for
   `pubmedbert_msmarco` and `qwen3_embedding_0_6b` (same harness/config; query embeddings only
   for new questions; no re-index).
2. Report **three views separately**:
   - original human-curated dev (80; unchanged baseline),
   - synthetic-only dev (60; labelled `source=synthetic`),
   - combined dev (140; screening view).
3. Paired bootstrap 10,000 resamples, seed 20261221, qwen3 vs pubmedbert pre-rerank R@10:
   diff, 95% CI, half-width, gained/lost. **E5 screening target:** combined-dev paired CI
   half-width **< 6.0 pp**. Report synthetic-only half-width too.
4. Recalibrate OOC gates on the expanded dev (15 OOC, including the 8 harder OOC):
   - bge max-rerank gate threshold (current 0.15) — report new OOC max / answerable min /
     gap / margins / plateau / false-reject / OOC false top-5;
   - Qwen3 cosine floor (current 0.61) — same margin report; expect the harder OOC to shrink
     or invert the current 0.044 gap (document it);
   - if gates are recalibrated, record old and new thresholds; never reuse a threshold from
     the old 7-OOC set without reporting the new OOC max/answerable min.
5. **Top-up rule:** if combined-dev paired CI half-width is still >6.0 pp after 52 answerable
   additions (or if OOC gate margins collapse), add another batch of answerable dev questions
   (target 60–75 answerable total new, i.e. up to n≈148 answerable) or promote human-reviewed
   questions; re-run the same protocol. Do not touch the test split.
6. **Decision boundary:** E5 results are screening evidence only. If qwen3 passes the E5
   screening, record the result in `DECISION.md` as E5 outcome (clearly labelled synthetic,
   separate from human-reviewed headline metrics), then confirm the final choice on the
   human-reviewed dev and frozen test splits (`--final` + explicit owner approval) before any
   production config/re-index.

## 7. Deliverables / files (when executed later)

- `docs/chunking/bakeoff_gold.json` — append 60 dev-only items (52 answerable + 8 OOC) with
  `source="synthetic"`; test split untouched.
- Temp generation/validation scripts + `e5_validation.json`, `e5_paired_results.json`.
- `docs/chunking/E5_RESULTS.md` — composition, validation results, diagnostics, paired CI,
  gate-margin report, separate human/synthetic views.
- `DECISION.md` — only after E5 finishes, append E5 outcome; until then keep provisional.
- `docs/STATE.md` — update after execution.

## 8. Non-goals / constraints

- Do not use `data/real-eval` 40-PDF corpus for this batch.
- Do not modify the 34-question test split, production defaults, `server.py`, registry, or
  re-index MongoDB.
- Do not mix `source="synthetic"` items into human-reviewed headline metrics; label them in
  every table/report.
- No patient data; research-only evaluation.
- `DECISION.md` remains provisional until E5 completes and the owner reviews the numbers.
