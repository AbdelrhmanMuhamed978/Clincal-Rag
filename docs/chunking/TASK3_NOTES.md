# Task 3 notes — non-evidence eligibility, filter and backfill

Status: implementation and dev-split measurements complete (2026-12-20/21).
Evidence is **live Colab backend only** (PubMedBERT embeddings +
bge-reranker-large, S2 `structure_v3`, `EMBEDDING_INCLUDE_HEADER=false`,
target 220 tokens, parent expansion off). The offline proxy was not used for
any number or decision in this task; if it is run for smoke tests it is
labelled "proxy, not for decisions". No migration and no `--apply` was run
against any real database. The test split was not touched (dev only, no
`--final`).

## 1. What changed

- **Labels at chunking time.** Every stored chunk carries `evidenceEligible`
  (bool) and `nonEvidenceType` (string or null), assigned by the
  deterministic classifier in `app/rag/evidence_eligibility.py`. The v2
  chunker output stays byte-identical to the golden fixture; v2 documents are
  labelled in `chunk_document` after `chunk_pages`, v3 inside `chunk_pages`.
- **`excludePages` guard.** A plan's `excludePages` entries are kept only when
  at least two independent recommendation adapters match the page text, or
  when `planSource == "manual"` (human decision). Rejected entries are logged
  (`exclude_pages_guard_kept`). This stops a single false-positive adapter
  match from deleting a real recommendation page.
- **Policy setting.** `NON_EVIDENCE_POLICY` = `exclude` (default),
  `index_but_filter`, or `include` (documented in `.env.example`, Tier 1 in
  `test_env_example.py`).
  - `exclude`: non-evidence chunks are not embedded; indexing clears stale
    embeddings on previously indexed non-evidence rows.
  - `index_but_filter`: all chunks are embedded but retrieval filters them.
  - `include`: all chunks are embedded and retrievable (diagnostic mode).
- **Retrieval filter uses explicit boolean equality.** Under `exclude` and
  `index_but_filter` both search paths filter on `evidenceEligible: true`:
  the `$vectorSearch` filter contains `"evidenceEligible": true`, and the
  Atlas Search compound filter contains
  `{"equals": {"path": "evidenceEligible", "value": true}}`. The previous
  `mustNot` clause was removed. Nothing relies on `$ne` matching a missing
  field in Atlas. The text index maps `evidenceEligible` as `boolean`
  (`TEXT_FIELD_TYPES`); `ensure_text_index` updates an existing index whose
  mappings lack the field.
- **Backfill script** `scripts/evidence_backfill.py` (dry-run default):
  - Filter: `{"evidenceEligible": {"$exists": false}}`.
  - Update: `{"$set": {"evidenceEligible": true, "nonEvidenceType": null}}`.
  - Prints total chunks, already labelled, missing count, missing grouped by
    `status`, the filter, the update, and a rollback note.
  - `--apply` prints the same plan, performs `update_many`, writes a rollback
    manifest JSON of affected `_id` values (default
    `evidence_backfill_rollback.json`), and prints the rollback command.
  - Only chunks lacking `evidenceEligible` are touched; labelled
    non-evidence chunks are preserved.
  - **Rollback:** `db.chunks.update_many({"_id": {"$in": <manifest ids>}},
    {"$unset": {"evidenceEligible": "", "nonEvidenceType": ""}})`.
  - No `--apply` has been run against any real database.
- **Atlas Local integration test** `scripts/atlas_evidence_integration.py`,
  run as a new step in the CI `integration` job after `live_test.py`. It
  inserts a legacy chunk without `evidenceEligible` and a labelled
  non-evidence chunk (`evidenceEligible=false`, `nonEvidenceType="toc"`) whose
  text matches the query, runs the backfill against the throwaway CI database,
  and asserts that both vector search (`_vector_search`), text/BM25 search
  (`_text_search`) and combined `retrieve` return the legacy chunk and never
  the non-evidence chunk. The rollback manifest must include the legacy id and
  exclude the labelled non-evidence id. Docker is not available in the local
  dev environment, so this test could only be lint-checked locally; it runs in
  CI where Atlas Local is up.

## 2. Live dev-split results (S2, 80 questions: 73 answerable, 7 OOC)

Both runs used the same 6-document corpus (690 pages, 4,203 units: 2,973
embeddable + 1,230 parents before filtering) and the same gold dev set.
Latency in the `exclude` run is not comparable (cold cache vs warm cache);
it is not part of the comparison.

| Metric | `include` (no filter) | `exclude` (filter) |
|---|---|---|
| Embeddable units / total | 2,973 / 4,203 | 2,396 / 4,203 |
| Non-evidence filtered | 0 | 577 (abbreviations 4, acknowledgements 37, cover 24, references 481, toc 31) |
| Recall@5 before rerank [95% CI] | 76.7% [65.8–84.9] | 78.1% [67.3–86.0] |
| Recall@10 before rerank | 82.2% [71.9–89.3] | 82.2% [71.9–89.3] |
| Recall@5 after rerank [95% CI] | 86.3% [76.6–92.4] | 86.3% [76.6–92.4] |
| Recall@10 after rerank | 89.0% [79.8–94.3] | 89.0% [79.8–94.3] |
| MRR | 0.726 | 0.727 |
| Answer in context | 89.0% | 89.0% |
| Avg context tokens (ans / ooc / all) | 1,717.2 / 0.0 / 1,567.0 | 1,658.1 / 0.0 / 1,513.0 |
| Review units | 648 (21.8%) | 628 (26.2%) |
| OOC false top-5 / top-1 | 0 / 0 | 0 / 0 |
| Truncation | 0.00% | 0.00% |
| Gold units present in index | 100.0% | 100.0% |
| Table / numeric / spans recall@5 (post) | 57.9% / 81.2% / 77.8% | 57.9% / 81.2% / 77.8% |

Recall@5 after rerank, recall@10 and answer-in-context are identical between
the two policies on dev; pre-rerank recall@5 is 1.4 pp higher under `exclude`
and context is ~59 tokens shorter on average. The filter removes 577
non-evidence units without losing a single dev gold hit.

## 3. Top-5 non-evidence exposure under `NON_EVIDENCE_POLICY=include`

Measured on the live dev `include` run above (S2 final ranked unit ids,
first five per question; chunk types from the deterministic classifier on the
same S2 chunks and page signals).

- Dev questions: **80** (73 answerable, 7 OOC).
- Top-5 slots across all questions: **356** (all 73 answerable rows had final
  units; OOC rows contributed 0 slots).
- Non-evidence units in those top-5 slots: **13** = **3.65%** of slots.
- Questions with at least one non-evidence unit in top-5: **9 / 73** answerable
  questions (12.3%).
- Unique non-evidence units exposed: **12**.
- Types: **references 11** (2.8% of slots), **toc 2** (0.56%); no cover,
  acknowledgements, abbreviations or index units appeared in any top-5.

| Question | Unit (document, page) | Type |
|---|---|---|
| SSC-04 | KDIGO AKI/AKD, p.419 | references |
| ARDS-04 | ARDS, p.1 | toc |
| ARDS-05 | ARDS, p.1; p.9; p.10 | toc; references; references |
| MEN-05 | KDIGO AKI/AKD, p.437 | references |
| VAP-12 | VAP IDSA, p.46 | references |
| AKI-15 | KDIGO AKI/AKD, p.463 (2 units) | references |
| SPAN-02 | KDIGO AKI/AKD, p.418 | references |
| SPAN-04 | ARDS, p.9 | references |
| SPAN-06 | Meningitis IDSA, p.17; p.18 | references |

Interpretation: under `include`, ~1 in 27 top-5 slots is non-evidence, almost
all of it reference-list text from KDIGO/ARDS/meningitis. The filter removes
this exposure entirely on dev (same recall@5 post-rerank, 0 OOC false top-5).

## 4. Risks and open questions

- **Legacy chunks need the backfill before `exclude` is enforced.** With the
  explicit `evidenceEligible: true` filter, a chunk that lacks the field is
  not returned by vector or text search (unlike the old `$ne` behaviour). Run
  `scripts/evidence_backfill.py` (dry run first) and review the printed
  counts before switching a populated database to `exclude`.
- **Text index mapping change.** `evidenceEligible` is now a `boolean` field
  in `chunks_search`. Existing deployments need `ensure_text_index` to update
  the index (it detects missing fields) and the index to become queryable
  again; this is a schema/index operation, not a data migration.
- **`index_but_filter` vs `exclude`.** Both filter identically at retrieval;
  `index_but_filter` keeps embeddings for non-evidence units (costs vector
  space, allows later policy flip without re-embedding). `exclude` is the
  default and was measured here.
- **In-memory eligibility check.** `_not_retrievable_reason` still treats a
  missing `evidenceEligible` as eligible (only `is False` is rejected); the
  search filters are what exclude unlabelled legacy chunks. Backfill closes
  that gap for populated data.
- **Dev size.** 73 answerable dev questions: Wilson CI half-width is about
  ±9–10 pp at recall@5, so small differences (≤3 pp) are noise. This matters
  for the embedder/reranker bake-off (E1–E6), where the decision rule uses
  paired comparisons and may need synthetic screening questions.
- **Classifier precision.** 333 recommendation units have no grade (mostly
  ARDS generic and PE ESC generic matches); some generic adapter matches are
  non-clinical prose. Adapter precision review is still advisable; it does not
  affect the non-evidence filter results above.
