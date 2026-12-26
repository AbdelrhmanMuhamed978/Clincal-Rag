# Migration (Qwen3 1024-d + Finalist 2 + table header fix) + W6 gray-zone test

**Date:** 2026-12-26
**Status:** DECISION locked (`e47a9ea`); code/migration/smoke/W6 test executed. No test-split
changes; `DECISION.md` already locked; no further config changes beyond the adopted stack.
Live stack: Docker `api`/`worker` rebuilt; host inference server on `127.0.0.1:8100`.

## 1. Code commits

| Commit | What |
| --- | --- |
| `e47a9ea` | Lock `DECISION.md`: Finalist 2 (`qwen3_embedding_0_6b` 1024-d + `bge_reranker_large` weighted RRF w=0.6 k=20 K=20) + 3-zone top-5 Stage 1 bge gate; Qwen3-Reranker parked; test split frozen |
| `6543a23` | F2: active embedder id on query embeddings; store active profile model metadata |
| `e050710` | F3: reindex resets embedding model/dim/profile/hash cleanly + dry-run |
| `cebda80` | F4: vector-index dimension-change regression test (drop/recreate 768→1024) + C4 defaults test |
| `51c4eb3` | F5: C4 defaults (`structure_v3`, header basic, target 220, max 500, parent off) |
| `31dccf3` | Keep baseline default embedder in code (migration profile set via `.env`); normalize E5 snippets; regenerate review sheet |
| `bfd04e8` | Table-row header prepending: derive table title + column headers for table fragments (embedding/rerank input only; stored verbatim text unchanged) |
| `6b4529f` | Wire Finalist 2 weighted RRF + 3-zone top-5 bge gate into `AtlasRetriever`; propagate gray-zone to pipeline |
| `0caf1f4` | Strengthen gray-zone abstention prompt (adjacent-condition/adjacent-topic exclusion) |

**Tests:** targeted tests run after each commit; final full suite (with `VERIFIER_ENABLED=true`
and baseline embedder env override because local `.env` now carries the migration profile):
**all pass except one intentional data-invariant test**
(`test_split_assignment_is_deterministic_and_matches_committed_gold`: dev ratio is 153/187 =
0.818 because E5 added 73 dev-only synthetic questions; the old test asserts 0.65–0.75).
12 strict xfails unchanged; no tests edited. The invariant needs owner/test-owner update for
the E5 dev-only batch.

## 2. Live migration — 6-PDF ICU Guideline Corpus at 1024-d

- `.env` (untracked, live only): `EMBEDDING_PROFILE=qwen3_embedding_0_6b`,
  `EMBEDDING_DIM=1024`, `EMBEDDING_MODEL=Qwen/Qwen3-Embedding-0.6B`,
  `CHUNK_SEMANTIC_ENABLED=false`; C4 chunker settings unchanged (`structure_v3`, target 220,
  max 500, parent off, header basic).
- Re-chunked all 6 documents (to apply `tableContext`) and re-indexed via API.
- **Vector index:** `chunks_vector` **READY**, `numDimensions=1024`, cosine; `chunks_search`
  READY. All 3,370 indexed evidence chunks are `embeddingDim=1024`,
  `embeddingProfile=qwen3_embedding_0_6b`, `embeddingModel=Qwen/Qwen3-Embedding-0.6B`.
- Chunk state: 5,749 accepted total = 3,370 indexed evidence units + 1,075 non-evidence
  (policy `exclude`, not indexed) + 1,304 parent units (not embedded). 6/6 documents
  `indexed`; 112 chunks carry non-empty `tableContext`.
- **Test split:** untouched (34 questions unchanged; gold file unchanged by migration).

## 3. Table-row header fix verification

- `SSC-17` (Table 4 row `70 (154) 2.1 2.1 2.1`): live gate score improved from **0.2422 →
  0.7192** (gray zone); live answer now correctly says **2.1 L** for 70 kg / 1.7 m
  (previously the table row was unranked/low-scored).
- Offline top-5 rerank check on all **29 table questions** (19 original + 10 synthetic):
  **12 changed candidates; 3 improved, 3 small regressions, 23 same.**
  - Improved: `SSC-17` 0.2422 → 0.8205, `E5-A10` 0.9909 → 0.9915, `E5-A11` 0.9841 → 0.9932.
  - Small regressions: `PE-14` 0.9940 → 0.9866, `AKI-26` 0.9607 → 0.9534, `SPAN-13`
    0.9816 → 0.9643 (all remain >0.95, well above the 0.80 pass threshold; no gate decision
    flips).

## 4. Live smoke test — sepsis fluid-resuscitation question

Question: “In adults with septic shock, what initial fluid resuscitation is recommended?”
(provider `groq`, model `openai/gpt-oss-120b`, `speedMode=quick`):

- Gate: **pass**, scores 0.995882 / 0.998606; 5 verified items, 12 sources.
- Answer cites crystalloids first-line and **at least 30 mL/kg IV crystalloid in the first
  3 h** (SSC 2026). `not_covered=[]`, no warnings, no degraded flag.

## 5. W6 mini gray-zone test (8 items, Groq `openai/gpt-oss-120b`, quick)

Gray-zone gate behavior + LLM outcome (run 1 had Groq 429 on SSC-17/E5-A14/AKI-25; rerun with
pacing completed; full JSON in `w6_gray_results.json` + `w6_rerun_results.json`):

| Item | Type | Gate zone | Gate score | LLM outcome |
| --- | --- | --- | ---: | --- |
| E5-O01 | OOC (febrile neutropenia) | gray | 0.9014* | **FAILED abstention** — answered with VAP/HAP empiric antibiotic text (1 item) |
| E5-O04 | OOC (status asthmaticus) | gray | 0.7677 | **Abstained** — 0 items, unverified/not_covered |
| E5-O06 | OOC (pancreatitis nutrition) | gray | 0.4230 | **Abstained** — 0 items, unverified/not_covered |
| E5-O07 | OOC (thyroid storm) | gray | 0.5995 | **Abstained** — 0 items, unverified/not_covered |
| SSC-17 | valid table lookup | gray | 0.7192 | **Answered** — 2.1 L |
| E5-A14 | valid table lookup | gray | 0.5508 | **Answered** — 7–8 French |
| MEN-03 | valid table lookup | gray | 0.8804 | **Answered** — vancomycin + ceftriaxone/cefotaxime |
| AKI-25 | valid definition | pass | 0.9355 | **Answered** — C2 = 2–2.9× baseline |

\* E5-O01 had two retrieval facets: question facet gray 0.3929, expanded-query facet pass
0.9014; aggregated zone gray (any gray → gray), so the gray-zone prompt guard applied.

**Result:** valid ICU items **4/4 answered**; OOC **3/4 abstained**; **E5-O01 failed** — the
LLM reused VAP/HAP empiric-antibiotic recommendations for febrile neutropenia despite the
strengthened strict scope/population-exclusion prompt (commit `0caf1f4`). A deterministic
scope guard is needed before MedGemma (e.g., in the gray zone, if core condition terms from
the question such as “febrile”/“neutropenia” are absent from all retrieved sources, force
`not_covered`/abstain before generation; E5-O01 sources contain 0 such terms). MedGemma
endpoint was not provided; test used the configured Groq LLM. No prompt/test hacks applied
beyond the generic guard.
