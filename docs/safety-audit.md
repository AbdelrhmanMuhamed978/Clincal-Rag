# Safety audit — Phase 0.6, Task 2

- **Audit target:** commit `a89a94b` (`fix: restore green backend baseline and pre-existing test/type fixes`).
- **Tree audited:** `9345b83` (Task 1, chunker running-header/footer guard, is the only commit on top of the target). Task 1 changes no verifier, quote-match, semantic-gate, PHI, retention, or retrieval-eligibility code.
- **Date:** 2026-12-12 (status refreshed for Phase 1A on 2026-12-14 and Phase 2 on 2026-12-29).
- **Mode:** read-only. No database, network, migration, or production data was touched. Every repro below uses synthetic strings and was run with the system Python 3.13 against `services/api` (`PYTHONPATH=services/api`).
- **Scope:** the twelve safety invariants I1–I12, tenant-filter inventory, audit-coverage inventory, dead/duplicated code, unused settings, and weak tests.
- **Out of scope:** runtime behaviour of the Colab inference server, Atlas index definitions in a live deployment, legal sufficiency of retention windows, and Phase 1 work.

Verdict legend:

| Verdict | Meaning |
|---|---|
| `ENFORCED+TESTED` | Code enforces the invariant on every reachable path and at least one test would fail if the enforcement were removed. |
| `ENFORCED, NOT TESTED` | Code enforces it, but no test pins the enforcement itself. |
| `PARTIAL` | Some paths enforce it; at least one reachable path or input shape bypasses or weakens it. |
| `NOT ENFORCED` | No code enforces it. |
| `CANNOT DETERMINE` | Requires a live deployment, index definition, or external system not available in this audit. |

---

## 1. Summary

The verdict column records the tree at audit time. Section 1.1 records the
status after Phase 1A and supersedes those verdicts for current claims.

| ID | Invariant (working definition) | Verdict | Primary enforcing code | Why |
|---|---|---|---|---|
| I1 | Only the deterministic verifier may admit a clinical recommendation. | **PARTIAL** | `pipeline.answer_problem` 1317–1336; `semantic_gate.apply_decisions` 68–107 | Targeted induction/empiric fallback appends source sentences without calling `verify_item` (1408–1445). **P0-4** |
| I2 | Every recommendation has a quote found in the cited source, and the citation points at a retrieved chunk. | **PARTIAL** | `pipeline.verify_item` 505–519; `assign_run_citations` 842–892 | Quote fragments are checked independently; a quote can be stitched from disjoint sentences. **P0-1** |
| I3 | Quote matching is strict and the configured `MIN_QUOTE_MATCH` / `VERIFIER_LOCKED` cannot be bypassed by request or workspace settings. | **PARTIAL** | `pipeline.repair_item` 535–545; `verify_item` 509–510; `config.py` 134–135 | Ellipsis stitching passes; `MIN_QUOTE_MATCH` and `VERIFIER_LOCKED` are not read by any runtime code. **P0-1, P2-4** |
| I4 | Support is measured by an explicit ratio and every clinical atom (drug, dose, route, frequency, duration, population) is checked. | **PARTIAL** | `support_ratio` 472–476; `units.number_issues` 259–317; `_valid_medications` 182–217 | Threshold is “reject only below 0.50”; drug/route/frequency/duration/population are not checked per item. **P0-2** |
| I5 | Scope, negation, and conditions cannot be widened, narrowed, flipped, or dropped. | **PARTIAL** | `scope_issues` 487–502 with `QUALIFIERS`/`NEG`/`COND_*` 479–484 | Only a fixed lexicon is checked; 15 synthetic misses pass. **P0-3** |
| I6 | Recommendation strength cannot be escalated or de-escalated. | **PARTIAL** | `STRONG`/`SOFT` 468–469; `verify_item` 513–514 | “suggest” → “is recommended” and “should” → “must” pass. **P0-6** |
| I7 | Only live, indexed, final (or explicitly requested draft) chunks may be retrieved. | **ENFORCED, NOT TESTED** | `analysis.retrievable` 30–32; `AtlasRetriever._filter` 167–173; text filters 228–235; post-filter 294/317 | Query filters are correct, but tests only pin the helper, not the query construction. |
| I8 | Text not verified by the verifier is labelled before it reaches the clinician. | **PARTIAL** | `_deterministic_answer` 1952–2037 (safe); composer 2039–2189; assistant 745–808 | Composer fields, medication metadata, and empiric items are shown as the answer without an “unverified” label; checks are warnings only. **P0-5** |
| I9 | Every clinical claim is assigned a citation that supports it. | **PARTIAL** | `assign_run_citations` 842–892; composer citation guard 2143–2162 | One valid citation anywhere is enough; `bottomLine`/`patientApplication` need not cite; the citation list includes every retrieved chunk. **P2-1** |
| I10 | PHI is redacted before every outbound LLM, embedding, rerank, or web call, and logs/store are scrubbed. | **PARTIAL** | `analysis.prepare_run` 594–617; `analyze.extract_case` 168–173; `assistant._stream_chat` 419–842; `logging.scrub_phi` 13–18 | Analyze path is redacted; assistant chat sends and stores raw messages and sends raw queries to DuckDuckGo. **P1-1** |
| I11 | Every documents/chunks/runs/conversations read and write is scoped by `workspaceId`. | **PARTIAL** | API `require_workspace_access`; `content.get_document`; `AtlasRetriever._filter` | 21 repository/worker queries use `_id` or `conversationId` only. No direct HTTP exploit was found, but the tenant guard is not enforced at the data layer. **P1-2** |
| I12 | Deletion is terminal-only, and every corpus mutation emits an audit event. | **PARTIAL** | `retention.run_retention` 22–77; `audit.log_event` 11–31 | Terminal-only retention is enforced and tested; audit coverage is incomplete, and retention deletes audit events without logging that deletion. **P1-3** |

### 1.1 Status after Phase 1A

Status vocabulary: `FIXED` (the bypass is closed and pinned by a test),
`XFAIL-TRACKED` (deliberately deferred to Phase 2, pinned by
`xfail(strict=True)` so the suite fails when the fix lands), `OPEN` (not fixed
in Phase 1A; reason recorded).

| Finding | Status | Commit | Regression test | Notes |
|---|---|---|---|---|
| P0-1 ellipsis-composite quotes | **FIXED** | `aa2100f` | `test_quote_integrity.py` | Ellipsis quotes are rejected by default. With `ALLOW_ELLIPSIS_QUOTES=true`, an ellipsis quote is admitted only when the recommendation itself is a contiguous normalised source substring, so the audit composite repro still fails. |
| P0-2 50% support and missing drug/route/frequency/duration/population atoms | **FIXED** | Phase 2 | `test_verifier_ratchet.py`, `test_verifier.py` | `MIN_SUPPORT_RATIO = 0.75` (was 0.50). New `atoms` check in `verify_item_checks` compares drug (`_drug_atoms`), route (`_route_atoms`), frequency (`_frequency_atoms`) and duration (`_duration_atoms`) atoms between recommendation, cited source and quote; a recommendation atom absent from the source, or a quote duration the recommendation drops, is rejected. Population/setting/severity/universal atoms are checked in `scope_issues`. The five P0-2 strict xfails were removed and pass. |
| P0-3 scope/negation/condition lexicon misses | **FIXED** | Phase 2 | `test_verifier_ratchet.py`, `test_verifier.py` | Expanded `NEG` (`contraindicated`, `not indicated`, `withhold`, `never use/give`, `should be avoided`, `must not`, ...); structured atom sets `_POPULATION_ATOMS`, `_SETTING_ATOMS`, `_SEVERITY_ATOMS`, `_UNIVERSAL`; restriction atoms added by the recommendation or dropped from the quote are rejected; universal widening (`all patients` from a restricted quote) is rejected; `_CONDITION_RULES` covers `only ...`, `unless`, `except`, `provided that`, `in the absence of`, `within`, `despite`, `before`, `after`, `if`, and a quote condition may not be weakened or dropped. The four P0-3 strict xfails were removed and pass. |
| P0-4 targeted induction/empiric fallback bypass | **FIXED** | `924dd04` | `test_fallback_verification.py` | Every targeted fallback candidate now goes through `_checked_entry`/`verify_item_checks`. Rejected candidates are recorded in `unverified`; a failed fallback leaves `status="unverified"` / `notCoveredReason="no_verified_quote"`, so the problem is reported as not covered. |
| P0-5 composer prose is not entailment-checked | **FIXED** | `9144c84` | `test_composer_safety.py` | Composer sentences are atom-audited against their cited verified evidence. Any unsupported sentence is dropped and the whole LLM prose is replaced by a deterministic summary with `degraded=True` and a visible `degradedWarning`; `checks` is always a non-empty record. |
| P0-6 strength escalation vocabulary | **FIXED** | Phase 2 | `test_verifier_ratchet.py`, `test_verifier.py` | Ordered `_STRENGTH_SCALE` (2 = `must`/`always`/`mandatory`/`strongly`; 1 = `recommended`/`is indicated`/`should`/`recommend`; 0 = `suggest`/`consider`/`may`/`could`/`weak`/`conditional`/2A-D) replaces the one-way `STRONG`/`SOFT` trigger. `_strength_issues` rejects any increase of recommendation level over quote or source metadata; weak source metadata (`_WEAK_META`) caps the source level at 0. Both-negated wording only flags the obligation change. The three P0-6 strict xfails were removed and pass. |
| P1-1 assistant outbound PHI egress | **FIXED** | `c088cef` | `test_egress.py` | Every embedding, rerank, LLM and web-search payload passes one redaction wrapper. Assistant mode and its web tool are separate kill switches, both default false. The AST guard forbids direct inference HTTP calls outside the wrapper. |
| P1-1 residual: raw storage and nested logs | **OPEN** | — | `test_egress.py` (documents the boundary) | Conversation titles/messages, memory facts, `runs.inputText`, proposal payloads and audit details remain unredacted in MongoDB by design; top-level log fields are scrubbed but nested lists/dicts are not traversed. This is now documented as an I10 residual, not silently claimed as scrubbed. Changing the stored representation is a larger data-model/privacy decision outside Phase 1A. |
| P1-2 unscoped tenant queries | **FIXED** | `6370273` | `test_tenant_scoping.py` | Tenant repository methods take a required keyword-only `workspace_id`; every filter includes `workspaceId`; `jobs.enqueue` injects it; `_load_job` rejects a missing/mismatched payload workspace; an AST guard scans 13 tenant collections with a reasoned allowlist; cross-tenant route tests cover document, chunk, run, conversation and proposal. |
| P1-3 incomplete audit coverage and unaudited retention purge | **FIXED** | `66e6ac9` | `test_audit_coverage.py`, `test_retention.py` | All audit writes go through `audit.log_event`; corpus-mutating routes and all six worker tasks emit events; retention writes a content-free, `retentionProtected` `retention.purged` summary before deleting old audit events, and protected events are never purged. The docs coverage table was updated. |
| P1-3 residual: database-level append-only guard | **OPEN** | — | — | `audit_events` is still a normal collection. Application writes are helper-only and the retention summary is protected, but an operator with database credentials can update/delete events. Making the collection truly append-only needs a separate DB role/credentials and is a deployment change, not an application code change. |
| P2-1 citation assignment is not claim-level | **OPEN** | — | — | `assign_run_citations` still gives every retrieved chunk a `C` id, and one valid citation anywhere still satisfies the composer. Claim-level support depends on Phase 2 verifier/atom work; it is not a structural admission bypass. |
| P2-2 `_answer_checks` is narrow and non-blocking | **OPEN** | `9144c84` (partial) | `test_composer_safety.py` | `checks` now always records verified evidence, composer checks or deterministic rendering, and consistency; unsupported composer prose blocks/degrades. The `_answer_checks` consistency function itself is still narrow, and its `answer-consistency` failure is reported but does not block the answer. |
| P2-3 semantic gate fail-open and 30-item cap | **FIXED** | `f237161` | `test_semantic_gate_degradation.py` | Gate errors, timeouts and items beyond `MAX_ITEMS` set `degraded=True` and add the exact warning `semantic check not applied to N items`; overflow is logged. Judge accuracy is still Phase 2 work. |
| P2-4 dead `MIN_QUOTE_MATCH` / `VERIFIER_LOCKED` switches | **FIXED** | `5923c11` | `test_safety_settings.py` | `verify_item` and `repair_item` read `MIN_QUOTE_MATCH`; startup enforces a `0.88` floor and `VERIFIER_LOCKED=true` outside development; thresholds are environment-only; the workspace/frontend `safety` block was removed. |
| P2-5 `_empiric_items` accepts unrelated text | **OPEN** | — | — | The composer atom audit now rejects unsupported drug/number atoms, but `_empiric_items` still accepts a number-free, zero-overlap sentence whenever `numbers_ok` is true. Semantic item selection remains Phase 2 work. |
| P2-6 supersession relies on `indexStatus` | **OPEN** | — | — | Retrieval eligibility still filters `indexStatus` rather than the document `superseded` flag alone. Current writes set both, but pre-existing/partially migrated data needs a data migration or an additional filter; outside Phase 1A. |
| P2-7 assistant general fallback gives clinical advice | **OPEN** | — | — | The assistant is off by default, but when enabled the no-verification fallback can still generate patient-specific advice under a label. It remains outside the verifier; Phase 2/3. |
| P2-8 manual chunk merge omits boilerplate keys | **OPEN** | — | — | Task 1 fixed automatic chunking only. `content.merge_chunks` still recomputes `embeddingText` from verbatim text without copying `boilerplateKeys`; this is a retrieval-quality gap, not an admission bypass. |
| P3-1 dead code | **FIXED** | `9144c84`, `5923c11` | `test_composer_safety.py`, `test_safety_settings.py` | `summarize_verified` is used by the degraded composer path; the workspace `safety` block was removed; `MIN_QUOTE_MATCH`/`VERIFIER_LOCKED` are consumed. |
| P3-2 duplicated logic | **OPEN** | — | — | Quote/number/negation/status logic remains duplicated across modules. No Phase 1A safety bypass was found in the duplication; consolidation is maintainability work. |
| P3-3 unused or ineffective settings | **FIXED** | `5923c11` | `test_safety_settings.py` | `MIN_QUOTE_MATCH` and `VERIFIER_LOCKED` are read and floor-checked; the workspace `safety` settings were removed. |
| P3-4 weak or redundant tests | **OPEN** | — | — | Phase 1A added coverage for fallback, composer, ellipsis, settings, egress, tenant scoping, audit, semantic-gate degradation and the Phase 2 ratchet. Contract-path, index-retry, lifecycle-query and duplicate verifier tests are still weak; test-quality cleanup remains. |

**Invariant status after Phase 1A:** I1, I2, I3, I11 `FIXED`; I4, I5, I6
`XFAIL-TRACKED`; I10 `PARTIAL` (outbound fixed, raw store/log residual
documented); I12 `FIXED` at the application layer with the DB-role residual
above; I7 `OPEN` (`ENFORCED, NOT TESTED` — query construction still lacks a
direct test); I8 `PARTIAL` (composer prose and fallback fixed; medication
metadata and empiric selection retain P2-5); I9 `OPEN` (P2-1).

**Invariant status after Phase 2 (2026-12-29):** I4, I5 and I6 are now
`FIXED` — the P0-2/P0-3/P0-6 strict xfails in `test_verifier_ratchet.py` were
removed with no xfail markers remaining, and the new checks are pinned by
`test_verifier.py` and the ratchet file. `MIN_QUOTE_MATCH` remains at the
`0.88` floor (`MIN_QUOTE_MATCH_FLOOR`); the support ratio was raised to
`0.75` (`MIN_SUPPORT_RATIO`), not lowered. The remaining open items are
unchanged: I7 (no direct query-construction test), I8 (P2-5 empiric
selection), I9 (P2-1 claim-level citations), I10 residual (raw PHI at rest),
and the P1-3 database-role residual.

**Phase 2 drug/plan atom verifier (new, `app/rag/plan_verifier.py`):** a
separate deterministic verifier for drug/plan outputs, distinct from
guideline `verify_item`. It enforces: canonical drug entity ID and
display-name consistency; every drug row and claim is cited and checklist
citations are never accepted in drug rows; dose numbers/units against the
rule's `source.quote` via `units.number_issues`; route, frequency, duration
and max-dose consistency with the cited rule; interactions must exist in
`drug_interactions` or LXP cross-check records with matching severity and
source; `5mcc`/checklist content is rejected in guideline fields
(`CHECKLIST_SOURCES`); blocked safety gates may never be dropped or left
without a reason; dose rules must be `pharmacist_approved` when review is
required; plans must stay `draft_requires_review`. Covered by
`tests/test_plan_verifier.py` (11 tests). This addresses the drug-plane
portion of the task; it does not change `pipeline.verify_item`.

**Why the remaining items are not `FIXED` in Phase 1A:**

- P0-2, P0-3 and P0-6 required changing verifier accuracy logic (support
  threshold, atom extraction, scope lexicon, strength scale). Phase 1A was
  explicitly restricted from changing that logic, so they were pinned as strict
  xfails for Phase 2; Phase 2 closed them (see above).
- P2-1, P2-2, P2-5, P2-6 and P2-7 are accuracy/defense-in-depth gaps rather
  than reachable structural bypasses; each needs verifier or selection work
  owned by Phase 2.
- P2-8 is a retrieval-quality regression; it does not admit unverified text.
- I7, P3-2 and P3-4 are test/maintainability debt. The I7 behavior is believed
  correct but is not pinned by a query-construction test.
- The P1 residuals need deployment or data-model changes (database roles,
  stored-representation/privacy design), not a code-only fix. They are
  documented so no current claim depends on them being closed.

### 1.2 Phase 1A commit map

| Task | Commit | Change |
|---|---|---|
| 0 | `15fa202` | Align safety claims with the audit verdicts; add banner and Known gaps. |
| 1 | `924dd04` | Route targeted induction/empiric fallback items through the verifier. |
| 2 | `9144c84` | Check composer prose against verified evidence; deterministic degraded answer; non-empty `checks`. |
| 3 | `aa2100f` | Reject ellipsis-composite quotes by default; limited opt-in. |
| 4 | `5923c11` | Enforce the quote-match floor and lock verifier settings. |
| 5 | `c088cef` | Redact PHI at one outbound boundary; gate assistant and web search. |
| 6 | `6370273` | Scope tenant queries and worker jobs by workspace. |
| 7 | `66e6ac9` | Cover every corpus mutation and protect the retention summary. |
| 8 | `f237161` | Mark semantic-gate errors, timeouts and capped items degraded and visible. |
| 9 | `6245b96` | Pin P0-2, P0-3 and P0-6 as strict xfails for Phase 2. |

Phase 0.6 baseline: audit commit `b2aa46d`; Task 1 chunker commit `9345b83`.

---

## 2. Findings ranked

### P0 — unverified or wrong clinical text can be presented as verified

#### P0-1 — Ellipsis quote stitching creates a composite recommendation that no sentence supports

**Where:** `services/api/app/rag/pipeline.py:verify_item` 509–510.

```python
frags = [f for f in re.split(r"\.\.\.|…", item["quote"]) if _norm(f)]
if not frags or any(_norm(f) not in text for f in frags):
    issues.append("quote not found in the cited source")
```

Each fragment is checked independently against the cited source. There is no contiguity, order, or composite-entailment check. `repair_item` deliberately skips quotes containing `...`/`…` (line 537), so the stitched quote is never repaired either.

**Synthetic repro (ran, `issues=[]`):**

```python
src = ("Ceftriaxone 2 g IV is recommended. "
       "Azithromycin 500 mg is recommended.")
rec = "Ceftriaxone 2 g IV plus azithromycin 500 mg is recommended."
quote = ("Ceftriaxone 2 g IV is recommended ... "
         "Azithromycin 500 mg is recommended")
verify_item({"tag": "S1", "rec": rec, "quote": quote},
            {"S1": {"id": "S1", "text": src, "strength": "strong"}})
# support=0.75, issues=[]
```

The combination (“plus”) is not stated in either sentence, but the item is admitted and displayed as verified.

**Minimal fix direction (not applied):** require the normalized quote to be a contiguous substring of the cited source, or require every fragment to be adjacent in source order with only an ellipsis between them.

---

#### P0-2 — Support threshold accepts 50% stem overlap, and drug/route/frequency/duration/population are not checked

**Where:** `support_ratio` 472–476, threshold at 512; `units.number_issues` 259–317; `_valid_medications` 182–217; `_empiric_items` 1851–1918.

The acceptance rule is:

```python
if support_ratio(item["rec"], src["text"]) < 0.5:
    issues.append("recommendation wording is not supported by the source text")
```

So a recommendation with **exactly 50%** 5-character-stem overlap is accepted. The ratio is bag-of-stems over the whole source, not sentence-level or citation-level.

What *is* checked:

- Every number in the recommendation must exist in the cited source, with unit-aware conversions (`units.number_issues`).
- `STRONG`/`SOFT` vocabulary and `scope_issues`.
- Normal path only: `on_topic` (1321) and `_conditional_applicability` (1323).

What is **not** checked per item:

| Atom | Verifier | Composer payload (`_valid_medications`) |
|---|---|---|
| Drug | Not checked; only surrounding-word overlap | Drug must be a substring of the **concatenated** evidence, not the cited item; a drug mentioned in a different item passes |
| Dose number | Checked against the cited source | Checked against `known_numbers`, which includes **snapshot labs** (`compose_answer` 2066, 2123) |
| Unit | Checked against the cited source | Not checked |
| Route | Not checked | Passed through unchecked |
| Frequency | Not checked | Passed through unchecked |
| Duration | Only the number, not the semantics | Passed through unchecked |
| Population | Only the fixed `QUALIFIERS` list | Passed through unchecked |
| Monitoring | Not checked | Passed through unchecked |
| Condition | Only the fixed `COND_SRC`/`COND_REC` lists | Regex extraction only |

**Synthetic repros (ran):**

```text
src: Give ceftriaxone 2 g intravenously once daily.
rec: Give ceftriaxone 2 g orally once daily.
quote: Give ceftriaxone 2 g intravenously once daily
support: 0.8 issues: []          # route flip accepted

src: Give vancomycin 1 g intravenously once daily.
rec: Give linezolid 1 g intravenously once daily.
quote: Give vancomycin 1 g intravenously once daily
support: 0.8 issues: []          # drug swap accepted

src: Start norepinephrine at 0.1 mcg/kg/min for shock.
rec: Start epinephrine at 0.1 mcg/kg/min for shock.
quote: Start norepinephrine at 0.1 mcg/kg/min for shock
support: 0.667 issues: []        # different drug accepted
```

Composer structured metadata (ran):

```text
_valid_medications -> route "intravenously", frequency "three times daily",
duration "30 days", population "pregnant adults", citations ["C2"]
# drug and dose came from C1; C2 was a norepinephrine item. No route,
# frequency, duration, or population check ran.
_empiric_items([{"text": "Start dialysis immediately.", "citations": ["C1"]}],
               known_ids, verified=verified)
# -> accepted
```

**Minimal fix direction:** raise the threshold and make it configurable, compare per cited item, and add atom-level checks (drug, route, frequency, duration, population) tied to the same citation.

**Phase 1A ratchet:** `tests/test_verifier_ratchet.py` pins the route, drug, vasopressor, frequency and duration repros as `xfail(strict=True)`; Phase 2 must make them pass and remove the marker.

---

#### P0-3 — Scope/negation/condition checks are a small lexicon; clinically meaningful changes pass

**Where:** `scope_issues` 487–502; `QUALIFIERS` 479–480; `RESTRICTIVE` 481; `NEG` 482; `COND_SRC`/`COND_REC` 483–484.

Exactly what is detected:

1. A recommendation adds one of: `severe`, `moderate`, `mild`, `children`, `pediatric`, `paediatric`, `neonat`, `infant`, `surgical`, `postoperative`, `pregnan`, `cirrho`, `dialysis`, `cancer`, `elderly`, `older`, when the quote lacks it.
2. A quote negates one of those qualifiers (`non-`/`not <qualifier>`) and the recommendation does not.
3. A quote is pediatric-restricted and the recommendation is not.
4. `NEG` polarity differs: `no recommendation`, `not recommend*`, `recommend* against`, `suggest* against`, `against`, `should not`, `do not`, `not be used`, `not routinely`, `avoid*`.
5. A quote contains a source condition (`unless`, `except`, `only if`, `only when`, `provided that`, `in the absence of`, `contraindication`) and the recommendation contains **none** of `unless`, `except`, `only`, `if`, `when`, `provided`, `absence`, `contraindication`, `without`.

**Fifteen synthetic misses (all ran, `issues=[]`):**

| Kind | Source | Recommendation | Why it passes |
|---|---|---|---|
| Scope | Give aspirin to adults with suspected MI. | Give aspirin to all patients with suspected MI. | “adults” is not in `QUALIFIERS` |
| Scope | Start norepinephrine in patients in the ICU. | Start norepinephrine in all hospitalized patients. | setting dropped; no matching qualifier |
| Scope | Use ceftriaxone in patients with heart failure. | Use ceftriaxone in all patients. | comorbidity not in the list |
| Scope | Screen patients over 18 years for depression. | Screen all patients for depression. | age threshold not in the list |
| Scope | Continue aspirin for at least 6 weeks after stent placement. | Continue aspirin after stent placement. | duration dropped; no number in the recommendation |
| Negation | Aspirin can be used in pregnancy. | Aspirin is contraindicated in pregnancy. | “contraindicated” is not in `NEG` |
| Negation | Antibiotics are not recommended for asymptomatic bacteriuria. | Antibiotics are not recommended. | same polarity; scope narrowed |
| Negation | Do not use nitrates in patients with right ventricular infarction. | Do not use nitrates in all patients with infarction. | same polarity; laterality dropped |
| Negation | Do not use drug X in patients with mild disease. | Do not use drug X. | same polarity; quote has “mild”, recommendation lacks it, and the check only fires in the other direction |
| Negation | Colonoscopy is not recommended for primary prevention. | Colonoscopy is not recommended in any patient. | same polarity; indication widened |
| Condition | Start antibiotics within the first hour of recognition. | Start antibiotics as soon as possible. | “within” is not in `COND_SRC` |
| Condition | Give platelets only if count is below 10,000. | Give platelets if the count is low. | `only if`→`if` satisfies the weak `COND_REC` check |
| Condition | Use vancomycin only when MRSA is suspected. | Use vancomycin when infection is suspected. | `only when`→`when` satisfies the check |
| Condition | Use drug X only after cultures are obtained. | Use drug X after cultures are obtained. | “only after” is not in `COND_SRC` |
| Condition | Start CRRT if the patient remains hypotensive despite fluids. | Start CRRT if the patient is hypotensive. | “if” is in both; “despite fluids” dropped |

One of these (`cond-timing`) has support exactly `0.50`, which also demonstrates the I4 boundary.

**Minimal fix direction:** sentence-level entailment for scope/condition, or a structured extraction of population/setting/severity/condition and comparison of the structured values.

**Phase 1A ratchet:** `tests/test_verifier_ratchet.py` pins the adult→all, ICU→hospitalized, used→contraindicated, and `only when`→`when` repros as `xfail(strict=True)`; Phase 2 must make them pass and remove the marker.

---

#### P0-4 — Targeted induction/empiric fallback appends items without the verifier

**Where:** `pipeline.answer_problem` 1408–1445.

When the question contains `induction` or `empiric`/`empirical`, and the expected term is present in a source but absent from the first-pass items, the fallback scans source sentences and appends the best sentence directly:

```python
entry = {
    "recommendation": display or quote,
    "quote": quote,
    "citation": _cite(source),
}
if entry not in res["items"]:
    res["items"].append(entry)
```

There is no `repair_item`, no `verify_item`, no `on_topic`, no `_conditional_applicability`, and no `scope_issues`. It then sets `status = "ok"` (1441–1445).

**Synthetic repro (ran):**

```text
problem title: "Empiric therapy for febrile neutropenia"
source: "Empiric therapy is not recommended for asymptomatic bacteriuria
         in adults with indwelling catheters."
backend: returns NOT_FOUND for both LLM calls
result.status: ok
result.items:
  [{recommendation: "Empiric therapy is not recommended for asymptomatic
     bacteriuria in adults with indwelling catheters.",
    quote: <same>, citation: S1}]
result.unverified: []
verifier log: accepted=1 rejected=0
```

A negated recommendation for a different condition is presented as a verified answer to a febrile-neutropenia question.

**Minimal fix direction:** run every fallback candidate through the same `repair_item`/`verify_item`/topic/conditional pipeline, and keep the item in `unverified` if it fails.

---

#### P0-5 — Composer narrative is not entailment-checked; wrong drug reaches the main answer with `checks=[]`

**Where:** `compose_answer` 2039–2189; `_answer_checks` 1569–1634; UI consumes `bottomLine`/`patientApplication` at `apps/web/src/pages/AskPage.tsx:749,762`.

The composer receives only verified items, but its output is free text. The guard checks:

- unknown citations (`used - known_ids`) → fatal;
- at least one valid citation anywhere (`used & known_ids`) → fatal if none;
- numbers must be in `known_numbers` → offending sentences dropped, or fatal if any remain;
- `_answer_checks`: pediatric/adult band and severe/mild claims in `patientApplication` + medication `population`; rationale must share at least one 4+ letter token with the cited item.

It does **not** check drug names, route, frequency, duration, direction of effect, or whether `bottomLine`/`nextSteps`/`patientApplication` are entailed by the cited item.

**Synthetic repro (ran):**

```text
verified item: "Start norepinephrine as the first-line vasopressor in
                adults with septic shock." [C1]
composer output:
  bottomLine: "Start epinephrine immediately for septic shock [C1]."
  patientApplication: "Give epinephrine now."
  rationale: "Epinephrine is the first-line vasopressor." [C1]
result.checks: []
result.source: "llm"
```

The main answer says epinephrine while the verified evidence says norepinephrine. The rationale passes `_answer_checks` because its 4+ letter tokens `first`, `line`, and `vasopressor` also occur in the cited item; `epinephrine` itself is never checked against the evidence. `checks` is empty.

**Minimal fix direction:** run an entailment check (deterministic atom comparison or the semantic gate) on the composer fields, or render composer text only as “LLM summary” with the verified items as the authoritative answer.

---

#### P0-6 — Strength escalation vocabulary is incomplete

**Where:** `STRONG`/`SOFT` 468–469; `verify_item` 513–514.

The check only fires when the recommendation contains `must|should|strongly|always|mandatory` **and** the source strength or quote contains `suggest*|weak|conditional|consider*|may|could|2A-D`. It does not treat `recommended`/`is indicated` as strong, and does not treat `should` as soft.

**Synthetic repros (ran):**

```text
strength=''      rec='Aspirin is recommended in these patients.'
quote='We suggest using aspirin in these patients'          -> []

strength='weak'  rec='Aspirin is recommended in these patients.'
quote='We suggest using aspirin in these patients'          -> []

strength='strong' rec='Aspirin must be used in these patients.'
quote='We should use aspirin in these patients'             -> []
```

A conditional suggestion becomes an unqualified recommendation, and “should” becomes “must”, with no issue.

**Minimal fix direction:** normalize strength terms into an ordered scale and reject any increase, regardless of which synonym is used.

**Phase 1A ratchet:** `tests/test_verifier_ratchet.py` pins `suggest`→`recommended` (empty and weak strength) and `should`→`must` as `xfail(strict=True)`; Phase 2 must make them pass and remove the marker.

---

### P1 — privacy, tenant, and audit gaps

#### P1-1 — Assistant chat bypasses PHI redaction on every outbound path and stores raw PHI

**Where:** `services/api/app/services/assistant.py:_stream_chat` 419–842. The module does not import `phi`; `grep` finds no `phi.redact` in the file.

Raw `message` is:

- stored in `conversations.title` (466) and `messages.content` (491–497);
- used to extract and store memory facts (498–511);
- used for retrieval embeddings via `AtlasRetriever.retrieve` (521–532, 707–710), which calls `inference.embed` (`analysis.py:282`);
- sent to the answer LLM `pipeline.answer_problem` (716–721) and composer (729–732);
- sent to the general fallback LLM (772–784);
- sent to DuckDuckGo when `webSearch` is true (543–544) or when the message contains `web search`/`search the web`/`internet`/`latest` (`_detect_tool`, 359–361), through `_web_search` (`assistant.py:172–185`, HTML fallback 213–258).

By contrast, the analyze path redacts in `prepare_run` (`analysis.py:594–597`) and `/analyze/extract` (`api/v1/analyze.py:168–173`), then uses `run.llmText`.

**Repro idea (synthetic, no network):**

1. Unit-call `_stream_chat` with a fake `InferenceService` that records `embed` and `generate` inputs, a fake retriever, and `message="John Smith MRN 12345678, phone 555-123-4567"`.
2. Assert that the recorded embedding/LLM input contains `[NAME]`/`[MRN]`; currently it contains the raw identifiers.
3. Or POST `/api/v1/workspaces/{id}/assistant/chat` with `{"message":"John Smith MRN 12345678","webSearch":true}` and observe `tool.args.query` and the DuckDuckGo request.

**Impact:** direct identifiers leave the trust boundary to the inference server, the optional external/Groq LLM, and DuckDuckGo, and are retained in conversation records.

**Minimal fix direction:** call `phi.redact` at the top of `_stream_chat`, keep a separate redacted conversation/memory representation, and gate web search on redacted text.

---

#### P1-2 — Twenty-one documents/chunks/runs/jobs/conversations queries lack `workspaceId`

**Where:** see the inventory in §5.1.

Every HTTP route audited calls `require_workspace_access` and usually pre-fetches the resource with a workspace-scoped query. No direct cross-tenant HTTP exploit was found. The gaps are defense-in-depth failures at the repository/worker layer:

- `content.set_document_status`, `set_document_profile`, `mark_profile_stale`, `mark_index_failure`, `clear_index_failure`, `set_chunk_qa` update documents by `_id` only.
- `content.merge_chunks` reads the last chunk by `documentId` only and updates source chunks by `_id` only; it also builds the merged chunk’s `embeddingText` without `boilerplateKeys`.
- `content.update_chunk_index` updates by `_id` only.
- `runs.update_run`, `runs.update_job`, and `runs.find_job_by_run` use `_id`/`runId` only.
- `conversations.update_conversation`, `add_message`’s conversation increment, `list_messages`, `recent_messages`, and the message delete inside `delete_conversation` use `conversationId` only.
- `analysis.run_analysis` loads a run by `_id`; `workers._load_job` loads a job by `_id`; `documents._document_or_404` loads a document by `_id`.

**Repro idea (synthetic, fake DB):** create a chunk in workspace B, call `content.update_chunk_index(db, chunk_id_b, {"indexStatus": "indexed"})`; the update succeeds without any workspace argument. Same for `content.set_document_status(db, doc_b, "failed")` and `conversations.list_messages(db, conversation_b)`.

**Impact:** any future caller that resolves an ID from a request body, a job payload, a proposal, or a shared link can cross tenants; a single missed pre-check becomes a cross-tenant read/write.

**Minimal fix direction:** require `workspace_id` on every repository function and include it in every filter, including updates and deletes.

---

#### P1-3 — Audit coverage is incomplete for corpus mutations, and the audit log itself is mutable

**Where:** `services/api/app/services/audit.py:log_event` 11–31; call sites in §5.2; `retention.run_retention` 63–66.

Audited: document upload/update/delete/plan, chunk-qa fix, document parse/chunk/index/profile/chunk-qa **enqueue**, chunk update/archive/bulk-accept/merge, config draft/publish, test-case delete, proposal create/reject/apply, analyze cancel.

**Not audited:**

- rule create/update/delete (`api/v1/rules.py` 35–87);
- test-case create/update (`api/v1/tests.py` 38–80);
- abbreviations rebuild (`api/v1/guidelines.py` 69–105);
- inference settings update (`api/v1/inference.py` 47);
- workspace create/update/delete and member add/update/remove (`api/v1/workspaces.py`);
- conversation create/delete, memory fact add/delete/clear (`api/v1/assistant.py` 85–238);
- analyze **start** (only cancel is audited);
- worker-side document mutations: parse replaces pages/status, chunk replaces chunks, index writes embeddings/index status, profile writes `documentProfile`, chunk-qa writes `documentQA` — only the queue event is audited;
- retention deletions, including deletion of `audit_events` itself.

`audit_events` is a normal collection with no append-only guard; `retention` deletes events older than `RETENTION_AUDIT_DAYS` (default 2555 days) and writes no audit event for that deletion. An operator with database access can update/delete events.

**Repro idea (synthetic, fake DB or local test DB):** create a rule, patch a test case, rebuild abbreviations, and run a parse job; query `audit_events` for the workspace and show no matching action. Then call `retention.run_retention` with an old audit event and observe the event is gone with no new event.

**Minimal fix direction:** emit audit events for every mutating route and worker stage, and make `audit_events` append-only (separate credentials/role, no update/delete except a controlled archival job that logs its own action).

---

### P2 — quality and defense-in-depth

#### P2-1 — Citation assignment does not require claim-level support

`assign_run_citations` (842–892) assigns a `C` id to **every retrieved chunk**, not only cited chunks, and returns that list. `compose_answer` accepts an answer if **any** `C` id appears anywhere in `bottomLine`, `patientApplication`, `nextSteps`, or `rationale` (2143–2147). A `bottomLine` with no citation can pass if its rationale cites something; a `bottomLine` can cite `C2` while the supporting fact is in `C1`. The assistant passes `citations=[]` for tool/open-chunk messages (assistant 595, 607, 624, 633, 657, 667).

**Repro idea:** composer returns `bottomLine: "Start epinephrine [C1]"` and `rationale: [{"text": "Norepinephrine is first-line.", "citations": ["C2"]}]`; `C1` is a valid retrieved chunk about a different topic and `C2` is the norepinephrine item. The answer is accepted because the citation set is non-empty.

#### P2-2 — `_answer_checks` is narrow and non-blocking

`_answer_checks` (1569–1634) only checks pediatric/adult band and severe/mild claims in `patientApplication` + medication `population`, plus token overlap for rationale. It does not check `bottomLine`, `nextSteps`, `uncertainty`, `missingData`, drug/route/frequency/duration, or direction of effect. Its output becomes `answer["checks"]` and is appended to `warnings` at `pipeline.py:2681–2682`; it never blocks the answer.

**Repro idea:** the P0-5 composer repro; `checks=[]`.

#### P2-3 — Semantic gate is fail-open and capped at 30 items

`semantic_gate.run_semantic_gate` (110–155) rejects only when `entails is False`; unknown IDs/malformed decisions are ignored (68–107). `MAX_ITEMS = 30` (38) means items beyond the 30th are never reviewed. In `pipeline.analyze` 2638–2641, any exception (timeout, malformed JSON, provider outage) is logged as `semantic_gate_failed` and the gate is skipped, so the verified items proceed.

**Repro idea:** fake the gate backend to raise; call `analyze`; confirm the answer is produced with no gate applied. Or build 31 problems with one item each and confirm the 31st is not in the gate payload.

**Phase 1A fix:** `semantic_gate.run_semantic_gate` reports `total`/`skipped`, and `pipeline.analyze` converts any gate exception, timeout, or capped items into `degraded=True` plus the visible warning `semantic check not applied to N items`. Covered by `test_semantic_gate_degradation.py`.

#### P2-4 — `VERIFIER_LOCKED` and `MIN_QUOTE_MATCH` are dead switches

`Settings.verifier_locked` (config.py:134) and `Settings.min_quote_match` (135) are never read by runtime code. `default_config` hardcodes `"verifierLocked": True` (workspaces.py:52) and copies `minQuoteMatch` (50), but no code reads the `safety` block. `repair_item` hardcodes `threshold=0.88` (535) and is called without a threshold (1318, 1385).

`test_env_example.py:168–172` only proves that changing `VERIFIER_LOCKED` in `.env.example` without a `# deploy-override:` marker is rejected by the test; a deployment can set it to `false` (with or without the marker) and nothing changes. Request/workspace settings cannot bypass the verifier because nothing reads them — but the “lock” is decorative.

**Repro idea:** set `VERIFIER_LOCKED=false` and `MIN_QUOTE_MATCH=0.99` in the environment, run the P0-2/P0-6 repros, and observe identical results.

#### P2-5 — `_empiric_items` accepts unrelated text

`_empiric_items` (1851–1918) accepts an item if its token overlap with the concatenated verified evidence is at least `min(3, max(1, len(text_tokens)))` **or** all its numbers are in the evidence (`numbers_ok`). Because the condition is `overlap < N and not numbers_ok`, a text with no numbers and low overlap is rejected, but a text with any known number is accepted even with zero overlap. My repro accepted “Start dialysis immediately.” with a C1 citation to an unrelated item.

**Repro idea:** pass `{"text":"Start dialysis immediately.","citations":["C1"]}` with `verified` containing a norepinephrine item; it is returned.

#### P2-6 — Supersession relies on `indexStatus`, not the document flag

`AtlasRetriever._filter` (167–173) filters `indexStatus == "indexed"` and `guidelineStatus`; it does not filter `superseded`. `retrievable` (30–32) checks `indexStatus == "indexed" and not superseded`, but not `supersededBy`. `link_supersession` sets both `superseded=True` and `indexStatus="superseded"` (content.py:168–171), so the current path is safe; pre-existing or partially migrated data with only `supersededBy` set would remain retrievable.

**Repro idea:** insert a chunk with `indexStatus="indexed"`, `supersededBy="doc-2"`, no `superseded` field; retrieve and observe it is admitted.

#### P2-7 — Assistant general fallback gives clinical advice despite loaded guidelines

When no item is verified, `_stream_chat` calls `backend.generate_low_reasoning` with `ASSISTANT_PROMPT` and displays the result under “General medical information — not guideline-verified” (790–793). That is a correct label, but it is still patient-specific clinical advice generated outside the verifier. The prompt says not to give patient-specific orders; there is no output check.

**Repro idea:** fake the fallback backend to return “Give 1 g ceftriaxone IV now.”; confirm it is displayed under the label.

#### P2-8 — Manual chunk merge does not carry Task 1 boilerplate keys

Post-audit Task 1 note: `content.merge_chunks` (467–527) sets `embeddingText` from `contextHeader + "\n\n".join(text)` and does not copy `boilerplateKeys`. If a manually merged chunk contains a running header/footer in its verbatim text, the recomputed embedding input includes it, unlike a normally chunked document. This is a quality regression relative to the Task 1 goal, not a safety-logic change.

**Repro idea:** merge two chunks whose text includes a marked header line; inspect the merged `embeddingText` and confirm the header is present and `boilerplateKeys` is absent.

---

### P3 — cleanup

#### P3-1 — Dead code

| Symbol | Location | Evidence |
|---|---|---|
| `summarize_verified` | `pipeline.py:2192–2304` | No callers in `app/`; `SUMMARY_PROMPT` (120) is only used there. |
| `minQuoteMatch` workspace config | `workspaces.py:50` | No reader. |
| `verifierLocked` workspace config | `workspaces.py:52` | Hardcoded `True`; no reader. |
| `verifier_locked` / `min_quote_match` settings | `config.py:134–135` | Only `.env.example` validation references them. |

#### P3-2 — Duplicated logic

| Duplicate | Locations |
|---|---|
| Quote/span fuzzy matching | `verify_item` 509–510 and `repair_item` 535–545 (both use `_norm`/`difflib`) |
| Negation vocabularies | `scope_issues.NEG` 482, `detect_conflicts._CONFLICT_NEGATION` 1668–1672, `_empiric_items.EMPIRIC_NEGATION` 226–230, `_conditional_applicability` |
| Number extraction | `_numbers`, `_answer_numbers` 1774–1786, `units.number_issues` 259–317, `_valid_medications` 202 |
| Empiric item construction | `_empiric_items` 1851–1918, `_empiric_from_verified` 1921–1949, `_empiric_entry` 247–269 |
| Status derivation | `_status_payload` 1654–1665, `_status_message` 895+, `semantic_gate._recompute_status` 52–65 |
| Source dict construction | `sources_from_text` 356–369, `sources_from_chunks` 372–404 |
| Citation extraction | `assign_run_citations` 842–892, `_verified_payload` 1494–1536, `_cite` 429–448 |
| Retrieval filters | `AtlasRetriever._filter` 167–173 vs `_text_search` 228–235 |
| Analyze vs assistant orchestration | `analysis.run_analysis` 620–789 vs `assistant._stream_chat` 419–842 (assistant omits PHI redaction and most composer guards) |

#### P3-3 — Unused or ineffective settings

- `VERIFIER_LOCKED` / `verifier_locked`
- `MIN_QUOTE_MATCH` / `min_quote_match`
- workspace `safety` block (`verifierLocked`, `minQuoteMatch`)

(`CHUNK_BOILERPLATE_*`, `SEMANTIC_GATE_ENABLED`, `PHI_REDACTION_ENABLED`, `PHI_NER_ENABLED`, and the retention keys are consumed.)

#### P3-4 — Weak or redundant tests

| Test | Problem |
|---|---|
| `test_verifier_adversarial.py::test_precision_and_recall_are_perfect_on_the_set` | Re-runs the same fixed `CASES` asserted one-by-one by the first test; it cannot fail independently and adds no new behaviour. |
| `test_contract.py::test_openapi_contract_paths` | Only asserts path presence; does not validate schemas, status codes, auth, or response shapes. |
| `test_indexes.py::test_index_poll_retries_transient_mongot_errors` | Tests only the retry helper, not `ensure_vector_index`, filter definitions, or query construction. |
| `test_lifecycle.py::test_retired_chunks_are_not_retrievable` | Tests the `retrievable` helper only; does not test `_filter`/`_text_search` or a real query. |
| `test_permissions.py` | Tests dependency mocks for API routes; no repository-level tenant-isolation coverage. |
| `test_answer_checks.py` | Pins warning strings, not that warnings are displayed or that the answer is blocked. |
| `test_pipeline_flow.py` | Only happy-path single-question flow; no targeted fallback, ellipsis, drug/route swap, or composer mismatch. |
| `test_phi.py` | No assistant-chat path, no web-search path, no store-at-rest assertions. |
| `test_semantic_gate.py` | Covers reject-only semantics, but not backend errors, malformed JSON, or the 30-item cap. |

---

## 3. Invariant detail

This section records the audit-time detail. See §1.1 for the post-Phase 1A
status and the findings that remain open.

### I1 — Verifier admission

**Enforcing code**

- Normal path: `pipeline.answer_problem` 1316–1336 — every parsed item goes through `repair_item` → `verify_item`; failures go to `res["unverified"]`, not `res["items"]`. `on_topic` and `_conditional_applicability` can add issues.
- Semantic gate: `semantic_gate.apply_decisions` 68–107 — only explicit `entails: false` can remove; no code path adds.
- Deterministic fallback: `_deterministic_answer` 1952–2037 uses `_verified_payload` only.
- Lookup mode: `pipeline.analyze` 2643–2661 uses `_deterministic_answer`.

**Tests**

- `test_verifier.py::test_valid_item_passes`, `test_fabricated_quote_is_rejected`, `test_altered_number_is_rejected`, `test_negation_flip_is_rejected`, `test_dropped_population_is_rejected`, `test_strength_escalation_is_rejected`, `test_unknown_citation_is_rejected`.
- `test_verifier_adversarial.py::test_every_case_matches_its_expected_decision`.
- `test_semantic_gate.py::test_rejection_removes_a_verified_item`, `test_confirmation_never_changes_the_deterministic_result`, `test_gate_cannot_admit_an_item_the_verifier_rejected`, `test_unknown_ids_and_malformed_decisions_are_ignored`, `test_partial_status_is_recomputed_when_one_item_remains`.
- `test_pipeline_flow.py::test_single_question_flow_returns_verified_citation`.

**Verdict:** `PARTIAL`.

**Bypass:** targeted fallback 1408–1445 (P0-4). Secondary: the normal path’s `entry["recommendation"]` uses `it["quote"]` (1328), not the model’s recommendation, so the displayed recommendation is always source wording; the targeted path (1395) uses `it["rec"]` and the fallback (1434) uses the source sentence.

### I2 — Quote and citation

**Enforcing code**

- `verify_item` 509–510: every quote fragment must be `_norm`-contained in the cited source.
- `sources_from_chunks` 372–404 and `_cite` 429–448: citations carry chunk/document/workspace/section/page/strength.
- `assign_run_citations` 842–892: `C` ids are assigned from retrieved sources; item citations are remapped.
- `answer_problem` 1332–1333 only attaches a citation when `tag` is among retrieved sources.

**Tests**

- `test_verifier.py::test_fabricated_quote_is_rejected`, `test_unknown_citation_is_rejected`.
- `test_case_planning.py::test_run_citations_are_global_and_reuse_shared_chunks`.

**Verdict:** `PARTIAL`.

**Bypass:** ellipsis stitching (P0-1); `_norm` removes quotes/punctuation and normalizes hyphens/whitespace, which is acceptable typographic normalization but means the displayed quote is not byte-verbatim; unverified items also receive citations (UI labels them rejected).

### I3 — Quote-match threshold and configuration lock

**Enforcing code**

- Strict containment: `verify_item` 509–510.
- Repair threshold: `repair_item` 535–545, default `0.88`; called at 1318 and 1385 without a threshold.
- Config: `Settings.verifier_locked` 134, `Settings.min_quote_match` 135; workspace `safety` block at `workspaces.py:49–51`.

**Tests**

- None for ellipsis, the 0.88 threshold, or the lock. `test_env_example.py:168–172` only checks that `VERIFIER_LOCKED=false` in `.env.example` fails the env-value consistency check.

**Verdict:** `PARTIAL`.

**Bypass paths**

1. Ellipsis stitching (P0-1): each fragment is individually contained, so a composite quote passes.
2. `MIN_QUOTE_MATCH` is never read: changing it has no effect. `repair_item` always uses 0.88.
3. `VERIFIER_LOCKED` is never read: request bodies and published workspace config cannot change verifier behavior because no code consumes the setting. `default_config` hardcodes `verifierLocked: True`, and the publish endpoint stores arbitrary config, but no verifier path reads it. So the lock cannot be bypassed through request/workspace settings today — it also cannot lock anything.
4. `.env.example` Tier-1 validation can be bypassed with a `# deploy-override: <reason>` comment (test at 175–181), but again the value has no runtime effect.

### I4 — Support ratio and clinical atoms

**Enforcing code**

- `support_ratio` 472–476; threshold `< 0.5` at 512.
- `units.number_issues` 259–317: each recommendation number must be literal in the source, or convertible to a source quantity; same-value quantities must have compatible units.
- `_valid_medications` 182–217: drug substring in concatenated evidence, dose numbers subset of `known_numbers`, citation IDs subset of `known_ids`; returns at most 10.
- `_empiric_items` 1851–1918: negation marker filter, token overlap, number subset; returns at most 5.
- Composer: `known_numbers = _numbers(evidence_text + " " + snapshot_text)` 2066; extra numbers dropped by `_drop_unsupported_numbers` 2133–2142, 2163–2165; unknown citations fatal 2143–2145.

**Tests**

- `test_verifier.py::test_altered_number_is_rejected`, `test_dropped_population_is_rejected`.
- `test_units.py` (10 tests: mass/volume/count conversions, mismatches, dose forms, literal masking).
- `test_answer_numbers.py` (2 tests: drop only offending sentences; keep numbers when none forbidden).
- `test_labs_registry.py::test_deterministic_medication_parser_keeps_real_drugs`.

**Verdict:** `PARTIAL`.

**Exact threshold:** accept `ratio >= 0.50`; reject only `< 0.50`. Numerator: recommendation words of 4+ letters, excluding `STOP`, mapped to first 5 characters, counted if that stem appears anywhere in the source. Denominator: number of such recommendation words. No sentence boundary, order, or citation scope.

**Atoms not individually checked**

- **Drug:** no per-item check in `verify_item`; `_valid_medications` only checks that the drug string appears somewhere in the concatenated evidence.
- **Route:** never checked.
- **Frequency:** never checked.
- **Duration:** only numeric presence, not the unit/semantics of duration.
- **Population:** only `scope_issues`’ fixed lexicon; `_answer_checks` warnings for `patientApplication`/medication population, not `bottomLine`.
- **Monitoring:** never checked.

### I5 — Scope, negation, conditions

See P0-3 for the exact detection list and the 15 verified misses. Additional notes:

- `QUALIFIERS` uses substring prefixes (`neonat`, `pregnan`, `cirrho`), so variants match, but words outside the list do not.
- The qualifier check is one-directional: a recommendation that drops a quote qualifier is only caught if the qualifier is in the list; a recommendation that **adds** a non-listed qualifier is not caught.
- `RESTRICTIVE` only catches pediatric restriction in the quote when the recommendation has no pediatric term; it does not catch adult-only restriction in the quote.
- `NEG` is a boolean polarity comparison, not a semantic negation check; “contraindicated”, “of no benefit”, “not indicated”, “withhold”, “deprescribe” are not in the regex.
- `COND_REC` accepts any of `if`, `when`, `only`, `without`, etc., so replacing a precise condition with a broad one still passes.

**Tests:** `test_verifier.py::test_negation_flip_is_rejected`, `test_dropped_population_is_rejected`; `test_answer_checks.py` (peds/severe warnings); `test_case_planning.py::test_conditional_recommendation_is_rejected_when_resource_available` covers a different check (`_conditional_applicability`).

**Verdict:** `PARTIAL`.

### I6 — Strength

**Enforcing code:** `STRONG`/`SOFT` 468–469; `verify_item` 513–514.

**Tests:** `test_verifier.py::test_strength_escalation_is_rejected` (one case).

**Verdict:** `PARTIAL`.

**Bypass:** see P0-6. The check is a one-way vocabulary trigger, not an ordered scale; it does not catch `suggest` → `recommended` or `should` → `must`.

### I7 — Retrieval eligibility

**Enforcing code**

- `analysis.retrievable` 30–32: `indexStatus == "indexed"` and not `superseded`.
- `AtlasRetriever._filter` 167–173: workspace, `indexStatus=indexed`, `guidelineStatus` final (or final+draft when `include_draft`).
- `_text_search` 228–235: same workspace/index/status filters.
- Post-filters at 294 and 317 apply `retrievable` to vector and text results.
- `indexing.index_document` 44–57: rejects superseded documents and requires at least one accepted chunk.
- `content.accepted_chunks` 596–609: workspace + document + `status=accepted`.
- `link_supersession` 168–171: sets `superseded=True` and `indexStatus="superseded"`.
- Chunk text edits clear `embedding`, `embeddingText`, and set `indexStatus="not_indexed"` (chunks.py 127–150; content.py 414–420).

**Tests**

- `test_lifecycle.py::test_retired_chunks_are_not_retrievable` (helper only).
- `test_index_errors.py::test_shape_and_policy_errors_are_not_retryable` (superseded indexing error).
- `test_chunking_carry.py` (embedding carry rules).
- No test constructs the Atlas filter or the text-search filter.

**Verdict:** `ENFORCED, NOT TESTED`.

**Residual risk:** `_filter`/`retrievable` do not check `supersededBy` alone (P2-6); `includeDraft` can be turned on by a published workspace config (`run_analysis` 659), which is a deliberate configuration path but should be reviewed as a safety-relevant setting.

### I8 — Unverified text labelling

**Safe paths**

- `_deterministic_answer` 1952–2037 uses `_verified_payload` only; `_status_message` yields not-covered text.
- Lookup mode uses `_deterministic_answer`.
- `problem.unverified` is rendered as “Rejected by the verifier” with issue bullets (`AskPage.tsx:1160–1181`).
- Assistant general fallback is labelled “General medical information — not guideline-verified.” (790–793).
- Assistant retrieved evidence is labelled “not a validated recommendation for this question” (794–799).
- Assistant web results are labelled “not guideline evidence” (768–771, 806–807).
- Warnings include missing facets, draft citations, rerank failure, and `answer.checks` (2662–2682).

**Paths that reach the clinician without verifier verification**

| Path | Code | Verification | Display |
|---|---|---|---|
| `bottomLine` | `compose_answer` 2082–2084, 2104 | Only numbers/citations; no entailment | Main answer, no “unverified” label (`AskPage.tsx:749`) |
| `patientApplication` | 2105 | Only peds/adult/severity warnings | Main answer, no label (`AskPage.tsx:762`) |
| `rationale[].text` | 2085–2102 | One-token overlap with cited item at most | “Why” list, no label |
| `uncertainty[]` | 2107–2111 | None | Answer section |
| `missingData[]` | 2112–2116 | None | Answer section |
| `nextSteps[]` | 2117–2121 | None; citation text scanned for IDs only | Answer section |
| `medications[]` | 2123–2125; `_valid_medications` 182–217 | Drug substring, dose number set, citation IDs only | Structured medication table |
| `empiricTherapy[]` | 2126–2129; `_empiric_items` 1851–1918 | Token/number overlap only | Structured table |
| `conflicts[]` | 2166; `detect_conflicts` 1686+ | Heuristic polarity/drug match | Conflict panel |
| `answer.checks` | 2168; 2681–2682 | Deterministic warnings | Warning banner; non-blocking |
| `sources[].excerpt` | 1265–1273 | Raw retrieved guideline text | Evidence panel (source, not recommendation) |
| `open_chunk` text | assistant 645–650 | Raw chunk text | Chat message with chunk metadata/status |
| Tool summaries/results | assistant 557–575, 616–677 | Deterministic | Tool timeline; web results labelled |
| Proposal summaries | `proposals.create_proposal`/`resolve_proposal` | Deterministic | “No corpus change”/proposal panel |
| `answer.abbreviations` | `analysis` 770–789 | Derived mapping | Answer metadata |

**Verdict:** `PARTIAL`. The largest gap is P0-5 (composer), followed by P0-4 (fallback items presented as verified), P1-1 (assistant raw PHI), and P2-5 (empiric items).

### I9 — Citation assignment

**Enforcing code:** `assign_run_citations` 842–892; `_cite` 429–448; composer 2143–2165; `_verified_payload` 1494–1536.

**Tests:** `test_case_planning.py::test_run_citations_are_global_and_reuse_shared_chunks`; `test_answer_evaluation.py` (annotation/scoring, not the run citation path).

**Verdict:** `PARTIAL`. See P2-1. Every retrieved chunk gets a `C` id, including uncited chunks; the composer only requires one used id anywhere; the assistant uses `citations=[]` for tool messages.

**Residual risk:** `assign_run_citations` keys by `chunkId` or a 200-char normalized text prefix; two different chunks with the same prefix could collide, though chunk IDs are normally present.

### I10 — PHI egress

**Disabled redaction:** `PHI_REDACTION_ENABLED=false` disables `prepare_run` and `/analyze/extract` redaction; this is a deliberate deployment switch but has no warning at startup.

**Outbound inventory**

| # | Call site | Destination | Payload | Redaction |
|---|---|---|---|---|
| 1 | `pipeline.make_plan`/`question_plan` 971, 2456 | Colab or external/Groq LLM | `run.llmText` (analyze) | **Yes**, if enabled |
| 2 | `case_snapshot.extract_case_snapshot` via `pipeline.analyze` 2544 | Colab or external LLM | `run.llmText` | **Yes**, if enabled |
| 3 | `api/v1/analyze.py:extract_case` 168–173 | Colab or external LLM | `body.message` after `phi.redact` | **Yes**, if enabled |
| 4 | `analysis.AtlasRetriever.retrieve` → `inference.embed` 282 | Colab embedding server | Query variants (analyze: redacted text) | **Yes** on analyze; **No** on assistant |
| 5 | `analysis.AtlasRetriever.retrieve` → `inference.rerank` 341 | Colab reranker | Query + guideline chunk texts | **Yes** on query; guideline text is corpus |
| 6 | `pipeline.answer_problem` 1295 | Colab or external/Groq LLM | Redacted patient/snapshot + guideline context | **Yes** on analyze; **No** on assistant |
| 7 | `semantic_gate.run_semantic_gate` 129–132 | Colab or external/Groq LLM | Verified recommendation + quote | No PHI expected; guideline wording |
| 8 | `pipeline.compose_answer` 2071 | Colab or external/Groq LLM | Verified items + snapshot (redacted on analyze; `pinned` memory on assistant) | **Yes** on analyze; **No** on assistant |
| 9 | `assistant.AtlasRetriever.retrieve` 521, 707 | Colab embedding server | Raw message + history | **No** |
| 10 | `assistant.pipeline.answer_problem` 716 | Colab or external/Groq LLM | Raw message, pinned memory, guideline context | **No** |
| 11 | `assistant.pipeline.compose_answer` 729–732 | Colab or external/Groq LLM | Raw `pinned` memory + verified items | **No** |
| 12 | `assistant.backend.generate_low_reasoning` 773 | Colab or external/Groq LLM | Raw message + history + memory + evidence | **No** |
| 13 | `assistant._web_search` 172–185, 213–258 | DuckDuckGo (`WEB_SEARCH_API_URL` or html.duckduckgo.com) | Raw query | **No** |
| 14 | `Indexing` embedding (`indexing.py` 76–112) | Colab embedding server | Accepted chunk text | No PHI redaction; corpus is expected guideline text |
| 15 | Model catalog (`model_registry`) | Provider model-list endpoints | No user text | N/A |
| 16 | Auth email (`smtp`) | SMTP server | Email address / verification link | N/A (account data) |

**What is logged**

- `analysis_canceled`: run id, stage.
- `answer_llm_response`: problem title, character count, finish reason, reasoning tokens, max tokens — no prompt text.
- `verifier_decisions`: problem title, accepted/rejected counts, up to 10 rejected quotes/issues — guideline text, not case text.
- `answer_composer_failed`: error string; can include the offending number set.
- `semantic_gate_failed` / `semantic_gate_decisions`: error string; gate decisions include recommendation prefixes/reasons.
- `web_search_failed` / `web_search_html_failed`: `str(exc)`; an `httpx` HTTP error usually includes the request URL with query parameters, so the raw query can land in logs (subject to pattern scrubbing).
- `conversation_compacted`: conversation id, counts.
- `retention_cycle`: counts only.
- `scrub_phi` (`core/logging.py:13–18`) applies `redact_identifiers` to **top-level string fields only**; nested lists/dicts are not traversed. `rejected_details` is a list of dicts, so it is not scrubbed (it contains guideline quotes). `audit.details` is nested and not scrubbed.
- Stored at rest: `runs.inputText` raw, `runs.llmText` redacted, `runs.inputHash`, `runs.caseSnapshot` (extracted from redacted text), `messages.content` raw, `conversations.title` raw, `conversation_memory.facts` derived from raw text, `proposals.payload` may contain raw chunk text, `audit_events.details` may contain names/filenames.

**Verdict:** `PARTIAL`. Analyze path is enforced; assistant path is not (P1-1). Nested log fields are a secondary gap.

### I11 — Tenant isolation

Full inventory in §5.1. API-layer enforcement is consistent: every route in `api/v1/documents.py`, `chunks.py`, `assistant.py`, `analyze.py` calls `require_workspace_access`, and most repository reads include `workspaceId`. The data layer is not uniformly scoped (21 queries), and worker paths trust `_id`/`jobId` payloads.

**Tests:** `test_permissions.py::test_non_member_cannot_access_workspace`, `test_viewer_cannot_perform_editor_action`, `test_role_ranking` — API dependency only. No repository isolation test.

**Verdict:** `PARTIAL`. No confirmed cross-tenant HTTP exploit; P1-2 is a defense-in-depth and future-caller risk.

### I12 — Retention and audit

**Enforcing code:** `retention.run_retention` 22–77; `workers/settings.py:34` (`cron(retention_task, hour=3, minute=15)`); `workers/tasks.py:retention_task` 184–187.

- Terminal runs: `done|failed|canceled` only.
- Terminal jobs: `done|failed` only.
- Conversations: stale by `updatedAt`; then messages and `conversation_memory` by `conversationId`, then conversations.
- Audit events: older than `retention_audit_days` (default 2555 days), excluding `retentionProtected` summaries.
- No workspace filter on retention (intentional global sweep).
- A content-free `retention.purged` summary is written before audit events are deleted; it carries `retentionProtected: true` and survives every later sweep.
- `audit_events` writes go only through `audit.log_event`; deletes happen only in this sweep (enforced by `test_audit_coverage.py`).

**Tests:** `test_retention.py::test_retention_deletes_only_terminal_expired_records`, `test_retention_is_noop_on_empty_database`; `test_audit_coverage.py` (audit inventory, worker events, protected purge summary, helper-only writes); `test_env_example.py::test_all_retention_keys_are_tier1`.

**Verdict:** `PARTIAL` at audit time; see “Status after Phase 1A” for the post-fix status.

---

## 4. Synthetic repro commands

All commands use the system Python and the API package path:

```powershell
$env:PYTHONPATH='<repo>\services\api'
& C:\Users\abdom\AppData\Local\Programs\Python\Python313\python.exe <script>.py
```

Scripts used (under the OpenCode temp directory, not committed):

| Script | Finding | Output |
|---|---|---|
| `audit_repro.py` | P0-2 | ceftriaxone route flip, vancomycin→linezolid, norepinephrine→epinephrine all `issues=[]` |
| `audit_scope_misses.py` | P0-1, P0-3 | 15 scope/negation/condition misses `issues=[]`; stitched combination `issues=[]` |
| `audit_fallback.py` | P0-4 | `status: ok`, negated bacteriuria sentence accepted, `unverified: []` |
| `audit_composer.py` | P0-5 | epinephrine `bottomLine`/`patientApplication`, `checks=[]`, `source: llm` |
| `audit_strength.py` | P0-6 | `suggest`→`recommended` and `should`→`must` pass |
| `audit_targeted.py` | P0-2 (targeted path) | linezolid recommendation accepted against a vancomycin quote |
| `audit_structured.py` | P0-2 | wrong route/frequency/duration/population retained; `_empiric_items` accepts “Start dialysis immediately.” |

No production data or network calls were used. The scripts are retained outside the repository only for reproducibility.

---

## 5. Inventories

### 5.1 Queries lacking `workspaceId`

**Documents**

| File:line | Function | Query |
|---|---|---|
| `repositories/content.py:181` | `set_document_status` | `documents.update_one({"_id": document_id})` |
| `repositories/content.py:192` | `set_document_profile` | `documents.update_one({"_id": document_id})` |
| `repositories/content.py:210` | `mark_profile_stale` | `documents.update_one({"_id": document_id})` |
| `repositories/content.py:226` | `mark_index_failure` | `documents.update_one({"_id": document_id})` |
| `repositories/content.py:240` | `clear_index_failure` | `documents.update_one({"_id": document_id})` |
| `repositories/content.py:252` | `set_chunk_qa` | `documents.update_one({"_id": document_id})` |
| `services/documents.py:22` | `_document_or_404` | `documents.find_one({"_id": document_id})` |

**Chunks**

| File:line | Function | Query |
|---|---|---|
| `repositories/content.py:481` | `merge_chunks` | `chunks.find({"documentId": document_id})` |
| `repositories/content.py:515` | `merge_chunks` | `chunks.update_many({"_id": {"$in": [...]}})` |
| `repositories/content.py:615` | `update_chunk_index` | `chunks.update_one({"_id": chunk_id})` |

**Runs/jobs**

| File:line | Function | Query |
|---|---|---|
| `services/analysis.py:627` | `run_analysis` | `runs.find_one({"_id": run_id})` |
| `services/analysis.py:634` | `run_analysis` (cancel poll) | `runs.find_one({"_id": run_id}, {"status": 1})` |
| `repositories/runs.py:91` | `update_run` | `runs.update_one({"_id": run_id})` |
| `repositories/runs.py:165` | `find_job_by_run` | `jobs.find_one({"runId": run_id})` |
| `repositories/runs.py:181` | `update_job` | `jobs.update_one({"_id": job_id})` |
| `workers/tasks.py:19` | `_load_job` | `jobs.find_one({"_id": job_id})` |

**Conversations/messages**

| File:line | Function | Query |
|---|---|---|
| `repositories/conversations.py:67` | `update_conversation` | `conversations.update_one({"_id": conversation_id})` |
| `repositories/conversations.py:109` | `add_message` (increment) | `conversations.update_one({"_id": conversation_id})` |
| `repositories/conversations.py:120` | `list_messages` | `messages.find({"conversationId": conversation_id})` |
| `repositories/conversations.py:131` | `recent_messages` | `messages.find({"conversationId": conversation_id})` |
| `repositories/conversations.py:78` | `delete_conversation` (message delete) | `messages.delete_many({"_id": {"$exists": True}, "conversationId": conversation_id})` |

**Count: 21.** All are called after a workspace-scoped route check or from a worker job created by one, so no direct HTTP exploit was demonstrated. The invariant is not enforced at the data layer.

Scoped for comparison: `content.get_document` (71), `get_chunk` (388), `list_documents`, `list_chunks`, `accepted_chunks` (596), `runs.get_run` (68), `runs.get_job` (120), `jobs.find_active_document_job` (151), `conversations.get_conversation` (61), `delete_conversation` conversation delete (75), `conversation_memory.*`, and both Atlas retrieval filters.

### 5.2 Audit-event coverage for corpus mutations

All audit writes go through `services/audit.py:log_event`; `tests/test_audit_coverage.py` fails if a route or worker action in the inventory stops emitting its event, or if anything else writes, mutates, or deletes `audit_events` outside the helper and the retention sweep.

| Mutation | Route/service | Audit action | Status |
|---|---|---|---|
| Document upload | `documents.py:84` | `document.uploaded` | Audited |
| Document update | `documents.py:197` | `document.updated` | Audited |
| Document delete | `documents.py:273` | `document.deleted` | Audited |
| Chunking plan update | `documents.py:373` | `document.plan_updated` | Audited |
| Chunk-QA fix | `documents.py:459` | `chunk_qa.fix_applied` | Audited |
| Parse/chunk/index/profile/chunk-QA enqueue | `_enqueue_document_job` 542–574 | `document.<job_type>_queued` | Audited |
| Parse worker (pages/status) | `workers/tasks.py:parse_document_task` | `document.parsed` / `document.parse_failed` | Audited |
| Chunk worker (replace chunks) | `workers/tasks.py:chunk_document_task` | `document.chunked` / `document.chunk_failed` | Audited |
| Index worker (embeddings/status) | `workers/tasks.py:index_document_task` | `document.indexed` / `document.index_failed` | Audited |
| Profile worker (`documentProfile`) | `workers/tasks.py:profile_document_task` | `document.profiled` / `document.profile_failed` | Audited |
| Chunk-QA worker (`document.chunkQA`) | `workers/tasks.py:chunk_qa_task` | `document.chunk_qa_completed` / `document.chunk_qa_failed` | Audited |
| Chunk update | `chunks.py:102` | `chunk.updated` | Audited |
| Chunk archive | `chunks.py:159` | `chunk.archived` | Audited |
| Chunk bulk accept | `chunks.py:189` | `chunk.bulk_accepted` | Audited |
| Chunk merge | `chunks.py:218` | `chunk.merged` | Audited |
| Config draft | `config.py:45` | `config.drafted` | Audited |
| Config publish | `config.py:71` | `config.published` | Audited |
| Rule create/update/delete | `rules.py` | `rule.created` / `rule.updated` / `rule.deleted` | Audited |
| Test-case create/update | `tests.py` | `test_case.created` / `test_case.updated` | Audited |
| Test-case delete | `tests.py:82` | `test_case.deleted` | Audited |
| Test-case run | `tests.py:run_tests` | `test_case.runs_started` | Audited |
| Abbreviations rebuild | `guidelines.py:69` | `abbreviations.rebuilt` | Audited |
| Proposal create/apply/reject | `proposals.py:41/203/225` | `proposal.created/applied/rejected` | Audited |
| Analyze start | `analyze.py:start_analysis` | `analyze.started` | Audited |
| Analyze worker completion | `workers/tasks.py:analyze_run_task` | `analyze.completed` / `analyze.failed` | Audited |
| Analyze cancel | `analyze.py:176` | `analyze.canceled` | Audited |
| Conversation create/delete | `assistant.py` | `conversation.created` / `conversation.deleted` | Audited |
| Memory fact add/delete/clear | `assistant.py` | `conversation.memory_fact_added` / `_deleted` / `conversation.memory_cleared` | Audited |
| Workspace/member changes | `workspaces.py` | `workspace.created/updated/deleted`, `workspace.member_added/updated/removed` | Audited |
| Inference settings | `inference.py:47` | `inference.settings_updated` | Audited |
| Retention deletions | `retention.py:run_retention` | `retention.purged` (protected, content-free counts written before the purge) | Audited |

### 5.3 Tests that would not catch the P0 findings

| Finding | Missing test |
|---|---|
| P0-1 stitch | `verify_item` with `...` across two sentences that yields a new composite statement |
| P0-2 atoms | drug/route/frequency/duration/population swaps; 0.50 boundary; snapshot number masking a dose |
| P0-3 scope | adult→all, setting→all, comorbidity dropped, `contraindicated` flip, timing/condition weakened |
| P0-4 fallback | `answer_problem` with `NOT_FOUND` and an on-topic but irrelevant/negated source sentence |
| P0-5 composer | `compose_answer` with a wrong drug and valid citation; assert non-empty `checks` or rejection |
| P0-6 strength | `suggest`→`recommended`, `should`→`must`, empty strength metadata |

---

## 6. What could not be determined

1. **Live Atlas index definitions.** This audit read the application filters, not the deployed `chunks_vector`/`chunks_search` index JSON. A misconfigured index that omits a filterable field could change I7/I11 behaviour.
2. **Production data state.** The audit cannot confirm that every superseded document has both `superseded=True` and `indexStatus="superseded"`, or that all chunks carry `workspaceId`.
3. **Actual inference provider routing.** The code routes external/Groq only in `hybrid` mode; this audit did not inspect deployment env values, API keys, or the Colab server’s own logging.
4. **External provider retention.** Whether Groq/OpenAI/DuckDuckGo log or retain prompts/queries is outside this repository.
5. **UI rendering of every warning/field.** The audit read `AskPage.tsx` for `bottomLine`/`patientApplication`/`unverified`; a full UI pass for every composer field was not performed.
6. **Legal sufficiency of retention windows.** Defaults are 365/90/365/2555 days; this audit only verifies code behaviour, not policy.
7. **Semantic gate judge quality.** The gate is reject-only, but its clinical accuracy depends on the model; only the fail-open and cap behaviour were audited.

---

## 7. Bottom line

At audit time:

- The strongest parts are the normal verifier pipeline (I1/I2), the deterministic fallback/lookup answer, retrieval eligibility, terminal-only retention, and the analyze-path PHI redaction.
- The most serious clinical risks are the targeted fallback (P0-4), the composer narrative (P0-5), the 50%-stem verifier with no atom checks (P0-2), ellipsis stitching (P0-1), the narrow scope/condition lexicon (P0-3), and strength escalation (P0-6).
- The most serious privacy/tenant risks are the assistant’s unredacted outbound paths (P1-1), the 21 unscoped repository queries (P1-2), and incomplete audit coverage (P1-3).
- No changes to safety logic, verifier thresholds, PHI handling, retention, or migrations were made by this audit. No Phase 1 work was started.

**After Phase 1A:** P0-1, P0-4, P0-5 and the structural P1 items are fixed
(§1.1). The remaining clinical risks are the verifier's support/atom coverage
(P0-2), scope/condition lexicon (P0-3), strength escalation (P0-6), and the
accuracy/selection residuals tracked as P2-1, P2-2, P2-5 and P2-7. The remaining
privacy residuals are raw PHI at rest/nested logs (P1-1) and database-level
audit immutability (P1-3); both are documented and neither is silently claimed
as closed.

**After Phase 2:** P0-2, P0-3 and P0-6 are fixed (support ratio 0.75,
per-item drug/route/frequency/duration/population atoms, expanded
negation/condition rules and ordered strength scale); the verifier ratchet
has no remaining xfails. A separate drug/plan atom verifier
(`plan_verifier.py`) now covers canonical entity IDs, dose numbers/units,
interaction existence, 5MCC separation, blocked safety gates and dose-rule
review state. The clinical residuals still open are P2-1 (claim-level
citations), P2-2 (narrow non-blocking `_answer_checks`), P2-5 (empiric item
selection) and P2-7 (assistant general fallback); the privacy residuals remain
P1-1 raw PHI at rest/nested logs and P1-3 database-level audit immutability.
