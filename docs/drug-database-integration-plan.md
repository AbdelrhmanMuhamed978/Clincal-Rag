# Drug database integration plan

**Research prototype. Not validated. Do not use with patient data or for clinical decisions.**

This document is a design plan, not an implementation. It describes how to use the
decrypted databases at `D:\craftanything\genebrandex\decrypted` to move the platform
from "guideline answer" to "full treatment plan" while keeping the current safety
boundaries and without pretending that unreviewed vendor content is clinical truth.

## 1. Executive summary

The decrypted files are seven SQLite databases from a drug-reference/product
application. They are complementary, not interchangeable:

- **Lexicomp Lexi-Drugs (`lxp2102.db`)** is the primary adult drug monograph source:
  2,504 monographs, 117 section labels, 150,977 fields, including adult dosing
  (98.0% of drugs), renal adjustment (92.7%), contraindications (96.8%), warnings
  (98.2%), monitoring (79.0%), pregnancy (95.9%) and interactions sections.
- **Lexi pediatric/neonatal (`npd2102.db`)** has 1,355 pediatric/neonatal-oriented
  monographs with a similar section model. Use it for pediatric/neonatal dosing, not
  as a duplicate adult source.
- **Martindale (`mrd2102.db`)** has 1,610 monographs (1,550 with fields). Use it for
  international nomenclature, off-label/global uses and narrative context; it is not
  the primary US dosing source.
- **Lexicomp interactions (`ddi2102.db`)** has 8,066 interaction monographs over 3,468
  generic items. It is useful but visibly incomplete in this snapshot (for example,
  warfarin–amiodarone and warfarin–fluconazole are absent, while
  warfarin–clopidogrel and simvastatin–clarithromycin are present). Absence of a pair
  must never be treated as "no interaction."
- **5-Minute Clinical Consult (`cco2102.db`, `f5cc_*` tables)** has 733 condition
  documents with Basics, Diagnosis, Treatment, Follow-up and Algorithm fields (537
  have Treatment, 533 have Follow-up). Use it for treatment-plan structure and
  follow-up checklists, not as guideline evidence.
- **Product catalog (`gbx2102.db`)** has 16,644 products, 2,253 active ingredients,
  41,282 ingredient links, 88 forms and 1,363 companies. It is the local
  product/formulary/price layer, and it supplies the key links: `Lexi_id`,
  `Lexi_GlobalId`, `Mart_id`.
- **Lexicomp calculators (`clc2102.db`)** has 217 calculator documents. Treat it as a
  later source of deterministic formulas, not as narrative RAG content.

The core recommendation is to build a **structured drug-knowledge plane** next to
the existing guideline RAG, not to paste the SQLite HTML into the guideline chunk
index. The guideline pipeline answers "what does the guideline recommend?"; the
drug plane answers "what is this drug, what dose has been validated for this
indication/population, what contraindicates it, and what does it interact with?".
A deterministic treatment-plan orchestrator combines those two planes with patient
facts, and the LLM is allowed to narrate only what the orchestrator has already
verified.

## 2. What the current platform already does

The existing guideline path is deliberately narrow:

- `services/api/app/rag/pipeline.py` plans problems, retrieves chunks, extracts
  candidate recommendations, verifies quotes against the retrieved source, and
  composes an answer.
- `ANSWER_COMPOSER_PROMPT` says: "Use ONLY the verified recommendations and case
  snapshot below. Do not use outside knowledge. Do not add a dose, threshold,
  condition, or patient-specific order that is not present in the verified items."
- `services/api/app/rag/drugs.py` is only a static vocabulary of common drug words.
- `services/api/app/rag/facts.py` extracts a small set of patient values and
  medication names from case text.
- `services/api/app/rag/units.py` performs unit-aware quantity checks.

Two consequences follow:

1. **Do not inject drug-monograph text into the current `chunks` collection or relax
   the current prompt.** That would mix guideline evidence with vendor content and
   make the existing "verified recommendation" contract meaningless.
2. **Drug data needs its own provenance, schema, verifier and answer labels.** A
   Lexicomp dose is not a guideline recommendation; it is a drug-label fact. A 5MCC
   treatment checklist is neither a guideline recommendation nor a drug label.

## 3. Data inventory and joins

Measured on the decrypted files in this workspace on 2026-12-14. Counts are from the
SQLite tables themselves; they are not a claim that every row is clinically valid.

| File | Contents | Key tables / counts | Important join / caveat |
|---|---|---|---|
| `lxp2102.db` | Lexicomp Lexi-Drugs monographs | `Lexi_Document` 5,375 total; chapter 2 "Lexi-Drugs" 2,504; chapter 1 "Master Monographs" 1,604; `Lexi_Field` 150,977; `Lexi_Field_Label` 454; main iPhone view 117 labels | `Lexi_Document._id` matches GBX `ActiveIngredient.Lexi_id`; `globalid` matches GBX `Lexi_GlobalId` and NPD `globalid`. One duplicate title exists. Use chapter 2 and dedupe by `globalid`; treat chapter 1 as legacy unless a needed drug is missing. |
| `npd2102.db` | Pediatric/neonatal monographs | `pdh_document` 1,355; `pdh_field` 50,598; view 22891 has 76 labels | `globalid` overlaps LXP global IDs. Only 212 of the GBX Lexi IDs have an NPD global-ID match, because GBX is an adult product catalog; absence is not a coverage failure. |
| `mrd2102.db` | Martindale monographs | `mart_document_shortened` 1,610; `mart_field` 18,915; 38 labels | **Join on `mart_field.document_id = mart_document_shortened.mart_id`, not `_id`.** 1,550 documents have fields; 1,576 of 1,577 GBX Mart IDs match. |
| `ddi2102.db` | Lexicomp interactions | `item` 13,403 rows (3,468 generic `brand_id IS NULL`, rest brands); `monograph` 8,066; `severity` 4; `onset` 6; `reliability` 7 | `monograph.object_id` and `precipitant_id` point to `item.item_id`, not `item._id`. Resolve generic row first, then brand/combo. Keep raw severity/risk; do not invent a severity mapping without vendor documentation. |
| `cco2102.db` | 5-Minute Clinical Consult condition content | 733 distinct `document_id`; `f5cc_indexitem` 5,906; 6,351 document links; 7,010 fields; 537 Treatment docs; 533 Follow-up docs | `f5cc_field.document_id` joins through `f5cc_indexitem_document`. HTML-heavy; strip to structured sections. Use for checklists, not citations of guideline evidence. |
| `gbx2102.db` | Local product catalog | `Medicine` 16,644 (16,305 with ingredient rows); `ActiveIngredient` 2,253; `Medicine_ActiveIngredient` 41,282; `Company` 1,363; `Form` 88; units 13 | `ActiveIngredient` has `Lexi_id`, `Lexi_GlobalId`, `Mart_id`. Prices and product names look Egypt-market-specific; record a snapshot date and do not reuse as clinical dosing. `persons` (16,507) contains product-like names, not patients; exclude it, plus `favorites` and `history`. |
| `clc2102.db` | Lexicomp calculators | `clc_document` 217; `clc_field` 1,754; labels include Calculator, Equation, Dosage and Administration | HTML/JS-like content; only safe, reviewed formulas should become executable calculators later. |

### LXP section coverage (chapter 2, 2,504 drugs)

| Section label | Drugs | Share | Use |
|---|---:|---:|---|
| Dosing: Adult | 2,455 | 98.0% | primary adult dose source |
| Dosing: Pediatric | 1,577 | 63.0% | cross-check; NPD is primary for pediatric |
| Dosing: Renal Impairment: Adult | 2,321 | 92.7% | renal bands and adjustments |
| Dosing: Hepatic Impairment: Adult | 2,313 | 92.4% | hepatic adjustment |
| Contraindications | 2,424 | 96.8% | hard-stop screen |
| ALERT: US Boxed Warning | 722 | 28.8% | warning flag |
| Use: Labeled Indications | 2,496 | 99.7% | indication matching |
| Warnings/Precautions: Comprehensive | 2,460 | 98.2% | warnings |
| Monitoring Parameters | 1,978 | 79.0% | monitoring plan |
| Pregnancy Considerations | 2,402 | 95.9% | pregnancy screen |
| Breast-Feeding Considerations | 2,348 | 93.8% | lactation screen |
| Adverse Reactions | 2,436 | 97.3% | patient/clinician detail |
| Drug Interactions: Avoid Concomitant Use | 2,448 | 97.8% | interaction cross-check |

The content is substantial: `Dosing: Adult` alone is about 6.1 million characters
and `Warnings/Precautions: Comprehensive` is about 11.2 million characters. This is
why it must be parsed structurally instead of dumped into chunks.

## 4. Design principles

1. **Separate evidence classes.** Guideline recommendation, drug-label fact, 5MCC
   checklist item, patient input and deterministic calculation are different types.
   Every displayed field carries its class and source ID.
2. **Structured first, narrative second.** Doses, routes, frequencies, renal bands,
   contraindications and interactions are structured records. The LLM never invents
   a dose or converts units on its own.
3. **Source quote for every fact.** Each dose rule and interaction stores the exact
   source field and character span/text. If a fact cannot be tied to a source,
   it is not shown as a fact.
4. **Unreviewed is not usable for dosing.** Parsed dose rules start as
   `review.status = "unreviewed"`. Only pharmacist-approved rules can be emitted
   in a medication order block. Unreviewed content can be shown as "reference only"
   with a banner, never as a calculated dose.
5. **Guideline wins on indication; label wins on dose safety.** If the guideline and
   label disagree, show both and block automatic plan generation for that drug.
6. **Interaction absence is unknown, not safe.** The DDI snapshot is incomplete;
   every plan shows the interaction check provenance and says when a pair was not
   found.
7. **No PHI in drug knowledge.** Drug collections are global and contain no patient
   identifiers. Synthetic evaluation cases only.
8. **License before ingestion.** Lexicomp, Martindale, 5MCC and Lexi-Comp calculators
   are proprietary. Do not ship, embed into external prompts, or expose them beyond
   the license terms. This is a gate, not a footnote.

## 5. Architecture

```
Patient case (synthetic or de-identified)
        │
        ▼
[1] Patient context extractor  (facts.py + weights, eGFR, allergies, pregnancy, meds)
        │
        ├──► [2] Guideline RAG (existing pipeline)  ──► verified guideline recommendations
        │
        ├──► [3] Drug entity resolver              ──► canonical drug IDs
        │           │
        │           ├──► drug_products (GBX: local form/strength/price)
        │           ├──► drug_monographs (LXP/NPD/MRD: sections + provenance)
        │           ├──► drug_dose_rules (curated structured rules)
        │           └──► drug_interactions (DDI + LXP cross-check)
        │
        ├──► [4] Disease-plan checklist (5MCC)     ──► follow-up/monitoring checklist
        │
        ▼
[5] Deterministic treatment-plan orchestrator
    candidate selection → safety gates → dose calculation → interaction screen
        │
        ▼
[6] Plan verifier (numeric/drug/interaction/citation atoms)
        │
        ▼
[7] LLM narrator (optional, local or licensed-permitting endpoint)
        │
        ▼
Structured treatment plan + warnings + citations + audit record
```

Keep the drug plane in **separate MongoDB collections** (or a separate
`clinical_drugs` database). Do not add it to the workspace-scoped `chunks`
collection. The existing `/eval/retrieval` and guideline verifier must remain
unchanged in behavior.

## 6. Proposed data model

Use explicit collection names and stable IDs. The following is a minimum schema, not
a final one.

### 6.1 `drug_entities`

```json
{
  "_id": "drug:amoxicillin",
  "canonicalName": "amoxicillin",
  "normalizedName": "amoxicillin",
  "synonyms": ["amoxil", "amoxicillin trihydrate"],
  "ingredients": ["amoxicillin"],
  "isCombination": false,
  "identifiers": {
    "lexiDocumentId": 6346,
    "lexiGlobalId": 5631,
    "martId": 1351237,
    "ddiItemId": 217,
    "atc": "J01CA04"
  },
  "sourceVersion": "lxp:1_patch_f:17"
}
```

### 6.2 `drug_products` (from GBX)

```json
{
  "productId": "gbx:187971854",
  "name": "amoxicillin 500mg ...",
  "canonicalDrugId": "drug:amoxicillin",
  "ingredientAmounts": [{"ingredient": "amoxicillin", "amount": 500, "unit": "mg"}],
  "form": "cap",
  "packSize": "12",
  "company": "...",
  "price": 8.1,
  "currency": "EGP",
  "market": "EG",
  "snapshotDate": "2026-12-12",
  "active": true
}
```

Product/price data is a convenience layer. Never derive a dose from a product name
alone; product names are noisy (`... 2st.`, mixed case, `[DSC]`, etc.).

### 6.3 `drug_monographs`

One document per source monograph, with the raw and cleaned sections preserved:

```json
{
  "drugId": "drug:amoxicillin",
  "source": "lexicomp",
  "sourceDocId": 6346,
  "chapter": "Lexi-Drugs",
  "version": "1_patch_f:17",
  "sections": [
    {"label": "Dosing: Adult", "fieldTypeId": 100,
     "rawHtml": "...", "text": "...", "sequence": 8}
  ],
  "fetchedAt": "2026-12-14T00:00:00Z"
}
```

Store `rawHtml` for re-parsing and `text` for display/search. Use a strict HTML
sanitizer; remove scripts/styles and resolve `<sub>`/`<sup>` carefully (for example
`alpha<sub>1</sub>-blocker`, `mg/kg/day`, `PaO2/FiO2`). The guideline corpus already
has comparator/extraction problems; do not repeat them in drug text.

### 6.4 `drug_dose_rules`

```json
{
  "ruleId": "lxp:6346:dosing-adult:0",
  "drugId": "drug:amoxicillin",
  "indication": "community-acquired pneumonia",
  "population": {"ageGroup": "adult", "minAge": 18, "weightBased": false},
  "route": "oral",
  "formulation": "immediate release",
  "dose": {"amount": 500, "unit": "mg", "perKg": false},
  "frequency": "every 8 hours",
  "duration": null,
  "maxDose": null,
  "renalBands": [
    {"minGfr": 30, "maxGfr": null, "dose": "no adjustment"},
    {"minGfr": 10, "maxGfr": 29, "dose": "250-500 mg every 12 hours"}
  ],
  "hepatic": null,
  "source": {
    "source": "lexicomp",
    "sourceDocId": 6346,
    "fieldLabel": "Dosing: Adult",
    "quote": "...exact source sentence..."
  },
  "extraction": {"method": "curated-parser", "confidence": "high"},
  "review": {"status": "unreviewed", "reviewer": null, "reviewedAt": null}
}
```

Rules to enforce in the schema/validator:

- Every numeric value in `dose`, `frequency`, `duration`, `maxDose` and `renalBands`
  must appear in `source.quote` (use the existing `units.py` logic, plus a plain
  numeric-token check).
- `indication` must not be empty; "usual dose" or "general dosing" is a separate
  rule with `indication: null` and must not be used as indication-specific therapy
  without an explicit display warning.
- `population` must distinguish adult, geriatric, pediatric, neonatal.
- `renalBands` must use explicit GFR units (`mL/min` or `mL/min/1.73 m²`), and never
  collapse the two.
- Weight-based rules record the weight basis (actual, ideal, adjusted) only when the
  source states it; otherwise `weightBasis: "unspecified"` and the orchestrator
  requires pharmacist review before calculation.
- Do not convert a renally adjusted rule into a normal rule. If no renal band
  matches, show "no matching renal rule" rather than guessing.

### 6.5 `drug_interactions`

```json
{
  "interactionId": "ddi:3428:871",
  "objectDrugId": "drug:warfarin",
  "precipitantDrugId": "drug:clopidogrel",
  "objectRaw": {"itemId": 3428, "name": "Warfarin"},
  "precipitantRaw": {"itemId": 871, "name": "Clopidogrel"},
  "severityRaw": 1,
  "severityLabel": "Major",
  "riskRaw": 3,
  "onsetRaw": null,
  "reliabilityRaw": 1,
  "summary": "Clopidogrel may enhance the anticoagulant effect of Warfarin.",
  "management": "Increase monitoring diligence for signs and symptoms of bleeding ...",
  "source": "ddi2102.db/monograph",
  "sourceVersion": "ddi2102 snapshot 2026-12-12"
}
```

Preserve raw codes and display labels. Do not infer a clinical action from `risk`
alone; the `management` text is the actionable field and must be quoted.

### 6.6 `disease_plans` (5MCC)

```json
{
  "conditionId": "cco:593064",
  "name": "Pneumonia, Bacterial",
  "icd10": ["J15.9"],
  "sections": {
    "basics": "...",
    "diagnosis": "...",
    "treatment": "...",
    "followUp": "...",
    "algorithm": "..."
  },
  "use": "plan-checklist-only",
  "source": "cco2102.db"
}
```

This content is for plan scaffolding and follow-up prompts. It must never be
presented as a guideline recommendation.

## 7. Entity resolution and the ID graph

Build a canonical drug dictionary before importing anything else:

1. Seed from GBX `ActiveIngredient` (2,253 rows; names are unique in this snapshot).
2. Attach LXP chapter-2 monographs by `Lexi_id` and `Lexi_GlobalId` (1,020 of 1,033
   GBX Lexi IDs match directly; dedupe the one duplicate title and the legacy
   chapter 1 by `globalid`).
3. Attach NPD by `globalid` for pediatric/neonatal monographs.
4. Attach Martindale by `Mart_id` (1,576 of 1,577 GBX Mart IDs match).
5. Resolve DDI `item` generic names against the dictionary. Exact normalized name
   matching already reaches 2,444 of 3,468 DDI generic names against LXP titles and
   853 against GBX ingredient names. For the remainder:
   - split combination names on ` and `, `/`, `,` and resolve each ingredient;
   - strip salts/hydrates and country suffixes such as `(CAN)`;
   - keep ambiguous matches as `unresolved` with the raw name visible;
   - never silently map a combination to one ingredient.
6. Add synonyms from LXP `Index Terms`, `Synonyms`, `Brand Names: US/Canada/International`,
   MRD `Synonyms`, and GBX product/ingredient names.
7. Build a small golden mapping file (start with 300 common drugs/brands) and run it
   as a regression test. Log every unresolved medication in test cases.

DDI coverage warning from this snapshot:

- Present: warfarin–clopidogrel (severity 1 Major, risk 3), simvastatin–clarithromycin
  (severity 1 Major, risk 5, management "contraindicated").
- Absent: warfarin–amiodarone, warfarin–fluconazole, warfarin–ketoconazole,
  warfarin–amoxicillin, apixaban–ketoconazole (ketoconazole is not even a generic DDI
  item in this snapshot).
- Therefore, the interaction screen must (a) query the DDI pair table, (b) also query
  LXP `Drug Interactions: Avoid Concomitant Use`, `Increased Effect/Toxicity` and
  `Decreased Effect` sections for both drugs, and (c) display a coverage warning when
  neither source has a pair. A "no pair found" result is not a clean bill of health.

## 8. ETL plan

### 8.1 Snapshot and provenance

- Copy the seven `.db` files into an immutable snapshot directory with SHA-256
  hashes, file mtimes and a manifest.
- Record LXP `version` (`productcode`, `version_id`, `build`), GBX snapshot date,
  and each database's maximum row ID.
- Never write to the source files. Open SQLite read-only (`mode=ro`).
- Exclude `persons`, `favorites`, `history`, and embedded media blobs from ingestion.

### 8.2 HTML cleaning

- Use a strict allowlist (paragraphs, lists, tables, emphasis, sub/sup). Remove
  scripts, styles, links to internal `urn:`/`index:` IDs, and hidden tooltips.
- Normalize Unicode: curly quotes, non-breaking spaces, soft hyphens; preserve
  clinical symbols such as `≥`, `≤`, `µ`, `°`.
- Convert tables to row/column text, not flat concatenation. The guideline corpus
  shows what happens when tables and comparators are flattened; the drug importer
  should do better.
- Keep section boundaries. Do not merge a dosing section with warnings.

### 8.3 Monograph import

- Import LXP chapter 2 (`Lexi-Drugs`) first, then chapter 1 only for drugs absent
  from chapter 2 (mark source as legacy).
- Join section labels through `Lexi_Field_Label` for view 22731; store the label
  sequence.
- For NPD, use view 22891 and mark `population: pediatric/neonatal`.
- For MRD, use view 26751 and join `mart_field.document_id = mart_document_shortened.mart_id`.
- Store section-level retrieval text in a `drug_section_index` with metadata
  `source`, `drugId`, `label`, `population`, `reviewStatus`. This can be embedded for
  narrative lookup, but it is a separate index from guideline chunks.

### 8.4 Dose-rule extraction

Do not start with all 2,504 drugs. Start with a curated formulary of 40–60 drugs
covering the 20 silver cases plus common sepsis/CAP/ARDS/HF/CKD/anticoagulation
scenarios. For each drug/indication:

1. Split `Dosing: Adult` (or NPD pediatric) into indication blocks using the
   monograph's own headings/sentences.
2. Extract candidate sentences containing a dose pattern and a frequency pattern.
3. Parse into the `drug_dose_rules` shape.
4. Reject any rule whose numeric tokens are not present in the source sentence.
5. Require a pharmacist to review and mark `pharmacist_approved` before the
   orchestrator can use it.
6. Keep the full source section attached so the UI can show "why this rule".

Renal tables are the hardest part: the amoxicillin `Dosing: Renal Impairment: Adult`
field contains a flattened table with GFR bands and three normal-dose columns. A
generic sentence parser will get this wrong. Treat renal bands as a separate,
manual-first curation task with explicit test cases. The same applies to pediatric
weight/age bands and maximum doses.

### 8.5 Interaction import

- Import all 8,066 `monograph` rows into `drug_interactions`.
- Map `object_id`/`precipitant_id` through `item.item_id`, preferring the generic
  `brand_id IS NULL` row; if absent, keep the brand row and mark `resolved: false`.
- Keep `severity_id`, `risk`, `onset_id`, `reliability_id` as raw values plus labels.
- Build a pair index on unordered `(objectDrugId, precipitantDrugId)`.
- Add a second source from LXP interaction labels for cross-checking. Record whether
  each drug pair was found in DDI, LXP, both, or neither.

### 8.6 GBX product import

- Import only products with at least one ingredient link (16,305 of 16,644).
- Decompose combination products into ingredient amount/unit rows.
- Normalize forms (`tab`, `cap`, `susp`, `vial`, `amp`, etc.) to a controlled list;
  keep the raw form.
- Keep price and snapshot date; mark all prices as "catalog snapshot, not a quote".
- Do not import `persons` (product-like names) or favorites/history.

### 8.7 5MCC and calculators

- Parse 5MCC sections by `f5cc_fieldlabel`; store each section separately. Use
  condition names and ICD codes from `f5cc_indexitem` to link to guideline problems.
- Mark all 5MCC content `use: plan-checklist-only`.
- For CLC, inventory formulas and classify which ones are safe deterministic
  calculators (for example ideal body weight, unit conversion, infusion tables).
  Do not execute arbitrary embedded scripts. Reimplement reviewed formulas in
  Python with unit tests, or leave them as reference text.

## 9. Treatment-plan orchestrator

This is the core of "full treatment plan". It must be deterministic before any LLM
narration.

### 9.1 Inputs

- De-identified/synthetic case text or structured patient context:
  - age, sex, pregnancy/lactation status;
  - weight and height (needed for weight-based dosing and renal indexing);
  - serum creatinine/eGFR or CKD stage;
  - hepatic impairment;
  - allergies and prior reactions;
  - current medications (with dose if available);
  - setting (outpatient/inpatient/ICU), local formulary/availability;
  - diagnosis/problem list (from the guideline planner or clinician).
- Guideline evidence: existing verified recommendations per problem, with citations.
- Drug candidates: resolved canonical drug IDs from the guideline text, plus
  indication-linked candidates from LXP labeled indications (only as alternatives,
  clearly separated from guideline-recommended drugs).

### 9.2 Step-by-step workflow

1. **Extract patient facts.** Reuse `facts.py`, extend it to weight, eGFR/CKD,
   allergies, pregnancy, hepatic status, and current medications. Missing required
   facts become explicit questions, not assumptions.
2. **Retrieve guideline evidence.** Run the existing guideline pipeline per problem.
   Keep the existing verifier and citation rules. If no verified recommendation
   exists, mark the problem "guideline not covered"; do not let drug data fill a
   guideline gap silently.
3. **Build the problem plan.** Optionally retrieve 5MCC checklists for structure and
   follow-up suggestions; label them as checklist content.
4. **Resolve candidate drugs.** Map every drug/class in the guideline recommendation
   to canonical IDs. If the guideline names a class (for example "third-generation
   cephalosporin"), use the class map to enumerate candidates, but keep the guideline
   wording as the primary citation.
5. **Fetch drug facts.** For each candidate, load:
   - labeled indications and off-label flags;
   - adult/pediatric dose rules (only approved rules);
   - contraindications, boxed warnings, warnings;
   - renal/hepatic rules;
   - pregnancy/lactation;
   - monitoring parameters;
   - product availability and forms from GBX;
   - interaction candidates with the patient's current medications.
6. **Run hard safety gates.** Block or flag:
   - documented allergy/hypersensitivity (including relevant class cross-reactivity);
   - contraindication for the indication/population;
   - pregnancy/lactation contraindication;
   - severe renal/hepatic rule mismatch;
   - weight missing when a weight-based rule is required;
   - renal function missing when a renal-cleared drug requires a band;
   - dose exceeds a stated maximum;
   - major interaction with a current medication where management says avoid;
   - guideline and label population/indication mismatch.
7. **Calculate doses deterministically.** Select the rule matching indication +
   population + route + renal/hepatic band. Compute weight-based doses from the
   recorded weight and rule; never let the LLM do arithmetic. Check max dose. If no
   approved rule matches, output `dose: null` with "dose rule not available" rather
   than a guess.
8. **Rank candidates.** Guideline-recommended, non-blocked candidates first; then
   alternatives with lower interaction burden, local availability, formulation fit.
   Show cost only as a secondary catalog field, never as the clinical reason.
9. **Compose the plan.** Fill the deterministic plan template (section 10). Every
   drug row carries its source IDs and safety status.
10. **Verify.** Run a plan verifier:
    - every drug is a canonical entity;
    - every dose numeric/unit exists in the selected approved rule;
    - every interaction shown exists in `drug_interactions`;
    - every guideline statement matches a verified guideline item;
    - every 5MCC item is labeled checklist, not guideline;
    - no unsupported medication, dose, route, frequency or duration;
    - no missing safety warning for a blocked gate.
11. **Narrate (optional).** The LLM may rewrite the structured plan into readable
    prose, but it receives only the already-verified plan object and must return
    the same values. Reject/regenerate any narration whose atoms do not match the
    structured plan. Better still: render the plan deterministically and use the LLM
    only for patient-friendly explanations.
12. **Audit and require review.** Store the input snapshot, source versions, rules
    fired, blocked gates, reviewer ID and final output. Show "requires clinician
    review" on every plan.

## 10. Plan output schema

The structured plan should be the source of truth; markdown/HTML is a view.

```json
{
  "planId": "plan:...",
  "status": "draft_requires_review",
  "caseSnapshot": {"age": 68, "sex": "M", "weightKg": 70, "eGFR": 35,
                   "allergies": ["penicillin"], "medications": ["warfarin"]},
  "problems": [
    {
      "title": "Community-acquired pneumonia",
      "guidelineEvidence": [
        {"text": "...", "citation": "C1", "sourceDocument": "cap-clinical-pathway-final-online.pdf"}
      ],
      "planChecklist": [
        {"text": "...", "source": "5MCC", "use": "checklist-only"}
      ],
      "drugOptions": [
        {
          "drugId": "drug:...",
          "displayName": "...",
          "role": "first-line|alternative",
          "indication": "...",
          "dose": {"amount": 500, "unit": "mg", "frequency": "every 8 hours",
                   "route": "oral", "duration": "5 days"},
          "doseRuleId": "lxp:...:dosing-adult:...",
          "doseRuleReview": "pharmacist_approved",
          "safetyStatus": "cleared|warning|blocked",
          "safetyReasons": [
            {"type": "allergy", "status": "blocked", "source": "drug_monographs"}
          ],
          "interactions": [
            {"with": "warfarin", "severity": "Major", "summary": "...",
             "management": "...", "source": "ddi2102.db/monograph"}
          ],
          "monitoring": ["..."],
          "productOptions": [
            {"name": "...", "form": "tab", "strength": "500 mg", "price": 8.1,
             "currency": "EGP", "snapshot": "2026-12-12"}
          ],
          "citations": ["C1", "drug:amoxicillin", "lxp:6346", "ddi:..."]
        }
      ],
      "safetySummary": ["No drug option is cleared until clinician review."],
      "missingData": ["weight", "renal function", "allergy history"]
    }
  ],
  "globalWarnings": [
    "Drug reference snapshots are unreviewed/partially reviewed and are not a prescription.",
    "Interaction database is incomplete; absence of a pair is not evidence of safety."
  ],
  "provenance": {"guidelineCorpus": "...", "lxpVersion": "1_patch_f:17",
                 "ddiSnapshot": "2026-12-12", "planVersion": "..."}
}
```

## 11. Integration with the current codebase

No code was changed for this plan. Suggested seams:

- `services/api/app/rag/drugs.py`: replace the static word set with a loader for
  the canonical drug dictionary and class map; keep a deterministic fallback for
  startup/tests.
- `services/api/app/rag/facts.py`: add weight, height, eGFR/CKD, allergies,
  pregnancy/lactation, hepatic status and structured medication list. Keep the
  existing extraction behavior for current tests.
- New `services/api/app/rag/drug_knowledge.py`: read-only queries over drug
  entities, monographs, dose rules, interactions and products.
- New `services/api/app/rag/dose_rules.py`: select a rule and calculate a dose; reuse
  `units.py` for unit checks and add explicit calculation tests.
- New `services/api/app/rag/treatment_plan.py`: deterministic orchestrator + plan
  verifier. Keep it separate from `pipeline.verify_item` so the guideline verifier
  contract is untouched.
- New `services/api/app/repositories/drugs.py`: Mongo queries and indexes.
- New `services/api/app/api/v1/treatment_plans.py`: an explicit endpoint such as
  `POST /workspaces/{id}/treatment-plans` (or a new workspace-less drug endpoint
  if the drug knowledge is global). Return the structured plan, flagged as draft.
- `services/api/app/models/schemas.py`: Pydantic models for plan input/output.
- `services/api/app/db/indexes.py`: unique indexes for `drug_entities`,
  `drug_dose_rules`, pair index for `drug_interactions`; do not alter the existing
  keyless-run index behavior while doing this.
- Configuration: `DRUG_KB_ENABLED=false` by default, `DRUG_KB_PATH`, snapshot date,
  `DRUG_RULE_REVIEW_REQUIRED=true`, `DRUG_PLAN_MAX_CANDIDATES`.
- Do not modify `ANSWER_COMPOSER_PROMPT` to allow drug data in the current
  guideline-only answer path. Add a new plan prompt or deterministic renderer.

## 12. Evaluation plan

Evaluate the drug plane separately from guideline retrieval, then end to end.

| Area | Test set | Metric | Release gate |
|---|---|---|---|
| Entity resolution | 300–500 drug/brand/salt/combo names | precision / recall / unresolved rate | precision ≥ 99%, recall ≥ 95%, no silent wrong mapping |
| Monograph import | 100 random LXP/NPD/MRD docs vs source | section/text fidelity, HTML residue, missing sections | 100% source-linked; 0 HTML tags; no dropped dosing sections |
| Dose rules | 200 pharmacist-labeled regimens (adult, pediatric, renal, max dose) | exact match, numeric provenance | ≥ 98% exact on curated drugs; 0 numeric values absent from source; 0 unsafe doses in gate suite |
| Interaction screen | 100 curated major pairs + 100 non-pairs + known gaps | recall, precision, gap reporting | 100% recall on curated major pairs; every "not found" shown as unknown; known gaps explicitly tested |
| Safety gates | synthetic allergy, pregnancy, renal, hepatic, weight-missing, max-dose cases | block/flag correctness | 100% on safety suite; no blocked drug emitted as cleared |
| Plan completeness | 50 synthetic cases (start with the 20 silver cases plus 30 drug-focused cases) | required sections filled, missing-data prompts | ≥ 90% complete; every missing value is null + explicit prompt |
| Grounding | all plan outputs | citation coverage, unsupported drug/dose/route/frequency count | 100% drug rows cited; 0 unsupported atoms |
| Retrieval (guideline) | existing 20-case no-LLM audit | target-doc recall, full phrase recall, cross-doc rate | improve from 67.7%/40%/12 chunks @5 to ≥ 90%/80%/<10% before relying on plan drug choice |
| Clinician review | pilot plans | unsafe recommendation rate, useful-plan rating | 0 unsafe recommendations; 100% reviewed before any external use |

The retrieval baseline in `data/real-eval/CHUNKING_QUALITY.md` is a reminder that
the guideline side still needs work: at k=5, only 8/20 cases retrieve every expected
phrase, target-document recall is 67.7%, and CKD/dyslipidemia miss their own
guidelines. A treatment plan cannot be safer than the evidence retrieval feeding it.

## 13. Phased roadmap

Estimates assume one engineer plus part-time pharmacist review; they are planning
estimates, not commitments.

### Phase 0 — Legal and scope gate (1–2 days)

- Confirm license terms for Lexicomp, Martindale, 5MCC and calculators: local
  storage, derivative extraction, display, and whether any content may be sent to
  an external LLM.
- Decide initial market/formulary (Egypt product catalog? US labeling?) and whether
  the first release is adult only.
- Write down the permitted source list and redaction rules.
- **Exit:** written go/no-go for each database. If a source is not licensed for the
  intended use, do not ingest it; substitute an open source or drop the feature.

### Phase 1 — Canonical drug dictionary + local products (3–5 days)

- Snapshot all DBs; build the ID graph; import GBX products and ingredients.
- Resolve LXP/NPD/MRD/DDI names; create a golden mapping file.
- Add read-only repositories and indexes.
- **Exit:** ≥95% of GBX ingredients map to a canonical entity; 300-name mapping test
  passes; no `persons`/favorites/history imported.

### Phase 2 — Monograph and checklist ingestion (5–7 days)

- Clean and store LXP/NPD/MRD sections; parse 5MCC sections and condition links.
- Build the section-level retrieval index with source metadata.
- Add a simple "drug fact lookup" API/UI for review.
- **Exit:** 100% of selected monographs have section coverage and provenance; HTML
  audit passes; 5MCC content is labeled checklist-only.

### Phase 3 — Curated dose rules + renal/pediatric safety (3–4 weeks)

- Start with 40–60 drugs tied to the silver cases and common syndromes.
- Build parser assistance, but require pharmacist review for every rule.
- Build the deterministic dose calculator and safety-gate test suite.
- **Exit:** 200-regimen test set ≥98% exact; 100% numeric provenance; safety suite
  passes; every exposed rule is pharmacist-approved.

### Phase 4 — Interaction graph + LXP cross-check (3–5 days)

- Import DDI, resolve IDs, add LXP interaction-section cross-check.
- Validate known pairs and known gaps; build the pair query and coverage warning.
- **Exit:** 100 curated major pairs recalled; missing-pair warning present; no
  "safe" claim from absence.

### Phase 5 — Treatment-plan orchestrator + verifier + UI (2–3 weeks)

- Implement the workflow in section 9 and the plan schema in section 10.
- Add the draft-plan endpoint, deterministic rendering, and audit record.
- Keep the LLM narrator optional and constrained; default to deterministic output.
- **Exit:** 20 silver cases + 30 drug-focused synthetic cases generate plans with
  100% cited drug rows and 0 unsupported atoms; all flagged draft/requires review.

### Phase 6 — Clinician evaluation and hardening (2 weeks)

- Pharmacist/clinician review of plan outputs; measure unsafe recommendations and
  completeness; fix gaps.
- Re-run the guideline no-LLM retrieval audit and full live answer eval.
- **Exit:** release decision. Until then the banner remains: research prototype,
  not validated, no patient data, no clinical decisions.

## 14. Illustrative workflow (synthetic, not medical advice)

Synthetic case: 68-year-old man with community-acquired pneumonia, eGFR 35,
penicillin allergy (rash), current medication warfarin. This illustration shows the
orchestration and refusal behavior; it is not a prescription.

1. Guideline RAG returns the CAP recommendation with its source chunk. If retrieval
   misses the CAP target document (currently 33% target recall at k=5), the problem
   is marked "guideline evidence incomplete" before drug selection.
2. The entity resolver maps "amoxicillin" and any alternative agents to canonical
   IDs.
3. Amoxicillin retrieves a dose rule and renal bands, but the allergy gate blocks it
   because penicillin is documented. The UI shows the blocked reason and the LXP
   contraindication/allergy section; it does not emit a dose.
4. Any macrolide/fluoroquinolone candidate is screened against warfarin. If DDI has
   no pair, the screen queries LXP interaction sections and displays "no pair found
   in DDI; review LXP/clinical pharmacist" rather than "safe".
5. If the guideline offers an alternative that passes allergy, renal, pregnancy and
   interaction gates and has an approved dose rule, the plan shows it as a
   guideline-supported option with dose, monitoring and citations. If not, the plan
   says "no fully verified option; clinician/pharmacist review required."
6. The plan verifier checks every number against the approved rule and every
   guideline sentence against the existing verifier. The LLM only narrates the
   structured plan; it cannot add a drug or dose.

## 15. Risks and mitigations

| Risk | Why it matters | Mitigation |
|---|---|---|
| License violation | Lexicomp/Martindale/5MCC/calculators are proprietary | Phase 0 legal gate; no external LLM transmission without permission; keep content behind licensed deployment |
| DDI incompleteness | Missing warfarin–amiodarone/fluconazole in this snapshot | LXP interaction cross-check; explicit "not found ≠ safe" warning; never market as complete interaction checker |
| Dose parsing error | High-risk, complex text and flattened renal tables | Curated 40–60 drugs first; pharmacist-approved rules only; numeric provenance; null when unsure |
| Guideline/drug conflict | Guideline and label may differ by population/indication | Show both; block automatic plan on conflict; clinician resolves |
| US labeling vs local catalog | Lexicomp is US-oriented; GBX is Egypt-market product data | Separate labels/provenance; local product layer is availability only |
| 5MCC misuse | Checklist content is not guideline evidence | `use: plan-checklist-only`; never cite as guideline; verifier rejects it in guideline fields |
| Weight/renal assumptions | Wrong weight basis or eGFR units can cause unsafe dosing | Require explicit inputs; record weight basis; separate mL/min vs mL/min/1.73 m²; refuse when missing |
| Alert fatigue | Too many warnings can hide real blocks | Hard-stop vs warning tiers; show only actionable rules; audit override reasons |
| Data staleness | Product/price snapshots and label versions age | Snapshot dates/version in every record; refresh process; show staleness in UI |
| PHI leakage | Drug DB is global, but patient context and logs can leak | Synthetic/de-identified cases only; exclude `persons`; redact logs; no external calls with patient text |

## 16. Decisions needed before implementation

1. **License position** for each source, especially whether monograph text may be
   embedded and sent to the configured LLM provider.
2. **Initial scope:** adult only or adult + pediatric? Which syndromes/drugs are in
   the first 40–60 drug formulary?
3. **Primary source precedence:** LXP for adult dosing, NPD for pediatric, MRD for
   international/off-label context; confirm with clinical/pharmacy governance.
4. **Market/formulary:** use GBX Egypt product catalog for local availability, or a
   different formulary? How often is the catalog refreshed?
5. **Plan output:** structured JSON + deterministic renderer only, or LLM narration
   (with a strict atom verifier)? Which provider is allowed to receive
   license-restricted content?
6. **Clinical governance:** who are the pharmacist/clinician reviewers, what is the
   sign-off workflow, and what audit fields are required?
7. **Interaction policy:** what happens when DDI has no pair but LXP has a warning,
   or when both are silent? The proposed default is "unknown, pharmacist review",
   not "safe".

## Appendix A — Key SQL joins

```sql
-- LXP monograph sections (main view)
SELECT d._id, d.globalid, d.title, l.label, f.content
FROM Lexi_Document d
JOIN Lexi_Field f ON f.document_id = d._id
JOIN Lexi_Field_Label l
  ON l.fieldtype_id = f.fieldtype_id AND l.view_id = 22731
WHERE d.chapter_id = 2
ORDER BY d._id, l.sequence;

-- MRD sections (note: join on mart_id, not _id)
SELECT d.mart_id, d.mart_name, l.label, f.content
FROM mart_document_shortened d
JOIN mart_field f ON f.document_id = d.mart_id
JOIN mart_viewfield l
  ON l.fieldtype_id = f.fieldtype_id AND l.view_id = 26751;

-- NPD pediatric sections
SELECT d._id, d.globalid, d.title, l.label, f.content
FROM pdh_document d
JOIN pdh_field f ON f.document_id = d._id
JOIN pdh_viewfield l
  ON l.fieldtype_id = f.fieldtype_id AND l.view_id = 22891;

-- DDI pair (object/precipitant are item.item_id, not item._id)
SELECT m._id, m.severity_id, m.risk, m.onset_id, m.reliability_id,
       m.summary, m.management,
       o.name AS object_name, p.name AS precipitant_name
FROM monograph m
JOIN item o ON o.item_id = m.object_id AND o.brand_id IS NULL
JOIN item p ON p.item_id = m.precipitant_id AND p.brand_id IS NULL;

-- GBX ingredient to monograph links
SELECT ai.Name, ai.Lexi_id, ai.Lexi_GlobalId, ai.Mart_id
FROM ActiveIngredient ai;

-- 5MCC condition sections
SELECT d.document_id, il.name AS condition_name, l.label, f.content
FROM f5cc_field d
JOIN f5cc_fieldlabel l ON l.fieldtype_id = d.fieldtype_id
LEFT JOIN f5cc_indexitem_document idl
  ON idl.document_id = d.document_id
LEFT JOIN f5cc_indexitem il ON il._id = idl.indexitem_id
WHERE d.document_id = ?;
```

## Appendix B — Baseline numbers to beat

From `data/real-eval/CHUNKING_QUALITY.md` (no-LLM audit, 20 assistant-drafted cases,
40 guidelines):

- Retrieval @5: app recall 74.3%, precision 73.0%, target-document recall 67.7%,
  full expected-phrase coverage 8/20, target-document miss 2/20, cross-document
  chunks 12.
- Retrieval @10: app recall 82.0%, target-document recall 77.0%, full coverage 11/20,
  target-document miss 1/20, cross-document chunks 28.
- Chunking: 12,936 chunks; median 1,371 chars; 20.3% ≥2,000 chars; 7.8% exceed the
  approximate 512-token embedding window; 5.8% under 300 chars; 72.4% have a
  section; 1.8% have strength; 0.1% have semantic labels; 15.0% are reference-like;
  99.4% table-row retention overall but 38.5% for GOLD; 92.9% page-text retention.
- Coverage: 39/40 documents reached their own top-5/top-10; the one miss (GOLD) was
  a filename-query artifact and was retrieved with a clean clinical query.

These are the retrieval/chunking gates the drug plan should not regress.
