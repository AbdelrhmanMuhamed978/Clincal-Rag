# E1 recommendation-phrase line sample (not in a recommendation unit)

Source: S2 cache (`structure_v3|target=220|header=basic|max=500`) and page text
(`icu_pages.json`). Detection rule is the same as `scripts/chunk_audit.py`: a page
line matching `RECOMMENDATION_PHRASE_RE` whose normalized text is not a substring
of any recommendation-tagged chunk text on that page.

Sampling: undetected lines were deduplicated by normalized text and 20 were picked
at evenly spaced positions across the document (ARDS had only 3 unique undetected
lines, so all 3 were labeled). Labels: `missed recommendation` = the line states a
recommendation/directive (including remarks, table footnotes, summary-list copies
and restatements of a recommendation detected elsewhere); `rationale text` =
evidence/background, headings, captions, methods or other non-directive prose.

| Document | Phrase lines | Undetected (occ) | Undetected (unique) | Sampled | Missed recommendation | Rationale text |
|---|---:|---:|---:|---:|---:|---:|
| ARDS.pdf | 13 | 5 | 3 | 3 | 3 | 0 |
| KDIGO-2026-AKI-AKD-Guideline-Public-Review-Draft-March-2026.pdf | 304 | 250 | 234 | 20 | 16 | 4 |
| meningitis IDSA.pdf | 37 | 31 | 31 | 20 | 12 | 8 |
| pulmonary embolism ESC 2019.pdf | 157 | 31 | 31 | 20 | 12 | 8 |
| Surviving-Sepsis-Campaign_international-guidelines-for-management-of-sepsis-and-septic-shock-2026_Intensive-Care-Med.pdf | 59 | 59 | 59 | 20 | 17 | 3 |
| VAP. IDSA.pdf | 155 | 118 | 96 | 20 | 14 | 6 |
| **Total** | | | | **103** | **74** | **29** |

## ARDS.pdf

| # | Page | Line (truncated) | Label | Note |
|---:|---:|---|---|---|
| 1 | 4 | Recommendation. We recommend that | missed recommendation | duplicate 'Recommendation.' summary box; same recommendation is detected as a rec unit |
| 2 | 6 | Recommendation. We suggest that adult | missed recommendation | duplicate 'Recommendation.' summary box; same recommendation is detected as a rec unit |
| 3 | 7 | Recommendation. We suggest that | missed recommendation | duplicate 'Recommendation.' summary box; same recommendation is detected as a rec unit |

## KDIGO-2026-AKI-AKD-Guideline-Public-Review-Draft-March-2026.pdf

| # | Page | Line (truncated) | Label | Note |
|---:|---:|---|---|---|
| 1 | 18 | Practice Point 1.6.1.1: Age specific references ranges should be used when serum | missed recommendation | Practice Point 1.6.1.1 not in a rec unit |
| 2 | 43 | 2 days of intensive care unit (ICU) admission or AKI onset should be considered as it | missed recommendation | Practice Point 5.12.1.1 not in a rec unit |
| 3 | 72 | deemed to have AKD which can last for up to 3 months. Resolution of AKD should be | missed recommendation | narrative definition/guidance: AKD resolution before 3 months |
| 4 | 94 | When electronic AKI detection is pursued, it should be embedded within a broader, | missed recommendation | narrative implementation guidance: electronic AKI detection |
| 5 | 110 | elevated urinary [TIMP-2]*[IGFBP7] concentrations suggest that measurement of [TIMP-2]*[IGFBP7] can be a valuable tool to identify people who can benefit from postoperative | rationale text | evidence narrative (TIMP-2*IGFBP7) |
| 6 | 128 | Recommendation 2.6.1: For critically ill children at risk for AKI, we suggest using the | missed recommendation | Recommendation 2.6.1 duplicate in detailed chapter (summary copy detected) |
| 7 | 148 | The choice and intensity of hemodynamic monitoring should be tailored to the | missed recommendation | narrative guidance: tailor hemodynamic monitoring |
| 8 | 165 | Diuretics should be used with close monitoring of volume status, urine output, fluid | missed recommendation | narrative guidance: diuretics with close monitoring |
| 9 | 176 | intervention.459 Staff should be trained in correct cuff placement, inflation pressures, and | missed recommendation | implementation guidance: staff training for cuff placement |
| 10 | 183 | data suggest that this combination may improve kidney function in some people with | rationale text | evidence narrative (midodrine + octreotide) |
| 11 | 189 | early nutrition in ventilated adults with shock [NUTRIREA-2]) suggest that the risks of | rationale text | evidence narrative (NUTRIREA-2) |
| 12 | 202 | Recommendation 3.12.4.1: We recommend a single dose of theophylline be given to | missed recommendation | Recommendation 3.12.4.1 duplicate in detailed chapter (summary copy detected) |
| 13 | 242 | that the recommendation for intravenous crystalloids for CA-AKI prophylaxis should be | missed recommendation | scope guidance: apply crystalloid rec to high-risk CA-AKI |
| 14 | 261 | Recommendation 5.1.1: For adults with AKI, we recommend a strategy of deferred | missed recommendation | Recommendation 5.1.1 duplicate in detailed chapter (summary copy detected) |
| 15 | 287 | selection should be proportional to patient weight and vessel diameter to ensure adequate | missed recommendation | narrative guidance: dialysis catheter size selection |
| 16 | 301 | Practice Point 5.5.3: Unfractionated or low-molecular-weight heparin should be | missed recommendation | Practice Point 5.5.3 duplicate in detailed chapter (summary copy detected) |
| 17 | 314 | mortality; AKI resolution) and should be prescribed to support organ dysfunction resolution | missed recommendation | narrative guidance: UFNET intensity prescription |
| 18 | 341 | The timing of follow-up should be individualized based on patient-specific risk | missed recommendation | narrative guidance: individualize follow-up timing |
| 19 | 354 | (Table 59). Patient and caregiver education should be developmentally appropriate, culturally | missed recommendation | narrative guidance: patient/caregiver education |
| 20 | 390 | recommendation (Level 1, “we recommend” or Level 2, “we suggest”) and the overall | rationale text | methods: explanation of grading levels |

## meningitis IDSA.pdf

| # | Page | Line (truncated) | Label | Note |
|---:|---:|---|---|---|
| 1 | 2 | should be governed by the patient’s age and by various conditions that may have predisposed the patient to meningitis. | rationale text | background: choice of empiric therapy |
| 2 | 2 | specific questions that should be addressed in the patient with | rationale text | scope/roadmap sentence |
| 3 | 3 | Management algorithm for infants and children with suspected bacterial meningitis. “Stat” indicates that the intervention should be | rationale text | figure caption |
| 4 | 3 | What Specific CSF Diagnostic Tests Should Be Used | rationale text | question heading |
| 5 | 4 | Management algorithm for adults with suspected bacterial meningitis. “Stat” indicates that the intervention should be done emergently. | rationale text | figure caption |
| 6 | 4 | several rapid diagnostic tests should be considered to determine | missed recommendation | narrative diagnostic recommendation (rapid tests should be considered) |
| 7 | 8 | d Addition of an aminoglycoside should be considered. | missed recommendation | table footnote recommendation |
| 8 | 8 | Proven Bacterial Meningitis?, below) should be initiated as soon | missed recommendation | narrative: empiric therapy should start ASAP |
| 9 | 8 | analysis, antimicrobial therapy should be initiated. Targeted | missed recommendation | narrative: antimicrobial therapy should be initiated |
| 10 | 8 | the assumption should be that antimicrobial resistance is likely. | missed recommendation | narrative guidance: assume resistance for initial therapy |
| 11 | 10 | e Addition of an aminoglycoside should be considered. | missed recommendation | table footnote recommendation |
| 12 | 11 | c Higher dose recommended for patients with pneumococcal meningitis. | missed recommendation | table footnote: higher dose recommended |
| 13 | 12 | pneumococcal meningitis (A-I). Some experts would only administer adjunctive dexamethasone if the patient had moder-ate-to-severe disease (Glasgow Coma Scale score, ≤11). However, we think that adjunctive dexamethason... | missed recommendation | graded statement in rationale (dexamethasone A-I); restates detected rec |
| 14 | 12 | Specific Antimicrobial Agents Should Be Used for Treatment? | rationale text | question heading |
| 15 | 12 | testing is performed, antimicrobial treatment should be modified for optimal therapy. Our recommendations (with alternative suggestions), based on the isolated microorganism, are | missed recommendation | narrative: modify treatment after susceptibility testing |
| 16 | 14 | dose of an antimicrobial agent that should be administered | rationale text | evidence gap (no data define exact dose) |
| 17 | 15 | antimicrobial therapy are recommended prior to reshunting as | missed recommendation | narrative: 7 days recommended before reshunting |
| 18 | 15 | bacilli, a 10–14-day course of antimicrobial therapy should be | missed recommendation | narrative: 10-14 day course should be used |
| 19 | 15 | the clinical response. Some experts also suggest that consideration be given to a 3-day period off antimicrobial therapy to | missed recommendation | expert suggestion (3-day off-therapy period); restates detected rec |
| 20 | 15 | What Specific Criteria Should Be Used for Outpatient | rationale text | question heading |

## pulmonary embolism ESC 2019.pdf

| # | Page | Line (truncated) | Label | Note |
|---:|---:|---|---|---|
| 1 | 5 | Is recommended or is indicated | rationale text | ESC class wording table row |
| 2 | 8 | suggest that VTE will increasingly pose a burden on health systems worldwide in the years to come. | rationale text | epidemiology/background |
| 3 | 8 | Time trend analyses in European, Asian, and North American populations suggest that case fatality rates | rationale text | evidence narrative |
| 4 | 15 | confirm PE, although other sources suggest that the positive predictive value of a high-probability lung | rationale text | evidence narrative |
| 5 | 15 | Several studies suggest that data acquisition in single-photon emission CT (SPECT) imaging, with or | rationale text | evidence narrative |
| 6 | 24 | positive end-expiratory pressure should be applied with caution. Tidal volumes of approximately 6 mL/kg | missed recommendation | narrative ventilatory guidance (PEEP caution, 6 mL/kg tidal volume) |
| 7 | 25 | the RV and ultimately cause a reduction in systemic CO [239]. Experimental studies suggest that | rationale text | experimental evidence |
| 8 | 25 | (partly) obstructed to unobstructed vessels [241]. Although experimental data suggest that levosimendan may | rationale text | experimental evidence |
| 9 | 26 | be taken early, when a good outcome is still possible. Thrombolytic therapy should be considered; once a | missed recommendation | narrative: thrombolysis should be considered in arrest |
| 10 | 26 | primary reperfusion treatment will be necessary. UFH is also recommended for patients with serious renal | missed recommendation | narrative: UFH recommended in severe renal impairment/obesity |
| 11 | 27 | in this regard. UFH may be administered during continuous infusion of alteplase, but should be discontinued | missed recommendation | narrative guidance on UFH during thrombolysis; also in detected rec unit |
| 12 | 28 | bleeding complications was 10% in one of these cohorts [294]. These results should be interpreted with caution, | rationale text | evidence caveat |
| 13 | 37 | high risk for bleeding). Bleeding risk assessment should be used to identify and treat modifiable bleeding | missed recommendation | bleeding risk assessment should be used; also in detected rec unit |
| 14 | 37 | was also the case for studies on extended anticoagulation with VKAs [330, 331]. This fact should be taken | missed recommendation | practical guidance: account for trial exclusions in triage |
| 15 | 38 | dose of the NOACs apixaban (2.5 mg b.i.d.) or rivaroxaban (10 mg o.d.) should be considered | missed recommendation | reduced-dose NOAC after 6 months should be considered; also in detected rec unit |
| 16 | 43 | converted to UFH ⩾36 h prior to delivery. The UFH infusion should be stopped 4−6 h prior to | missed recommendation | peripartum UFH management; also in detected rec unit |
| 17 | 44 | coagulopathy [423]. Awareness of AFE should be integral to the education of involved physicians and to | missed recommendation | education/system recommendation; also in detected rec unit |
| 18 | 47 | Post-operative ECMO is recommended as the standard of care in PEA centres [461]. Early post-operative | missed recommendation | post-op ECMO recommended; also in detected rec unit |
| 19 | 47 | emergency lung transplantation with ECMO. After PEA, patients should be followed in CTEPH centres to | missed recommendation | follow-up in CTEPH centres; also in detected rec unit |
| 20 | 48 | hospital. Evaluation of the patients 3–6 months after the acute PE episode is recommended to assess the | missed recommendation | 3-6 month evaluation recommended; also in detected rec unit |

## Surviving-Sepsis-Campaign_international-guidelines-for-management-of-sepsis-and-septic-shock-2026_Intensive-Care-Med.pdf

| # | Page | Line (truncated) | Label | Note |
|---:|---:|---|---|---|
| 1 | 10 | guidelines). We used the language “we recommend” | rationale text | GRADE wording methods |
| 2 | 11 | Shock (Sepsis-3) [1]. In clinical practice, diagnosis of sepsis and septic shock should be based on holistic clinical | missed recommendation | ungraded practice statement (diagnosis based on holistic assessment) |
| 3 | 14 | and adaptable in all geographic settings and should be a | rationale text | research priority statement |
| 4 | 16 | cultures should be collected as soon as possible to avoid | missed recommendation | narrative: blood cultures ASAP; restates detected rec 7 |
| 5 | 16 | cultures should be collected before administration of | missed recommendation | narrative: blood cultures before antimicrobials; restates detected rec 7 |
| 6 | 16 | Remark: Consideration should be given to individual | missed recommendation | Remark attached to a recommendation |
| 7 | 17 | clinical context should be considered when ordering fluid | missed recommendation | narrative guidance: consider clinical context for fluids |
| 8 | 18 | peripheral IV lines [136]. Recent data suggest that clini-cians [137] and hospital policies [138] are more comfortable with peripheral vasopressor administration | rationale text | evidence narrative (clinician comfort with peripheral vasopressors) |
| 9 | 19 | should be used. Vasopressors should be | missed recommendation | Remark/continuation: MAP target and titration |
| 10 | 22 | antimicrobial therapy should be administered without | missed recommendation | quoted guidance: antimicrobials without delay |
| 11 | 23 | 23. Adults with sepsis or septic shock should be rapidly | missed recommendation | numbered recommendation 23 in summary list missed by adapter |
| 12 | 24 | Remark: Empiric antifungal therapy should be considered | missed recommendation | Remark: empiric antifungal therapy should be considered |
| 13 | 29 | in settings with high-quality laboratory services avail-able, so the risk of undetected MDR pathogens should be | missed recommendation | narrative guidance: weigh undetected MDR risk before de-escalation |
| 14 | 33 | guidelines [65, 66], we recommend using crystalloids as | missed recommendation | narrative: recommend crystalloids first-line; restates detected rec 43 |
| 15 | 35 | with sepsis or septic shock who require fluid resuscitation for circulatory failure, we suggest using an individualized approach compared with a non-individualized | missed recommendation | quoted prior guideline recommendation (individualized fluid approach) |
| 16 | 39 | mean arterial pressure at target, inotropes should be | missed recommendation | Remark: inotropes added to vasopressors |
| 17 | 44 | acute hypoxemic respiratory failure should be weighed | missed recommendation | implementation consideration: weigh HFNC integration against oxygen supply |
| 18 | 53 | ment) should be integrated into the treatment plan, | missed recommendation | narrative: palliative care consultation should be integrated |
| 19 | 55 | suggest that adult survivors of hospitalization with sepsis or septic shock be provided with the opportunity to | missed recommendation | explicit suggestion for follow-up services; duplicate of detected rec unit |
| 20 | 56 | should be referred for formal diagnostic evaluation and | missed recommendation | narrative: refer mental-health symptoms for formal evaluation |

## VAP. IDSA.pdf

| # | Page | Line (truncated) | Label | Note |
|---:|---:|---|---|---|
| 1 | 1 | antibiotic resistance, we recommend that the antibiogram | missed recommendation | executive-summary recommendation (antibiogram) |
| 2 | 3 | 1. In patients with suspected VAP, we recommend including | missed recommendation | summary recommendation list (S. aureus coverage) |
| 3 | 4 | 1. We recommend that all hospitals regularly generate and disseminate a local antibiogram, ideally one that is tailored to | missed recommendation | summary recommendation list (local antibiogram) |
| 4 | 5 | indicated, we suggest a regimen including piperacillin-tazo-bactam, cefepime, levofloxacin, imipenem, or meropenem. | missed recommendation | duplicate of detected rec 3 (MSSA regimen) |
| 5 | 6 | XV. What Antibiotics Should Be Used for the Treatment for MRSA | rationale text | question heading |
| 6 | 7 | Remarks: Patient-specific factors that should be considered | missed recommendation | Remark: patient-specific factors to consider |
| 7 | 8 | 1. For patients with HAP/VAP, we suggest using PCT levels | missed recommendation | summary recommendation list (PCT-guided discontinuation) |
| 8 | 12 | experts believe that cultures of respiratory secretions should be | rationale text | expert-opinion narrative (cultures should be obtained) |
| 9 | 14 | threshold for VAP, we suggest that antibiotics be withheld | missed recommendation | duplicate of detected rec (withhold antibiotics below threshold) |
| 10 | 18 | 1. For patients with suspected HAP/VAP, we recommend | missed recommendation | summary recommendation list (clinical criteria vs CRP) |
| 11 | 20 | antibiogram. Ideally, the antibiogram should be specific for | missed recommendation | narrative guidance: antibiogram specific for VAP/ICU |
| 12 | 21 | 6. In patients with suspected VAP, we suggest avoiding amino-glycosides if alternative agents with adequate gram-negative | missed recommendation | duplicate of detected rec 6 (avoid aminoglycosides) |
| 13 | 22 | been best studied. Meta-analyses of RCTs comparing vancomy-cin and linezolid suggest that they are associated with similar | rationale text | evidence narrative (vancomycin vs linezolid) |
| 14 | 23 | There are no data to pinpoint what specific organism frequencies or antibiotic resistance rates should be used when designing empiric regimens to assure coverage. The panel suggests | missed recommendation | panel suggestion on ICU MRSA threshold in rationale |
| 15 | 26 | MSSA (and not MRSA) is indicated, we suggest a regimen | missed recommendation | duplicate of detected rec 3 (MSSA regimen) |
| 16 | 29 | with HAP for whom 2 antibiotics with activity against P. aeru-ginosa would be recommended for initial empiric therapy, compared with the recommendations from the 2005 ATS/IDSA | rationale text | comparison with 2005 guideline recommendations (descriptive) |
| 17 | 34 | P. aeruginosa and is therefore not recommended for treatment | missed recommendation | narrative: agent not recommended for P. aeruginosa pneumonia |
| 18 | 35 | The observational studies suggest that combination therapy is | rationale text | evidence narrative (combination therapy) |
| 19 | 39 | (see section X). These issues should be addressed with the assistance of a critical care pharmacist. Similar concerns surround | missed recommendation | implementation guidance: involve critical care pharmacist |
| 20 | 43 | studies suggest that use of the CPIS has no effect on most clinical | rationale text | evidence narrative (CPIS) |
