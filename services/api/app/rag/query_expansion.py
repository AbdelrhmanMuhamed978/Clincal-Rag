"""Clinical query expansion: abbreviations, synonyms, and MeSH-aware rewrites."""
from __future__ import annotations

import re

CLINICAL_ABBREVIATIONS: dict[str, list[str]] = {
    "MI": ["myocardial infarction", "heart attack"],
    "STEMI": ["ST-elevation myocardial infarction"],
    "NSTEMI": ["non-ST-elevation myocardial infarction"],
    "CHF": ["congestive heart failure", "heart failure"],
    "AKI": ["acute kidney injury", "renal failure"],
    "CKD": ["chronic kidney disease"],
    "COPD": ["chronic obstructive pulmonary disease"],
    "ARDS": ["acute respiratory distress syndrome"],
    "VTE": ["venous thromboembolism"],
    "DVT": ["deep vein thrombosis"],
    "PE": ["pulmonary embolism"],
    "CAP": ["community-acquired pneumonia"],
    "HAP": ["hospital-acquired pneumonia"],
    "UTI": ["urinary tract infection"],
    "CBC": ["complete blood count"],
    "WBC": ["white blood cell count", "leukocyte count"],
    "RBC": ["red blood cell count"],
    "HGB": ["hemoglobin", "haemoglobin"],
    "HCT": ["hematocrit", "haematocrit"],
    "PLT": ["platelet count"],
    "BUN": ["blood urea nitrogen"],
    "Cr": ["creatinine", "serum creatinine"],
    "eGFR": ["estimated glomerular filtration rate"],
    "GFR": ["glomerular filtration rate"],
    "ALT": ["alanine aminotransferase"],
    "AST": ["aspartate aminotransferase"],
    "ALP": ["alkaline phosphatase"],
    "TBIL": ["total bilirubin"],
    "INR": ["international normalized ratio"],
    "PT": ["prothrombin time"],
    "aPTT": ["activated partial thromboplastin time"],
    "PTT": ["partial thromboplastin time"],
    "CRP": ["C-reactive protein"],
    "ESR": ["erythrocyte sedimentation rate"],
    "PCT": ["procalcitonin"],
    "BNP": ["B-type natriuretic peptide"],
    "NT-proBNP": ["N-terminal pro-B-type natriuretic peptide"],
    "TnI": ["troponin I", "cardiac troponin I"],
    "TnT": ["troponin T", "cardiac troponin T"],
    "hs-Tn": ["high-sensitivity troponin"],
    "LDL": ["low-density lipoprotein"],
    "HDL": ["high-density lipoprotein"],
    "TG": ["triglycerides"],
    "HbA1c": ["glycated hemoglobin", "glycosylated hemoglobin"],
    "FBG": ["fasting blood glucose"],
    "RBS": ["random blood sugar"],
    "TBI": ["traumatic brain injury"],
    "GCS": ["Glasgow Coma Scale"],
    "SOFA": ["Sequential Organ Failure Assessment"],
    "APACHE": ["Acute Physiology and Chronic Health Evaluation"],
    "ICU": ["intensive care unit"],
    "ED": ["emergency department"],
    "OR": ["operating room"],
    "CPR": ["cardiopulmonary resuscitation"],
    "ACLS": ["advanced cardiac life support"],
    "BLS": ["basic life support"],
    "PPI": ["proton pump inhibitor"],
    "NSAID": ["non-steroidal anti-inflammatory drug"],
    "ACE": ["angiotensin-converting enzyme inhibitor"],
    "ARB": ["angiotensin receptor blocker"],
    "CCB": ["calcium channel blocker"],
    "BB": ["beta blocker", "beta-blocker"],
    "DAPT": ["dual antiplatelet therapy"],
    "LMWH": ["low-molecular-weight heparin"],
    "UFH": ["unfractionated heparin"],
    "VK": ["vitamin K antagonist"],
    "DOAC": ["direct oral anticoagulant"],
    "NOAC": ["non-vitamin K oral anticoagulant"],
    "TMP-SMX": ["trimethoprim-sulfamethoxazole", "cotrimoxazole"],
    "ABX": ["antibiotics", "antibiotic therapy"],
    "ABT": ["antibiotic therapy", "antibiotics"],
    "ABPM": ["ambulatory blood pressure monitoring"],
    "HIV": ["human immunodeficiency virus"],
    "AIDS": ["acquired immunodeficiency syndrome"],
    "ART": ["antiretroviral therapy"],
    "TB": ["tuberculosis"],
    "CD4": ["CD4 T-cell count"],
    "VL": ["viral load"],
}

CONDITION_SYNONYMS: dict[str, list[str]] = {
    "sepsis": ["septic syndrome", "systemic infection", "blood infection"],
    "septic shock": ["vasodilatory shock", "distributive shock"],
    "pneumonia": ["lung infection", "pulmonary infection"],
    "heart failure": ["cardiac failure", "congestive heart failure", "CHF"],
    "myocardial infarction": ["heart attack", "MI", "acute coronary syndrome"],
    "acute kidney injury": ["renal failure", "AKI", "kidney injury"],
    "diabetes": ["diabetes mellitus", "DM"],
    "hypertension": ["high blood pressure", "elevated blood pressure"],
    "anemia": ["anaemia", "low hemoglobin", "low haemoglobin"],
    "thrombocytopenia": ["low platelets", "low platelet count"],
    "ARDS": ["acute respiratory distress syndrome", "refractory hypoxemia"],
    "DVT": ["deep vein thrombosis", "deep venous thrombosis"],
    "PE": ["pulmonary embolism", "lung clot"],
    "COPD": ["chronic obstructive lung disease", "emphysema", "chronic bronchitis"],
    "AF": ["atrial fibrillation", "AFib"],
    "CAD": ["coronary artery disease", "ischemic heart disease"],
    "CKD": ["chronic kidney disease", "chronic renal failure"],
    "UTI": ["urinary tract infection", "bladder infection"],
    "meningitis": ["bacterial meningitis", "viral meningitis"],
    "endocarditis": ["infective endocarditis", "bacterial endocarditis"],
    "pancreatitis": ["acute pancreatitis", "chronic pancreatitis"],
}

TREATMENT_SYNONYMS: dict[str, list[str]] = {
    "vasopressor": ["pressor agent", "vasoactive agent"],
    "norepinephrine": ["noradrenaline", "levophed"],
    "epinephrine": ["adrenaline"],
    "dopamine": ["Intropin"],
    "vancomycin": ["Vancocin"],
    "piperacillin-tazobactam": ["Zosyn", "piperacillin/tazobactam"],
    "meropenem": ["Merrem"],
    "ceftriaxone": ["Rocephin"],
    "cotrimoxazole": ["trimethoprim-sulfamethoxazole", "TMP-SMX", "Bactrim"],
    "amphotericin B": ["amphotericin", "Fungizone"],
    "fluconazole": ["Diflucan"],
    "heparin": ["unfractionated heparin", "UFH"],
    "enoxaparin": ["low-molecular-weight heparin", "LMWH", "Clexane"],
    "warfarin": ["Coumadin", "vitamin K antagonist"],
    "aspirin": ["acetylsalicylic acid", "ASA"],
    "clopidogrel": ["Plavix"],
    "ticagrelor": ["Brilinta"],
    "prasugrel": ["Effient"],
    "propofol": ["Diprivan"],
    "midazolam": ["Versed"],
    "fentanyl": ["Sublimaze"],
    "morphine": ["MS Contin"],
    "remifentanil": ["Ultiva"],
    "dexmedetomidine": ["Precedex"],
    "hydrocortisone": ["cortisol", "Solu-Cortef"],
    "methylprednisolone": ["Solu-Medrol"],
    "dexamethasone": ["Decadron"],
}


def expand_abbreviations(query: str) -> list[str]:
    """Return query variants with clinical abbreviations expanded."""
    variants: list[str] = []
    for abbr, expansions in CLINICAL_ABBREVIATIONS.items():
        pattern = re.compile(r"\b" + re.escape(abbr) + r"\b", re.IGNORECASE)
        if pattern.search(query):
            for expansion in expansions:
                variant = pattern.sub(expansion, query)
                if variant != query:
                    variants.append(variant)
    return variants


def expand_synonyms(query: str) -> list[str]:
    """Return query variants with condition/treatment synonyms."""
    variants: list[str] = []
    all_synonyms = {**CONDITION_SYNONYMS, **TREATMENT_SYNONYMS}
    for term, synonyms in all_synonyms.items():
        pattern = re.compile(r"\b" + re.escape(term) + r"\b", re.IGNORECASE)
        if pattern.search(query):
            for synonym in synonyms[:2]:
                variant = pattern.sub(synonym, query, count=1)
                if variant != query and variant not in variants:
                    variants.append(variant)
    return variants


def expand_query(query: str, *, max_variants: int = 3) -> list[str]:
    """Generate up to max_variants query expansions for retrieval.

    Returns the original query plus abbreviated/synonym expansions.
    Never returns more than max_variants total variants.
    """
    seen: set[str] = {query.lower().strip()}
    variants: list[str] = [query]

    for expansion in expand_abbreviations(query):
        key = expansion.lower().strip()
        if key not in seen and len(variants) < max_variants:
            seen.add(key)
            variants.append(expansion)

    if len(variants) < max_variants:
        for expansion in expand_synonyms(query):
            key = expansion.lower().strip()
            if key not in seen and len(variants) < max_variants:
                seen.add(key)
                variants.append(expansion)

    return variants
