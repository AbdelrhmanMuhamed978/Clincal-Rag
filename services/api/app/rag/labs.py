"""Deterministic lab interpretation and drug–lab safety links."""
from __future__ import annotations

from pydantic import BaseModel, Field

from app.rag.case_snapshot import CaseSnapshot, PatientSnapshot


class LabInterpretation(BaseModel):
    test: str
    label: str
    value: float
    unit: str
    referenceLow: float | None = None
    referenceHigh: float | None = None
    flag: str = "normal"
    critical: bool = False
    interpretation: str = ""
    drugLinks: list[str] = Field(default_factory=list)


# Canonical units and adult reference ranges. Pediatric interpretation is
# deliberately conservative; the UI marks the range source as adult.
RANGES: dict[str, tuple[str, str, float | None, float | None, float | None, float | None]] = {
    # key: (label, unit, low, high, critical_low, critical_high)
    "potassium": ("Potassium", "mmol/L", 3.5, 5.0, 2.5, 6.5),
    "phosphate": ("Phosphate", "mg/dL", 2.5, 4.5, 1.0, 8.0),
    "calcium": ("Calcium", "mg/dL", 8.6, 10.2, 7.0, 13.0),
    "albumin": ("Albumin", "g/dL", 3.5, 5.0, 1.5, None),
    "magnesium": ("Magnesium", "mg/dL", 1.7, 2.2, 1.0, 4.0),
    "sodium": ("Sodium", "mmol/L", 135.0, 145.0, 120.0, 160.0),
    "bicarbonate": ("Bicarbonate", "mmol/L", 22.0, 26.0, 8.0, 40.0),
    "chloride": ("Chloride", "mmol/L", 98.0, 106.0, 80.0, 120.0),
    "bun": ("BUN", "mg/dL", 7.0, 20.0, None, 80.0),
    "creatinine": ("Creatinine", "mg/dL", 0.6, 1.3, None, 4.0),
    "glucose": ("Glucose", "mg/dL", 70.0, 100.0, 40.0, 500.0),
    "lactate": ("Lactate", "mmol/L", 0.5, 2.0, None, 4.0),
    "hemoglobin": ("Hemoglobin", "g/dL", 12.0, 16.0, 7.0, 20.0),
    "wbc": ("White blood cells", "x10^3/uL", 4.0, 11.0, 1.0, 30.0),
    "platelets": ("Platelets", "x10^3/uL", 150.0, 400.0, 20.0, 1000.0),
    "cd4": ("CD4 count", "cells/mm3", 500.0, 1500.0, 50.0, None),
    "ast": ("AST", "U/L", 10.0, 40.0, None, 1000.0),
    "alt": ("ALT", "U/L", 7.0, 56.0, None, 1000.0),
    "bilirubin": ("Bilirubin", "mg/dL", 0.1, 1.2, None, 10.0),
    "inr": ("INR", "ratio", 0.8, 1.2, None, 5.0),
}

INTERPRETATIONS = {
    "potassium_low": "Hypokalaemia: risk of arrhythmia, muscle weakness and ileus.",
    "potassium_high": "Hyperkalaemia: risk of arrhythmia; urgent review and ECG.",
    "phosphate_high": "Hyperphosphataemia: consider CKD, tumour lysis, phosphate load or sample timing; interpret with calcium and renal function.",
    "phosphate_low": "Hypophosphataemia: consider refeeding, renal losses, alcohol use or malnutrition; severe cases impair diaphragm and cardiac function.",
    "calcium_low": "Hypocalcaemia: neuromuscular irritability, tetany, seizures and QT prolongation; correct for albumin. Consider citrate, pancreatitis, hypomagnesaemia or tumour lysis.",
    "calcium_high": "Hypercalcaemia: consider malignancy, hyperparathyroidism or immobilisation; interpret with phosphate and renal function.",
    "magnesium_low": "Hypomagnesaemia: causes refractory hypokalaemia and hypocalcaemia; replace and monitor.",
    "magnesium_high": "Hypermagnesaemia: risk of bradycardia, hypotension and respiratory depression; often renal failure or excess replacement.",
    "sodium_low": "Hyponatraemia: assess volume status, medications, SIADH and glucose; neurological risk if severe.",
    "sodium_high": "Hypernatraemia: assess water deficit, insensible losses and access to water.",
    "bicarbonate_low": "Low bicarbonate: metabolic acidosis; check anion gap, lactate, ketones and renal function.",
    "bicarbonate_high": "High bicarbonate: metabolic alkalosis; consider vomiting, diuretics or mineralocorticoid excess.",
    "creatinine_high": "Raised creatinine: reduced renal function; review nephrotoxins, volume status and medication doses.",
    "glucose_high": "Hyperglycaemia: review diabetes care, infection and steroid effect; treat if symptomatic or severe.",
    "glucose_low": "Hypoglycaemia: treat immediately and review insulin, sulfonylureas and poor intake.",
    "lactate_high": "Raised lactate: consider sepsis, hypoperfusion, seizures or medications; interpret with the clinical state.",
    "hemoglobin_low": "Anaemia: assess bleeding, haemolysis, iron deficiency, inflammation and marrow disease.",
    "wbc_high": "Leukocytosis: consider infection, inflammation, steroids and haematological disease.",
    "wbc_low": "Leukopenia: consider viral infection, marrow suppression, drugs or autoimmune disease; assess neutropenia.",
    "platelets_low": "Thrombocytopenia: assess bleeding, anticoagulants, disseminated intravascular coagulation and marrow disease.",
    "cd4_low": "CD4 below the normal range: advanced HIV immunodeficiency; assess opportunistic infection prophylaxis and urgent ART.",
    "inr_high": "Raised INR: bleeding risk; review anticoagulants, liver function and vitamin K.",
}

DRUG_LAB_LINKS = {
    "amphotericin": (
        "amphotericin B can cause hypokalaemia, hypomagnesaemia and nephrotoxicity",
        {"potassium", "magnesium", "creatinine"},
    ),
    "flucytosine": (
        "flucytosine can suppress the marrow and accumulate in renal impairment",
        {"wbc", "platelets", "creatinine"},
    ),
    "tenofovir": (
        "tenofovir disoproxil can cause proximal renal toxicity",
        {"creatinine", "phosphate"},
    ),
    "tdf": (
        "tenofovir disoproxil can cause proximal renal toxicity",
        {"creatinine", "phosphate"},
    ),
    "furosemide": (
        "loop diuretics can cause hypokalaemia and hypomagnesaemia",
        {"potassium", "magnesium"},
    ),
    "insulin": ("insulin can shift potassium into cells", {"potassium"}),
    "trimethoprim": (
        "trimethoprim can raise potassium and creatinine",
        {"potassium", "creatinine"},
    ),
    "cotrimoxazole": (
        "trimethoprim-containing regimens can raise potassium and creatinine",
        {"potassium", "creatinine"},
    ),
    "cisplatin": (
        "cisplatin can cause hypomagnesaemia, hypokalaemia and renal injury",
        {"magnesium", "potassium", "creatinine"},
    ),
}


def _flag(value: float, low: float | None, high: float | None, crit_low: float | None, crit_high: float | None) -> tuple[str, bool]:
    if crit_low is not None and value < crit_low:
        return "critical-low", True
    if crit_high is not None and value > crit_high:
        return "critical-high", True
    if low is not None and value < low:
        return "low", False
    if high is not None and value > high:
        return "high", False
    return "normal", False


def _drug_links(patient: PatientSnapshot, key: str) -> list[str]:
    links = []
    meds = " ".join(med.name.lower() for med in patient.medications)
    for needle, (description, labs) in DRUG_LAB_LINKS.items():
        if needle in meds and key in labs:
            links.append(description)
    return links


def interpret_labs(snapshot: CaseSnapshot | None) -> list[LabInterpretation]:
    if not snapshot:
        return []
    results: list[LabInterpretation] = []
    seen: set[tuple[int, str]] = set()
    for index, patient in enumerate(snapshot.patients):
        labs = patient.labs
        values: dict[str, float | None] = {
            "potassium": labs.potassium,
            "phosphate": labs.phosphate,
            "calcium": labs.calcium,
            "albumin": labs.albumin,
            "magnesium": labs.magnesium,
            "sodium": labs.sodium,
            "bicarbonate": labs.bicarbonate,
            "chloride": labs.chloride,
            "bun": labs.bun,
            "creatinine": labs.creatinine,
            "glucose": labs.glucose,
            "lactate": labs.lactate,
            "hemoglobin": labs.hemoglobin,
            "wbc": labs.wbc,
            "platelets": labs.platelets,
            "cd4": labs.cd4,
            "ast": labs.ast,
            "alt": labs.alt,
            "bilirubin": labs.bilirubin,
            "inr": labs.inr,
        }
        for key, value in values.items():
            if value is None:
                continue
            label, unit, low, high, crit_low, crit_high = RANGES[key]
            flag, critical = _flag(value, low, high, crit_low, crit_high)
            interpretation = ""
            if flag != "normal":
                interpretation = INTERPRETATIONS.get(f"{key}_{flag.replace('critical-', '')}", "")
            results.append(
                LabInterpretation(
                    test=key,
                    label=label,
                    value=float(value),
                    unit=unit,
                    referenceLow=low,
                    referenceHigh=high,
                    flag=flag,
                    critical=critical,
                    interpretation=interpretation,
                    drugLinks=_drug_links(patient, key),
                )
            )
            seen.add((index, key))
        # Derived values where the inputs exist.
        calcium = labs.calcium
        albumin = labs.albumin
        if calcium is not None and albumin is not None:
            corrected = round(calcium + 0.8 * (4.0 - albumin), 2)
            flag, critical = _flag(corrected, 8.6, 10.2, 7.0, 13.0)
            results.append(
                LabInterpretation(
                    test="corrected_calcium",
                    label="Albumin-corrected calcium",
                    value=corrected,
                    unit="mg/dL",
                    referenceLow=8.6,
                    referenceHigh=10.2,
                    flag=flag,
                    critical=critical,
                    interpretation=INTERPRETATIONS.get(
                        f"calcium_{flag.replace('critical-', '')}", ""
                    ),
                    drugLinks=_drug_links(patient, "calcium"),
                )
            )
        if all(
            value is not None
            for value in (labs.sodium, labs.chloride, labs.bicarbonate)
        ):
            sodium = labs.sodium
            chloride = labs.chloride
            bicarbonate = labs.bicarbonate
            assert sodium is not None and chloride is not None and bicarbonate is not None
            anion_gap = round(sodium - chloride - bicarbonate, 1)
            results.append(
                LabInterpretation(
                    test="anion_gap",
                    label="Anion gap",
                    value=anion_gap,
                    unit="mmol/L",
                    referenceLow=8.0,
                    referenceHigh=12.0,
                    flag="high" if anion_gap > 12 else "normal",
                    critical=False,
                    interpretation=(
                        "High anion gap metabolic acidosis: consider lactate, ketones, renal failure or toxins."
                        if anion_gap > 12
                        else ""
                    ),
                )
            )
    return results


def lab_context(interpretations: list[LabInterpretation]) -> str:
    if not interpretations:
        return "no interpreted labs"
    lines = []
    for item in interpretations:
        range_text = (
            f"{item.referenceLow:g}-{item.referenceHigh:g}"
            if item.referenceLow is not None and item.referenceHigh is not None
            else "no range"
        )
        lines.append(
            f"{item.label}: {item.value:g} {item.unit} (range {range_text}, {item.flag})"
            + (f" — {item.interpretation}" if item.interpretation else "")
            + (f" — {item.drugLinks[0]}" if item.drugLinks else "")
        )
    return "\n".join(lines)
