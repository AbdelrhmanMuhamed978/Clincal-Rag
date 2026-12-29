"""Structured case understanding before retrieval.

The snapshot is deliberately explicit about unknown values: it never invents a
field. The LLM extracts the narrative structure, deterministic code extracts
the values it can verify, and the clinician can confirm or edit the result
before retrieval runs.
"""
from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.rag import facts as F
from app.rag.drugs import DRUG_WORDS

SNAPSHOT_PROMPT = """You are a clinical case parser. Build a structured snapshot for every patient described in the case.
Rules:
- Extract only values explicitly present in the text. Use null for unknown values. Never infer a missing lab, vital sign, medicine, diagnosis or social detail.
- If the case describes several patients, return one object per patient in the order they appear.
- Keep the exact age; also give an age band: infant (<1), child (1-11), adolescent (12-17), adult (18-64), older_adult (65+).
- Capture sex at birth when stated. Capture pregnancy or postpartum status when stated.
- Vitals: use canonical units (temperature in Celsius, SpO2 percent, GCS total).
- Labs: use canonical units where stated; put non-standard labs in "other" as "name: value unit".
- Capture phosphate, calcium, albumin, bicarbonate, chloride, BUN, liver enzymes, bilirubin and INR when present.
- Medications: include name, dose, route, frequency and indication only when stated.
- "conditions" means active diagnoses or syndromes explicitly stated or directly described (for example "confirmed community-acquired pneumonia"). If the case describes a syndrome that strongly supports a diagnosis but does not confirm it, include a separate condition prefixed with "suspected " (for example "suspected community-acquired pneumonia"). Never present a suspected diagnosis as confirmed.
- "symptoms" means the patient's reported symptoms or abnormal findings (for example poor weight gain, persistent cough, headache, neck stiffness). Do not put symptoms in conditions unless the text explicitly labels them as a diagnosis.
- "redFlags" means dangerous findings explicitly stated (for example sixth cranial nerve palsy, neck stiffness, hypotension, altered consciousness).
- "availableResources" lists tests, equipment or services explicitly stated as available (for example lumbar puncture equipment, rapid antigen testing, ICU, dialysis).
- "careContext" is the stated setting (outpatient, hospital, ICU) or null.
- "missing" lists data that would change the answer and is not present (for example weight, opening pressure, CSF results, pregnancy status).
- Do not copy the whole case into the JSON.

Return ONLY JSON:
{{"patients":[{{"label":"Patient 1","age":{{"value":58,"unit":"years","band":"adult"}},"sexAtBirth":"female","pregnant":null,"postpartum":null,"weightKg":null,"vitals":{{"bloodPressure":"118/72","systolic":118,"diastolic":72,"meanArterialPressure":87,"heartRate":96,"respiratoryRate":22,"temperatureC":38.4,"spo2":93,"gcs":15}},"labs":{{"cd4":null,"viralLoad":null,"hemoglobin":null,"wbc":14.2,"platelets":null,"creatinine":null,"eGFR":null,"potassium":null,"magnesium":null,"sodium":null,"glucose":null,"lactate":null,"other":{{}}}},"medications":[{{"name":"ceftriaxone","dose":"2 g","route":"intravenous","frequency":"once daily","indication":"empiric pneumonia","confidence":"exact"}}],"conditions":["community-acquired pneumonia"],"redFlags":[],"missing":["blood cultures"],"confidence":0.9}}],"summary":"one line","missing":[],"warnings":[]}}

Case:
{case}
"""

AGE_BANDS = ("infant", "child", "adolescent", "adult", "older_adult")


class AgeInfo(BaseModel):
    model_config = ConfigDict(extra="ignore")

    value: float | None = None
    unit: str = "years"
    band: str | None = None

    @field_validator("unit", mode="before")
    @classmethod
    def _unit(cls, value: Any) -> str:
        return str(value).strip() if value not in (None, "") else "years"


class VitalSigns(BaseModel):
    model_config = ConfigDict(extra="ignore")

    bloodPressure: str | None = None
    systolic: int | None = None
    diastolic: int | None = None
    meanArterialPressure: int | None = None
    heartRate: int | None = None
    respiratoryRate: int | None = None
    temperatureC: float | None = None
    spo2: int | None = None
    gcs: int | None = None


class LabValues(BaseModel):
    model_config = ConfigDict(extra="ignore")

    cd4: float | None = None
    viralLoad: float | None = None
    hemoglobin: float | None = None
    wbc: float | None = None
    platelets: float | None = None
    creatinine: float | None = None
    eGFR: float | None = None
    potassium: float | None = None
    magnesium: float | None = None
    sodium: float | None = None
    bicarbonate: float | None = None
    chloride: float | None = None
    phosphate: float | None = None
    calcium: float | None = None
    albumin: float | None = None
    bun: float | None = None
    glucose: float | None = None
    lactate: float | None = None
    ast: float | None = None
    alt: float | None = None
    bilirubin: float | None = None
    inr: float | None = None
    other: dict[str, str] = Field(default_factory=dict)


class Medication(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    dose: str | None = None
    route: str | None = None
    frequency: str | None = None
    indication: str | None = None
    confidence: str = "unknown"


class PatientSnapshot(BaseModel):
    model_config = ConfigDict(extra="ignore")

    label: str = "Patient"
    age: AgeInfo = Field(default_factory=AgeInfo)
    sexAtBirth: str | None = None
    pregnant: bool | None = None
    postpartum: bool | None = None
    weightKg: float | None = None
    vitals: VitalSigns = Field(default_factory=VitalSigns)
    labs: LabValues = Field(default_factory=LabValues)
    medications: list[Medication] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)
    symptoms: list[str] = Field(default_factory=list)
    redFlags: list[str] = Field(default_factory=list)
    availableResources: list[str] = Field(default_factory=list)
    careContext: str | None = None
    missing: list[str] = Field(default_factory=list)
    confidence: float = 0.0

    @field_validator("label", mode="before")
    @classmethod
    def _label(cls, value: Any) -> str:
        return str(value).strip() if value not in (None, "") else "Patient"

    @field_validator("age", mode="before")
    @classmethod
    def _age(cls, value: Any) -> Any:
        if value is None:
            return {}
        if isinstance(value, (int, float, str)):
            try:
                return {"value": float(value), "unit": "years"}
            except ValueError:
                return {}
        return value

    @field_validator("sexAtBirth", mode="before")
    @classmethod
    def _sex(cls, value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip().lower()
        if text in {"f", "female", "woman", "girl"}:
            return "female"
        if text in {"m", "male", "man", "boy"}:
            return "male"
        return str(value).strip() or None

    @field_validator("vitals", "labs", mode="before")
    @classmethod
    def _dict(cls, value: Any) -> Any:
        return value or {}

    @field_validator("medications", mode="before")
    @classmethod
    def _meds(cls, value: Any) -> Any:
        if not value:
            return []
        cleaned = []
        for item in value:
            if isinstance(item, str):
                cleaned.append({"name": item})
            elif isinstance(item, dict) and item.get("name"):
                cleaned.append(item)
            elif getattr(item, "name", None):
                cleaned.append(item)
        return cleaned

    @field_validator("conditions", "symptoms", "redFlags", "missing", "availableResources", mode="before")
    @classmethod
    def _strings(cls, value: Any) -> Any:
        if value is None:
            return []
        if isinstance(value, str):
            return [value] if value.strip() else []
        return [str(item).strip() for item in value if str(item).strip()]

    @field_validator("pregnant", "postpartum", mode="before")
    @classmethod
    def _bool_or_none(cls, value: Any) -> bool | None:
        if value in (None, "", "unknown", "null"):
            return None
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in {"yes", "true", "pregnant"}:
            return True
        if text in {"no", "false", "not pregnant"}:
            return False
        return None


class CaseSnapshot(BaseModel):
    model_config = ConfigDict(extra="ignore")

    patients: list[PatientSnapshot] = Field(default_factory=list)
    summary: str = ""
    missing: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    source: Literal["llm", "deterministic", "hybrid"] = "deterministic"
    meta: dict[str, Any] = Field(default_factory=dict)

    @field_validator("summary", mode="before")
    @classmethod
    def _summary(cls, value: Any) -> str:
        return str(value).strip() if value not in (None, "") else ""

    @field_validator("missing", "warnings", mode="before")
    @classmethod
    def _lists(cls, value: Any) -> Any:
        if value is None:
            return []
        if isinstance(value, str):
            return [value] if value.strip() else []
        return [str(item).strip() for item in value if str(item).strip()]


def age_band(value: float | None, unit: str = "years") -> str | None:
    if value is None:
        return None
    years = value / 12 if unit.lower().startswith("month") else value
    if years < 1:
        return "infant"
    if years < 12:
        return "child"
    if years < 18:
        return "adolescent"
    if years < 65:
        return "adult"
    return "older_adult"


def normalize_labs(labs: LabValues) -> LabValues:
    """Normalise common unit variants before interpretation."""
    if labs.platelets is not None and labs.platelets > 1000:
        labs.platelets = labs.platelets / 1000
    if labs.wbc is not None and labs.wbc > 1000:
        labs.wbc = labs.wbc / 1000
    if labs.hemoglobin is not None and labs.hemoglobin > 25:
        labs.hemoglobin = labs.hemoglobin / 10
    if labs.creatinine is not None and labs.creatinine > 20:
        labs.creatinine = labs.creatinine / 88.4
    if labs.bilirubin is not None and labs.bilirubin > 20:
        labs.bilirubin = labs.bilirubin / 17.1
    if labs.glucose is not None and 1.0 <= labs.glucose < 30:
        labs.glucose = labs.glucose * 18
    return labs


def _patient_from_facts(text: str) -> PatientSnapshot:
    fx = F.analyze_facts(text)
    values = fx["values"]
    derived = fx["derived"]
    vitals = VitalSigns(
        bloodPressure=(
            f"{values['sbp']:g}/{values['dbp']:g}" if "sbp" in values and "dbp" in values else None
        ),
        systolic=int(values["sbp"]) if "sbp" in values else None,
        diastolic=int(values["dbp"]) if "dbp" in values else None,
        meanArterialPressure=(
            int(round(derived["map"])) if "map" in derived else None
        ),
        heartRate=int(values["hr"]) if "hr" in values else None,
        respiratoryRate=int(values["rr"]) if "rr" in values else None,
        temperatureC=values.get("temp"),
        spo2=int(values["spo2"]) if "spo2" in values else None,
    )
    labs = LabValues(
        hemoglobin=values.get("hb"),
        wbc=values.get("wbc"),
        platelets=values.get("platelets"),
        creatinine=values.get("creatinine"),
        potassium=values.get("potassium"),
        magnesium=values.get("magnesium"),
        sodium=values.get("sodium"),
        glucose=values.get("glucose"),
        lactate=values.get("lactate"),
    )
    for key, pattern in {
        "phosphate": r"\b(?:phosphate|phosphorus|po4)\s*[:=]?\s*(\d+(?:\.\d+)?)",
        "calcium": r"\b(?:calcium|ca)\s*[:=]?\s*(\d+(?:\.\d+)?)",
        "albumin": r"\balbumin\s*[:=]?\s*(\d+(?:\.\d+)?)",
        "bicarbonate": r"\b(?:bicarbonate|bicarb|hco3)\s*[:=]?\s*(\d+(?:\.\d+)?)",
        "chloride": r"\b(?:chloride|cl)\s*[:=]?\s*(\d+(?:\.\d+)?)",
        "bun": r"\b(?:bun|blood urea nitrogen)\s*[:=]?\s*(\d+(?:\.\d+)?)",
        "ast": r"\bast\s*[:=]?\s*(\d+(?:\.\d+)?)",
        "alt": r"\balt\s*[:=]?\s*(\d+(?:\.\d+)?)",
        "bilirubin": r"\b(?:bilirubin|t\.?\s?bil)\s*[:=]?\s*(\d+(?:\.\d+)?)",
        "inr": r"\binr\s*[:=]?\s*(\d+(?:\.\d+)?)",
    }.items():
        match = re.search(pattern, text, re.I)
        if match:
            setattr(labs, key, float(match[1]))
    cd4 = re.search(
        r"\bcd4(?:\s*(?:count|cell count))?\s*(?:of\s*)?[:=]?\s*(\d{1,4})\b",
        text,
        re.I,
    )
    if cd4:
        labs.cd4 = float(cd4[1])
    viral = re.search(
        r"\bviral load\s*[:=]?\s*([\d,]+)\s*(?:copies)?", text, re.I
    )
    if viral:
        labs.viralLoad = float(viral[1].replace(",", ""))
    meds = [
        Medication(
            name=str(m.get("generic") or m.get("input") or ""),
            confidence=str(m.get("confidence") or "unknown"),
        )
        for m in fx.get("meds") or []
        if m.get("generic") or m.get("input")
    ]
    known_meds = {med.name.lower() for med in meds}
    for match in re.finditer(
        r"\b([A-Za-z][A-Za-z-]{3,})\s+(\d+(?:\.\d+)?\s*(?:mg|g|mcg|units?))"
        r"(?:\s+(daily|twice daily|once daily|q\d+h|every \d+ hours))?",
        text,
        re.I,
    ):
        name = match.group(1)
        words = set(re.findall(r"[a-z]+", name.lower()))
        if not (words & DRUG_WORDS):
            continue
        if name.lower() in known_meds or name.lower() in {
            "blood",
            "pressure",
            "heart",
            "respiratory",
        }:
            continue
        meds.append(
            Medication(
                name=name,
                dose=match.group(2),
                frequency=match.group(3),
                confidence="exact",
            )
        )
        known_meds.add(name.lower())
    age_value = values.get("age")
    band = age_band(age_value) if age_value is not None else None
    sex = {"F": "female", "M": "male"}.get(values.get("sex"), None)
    normalize_labs(labs)
    return PatientSnapshot(
        label="Patient 1",
        age=AgeInfo(value=age_value, unit="years", band=band),
        sexAtBirth=sex,
        vitals=vitals,
        labs=labs,
        medications=meds,
        conditions=[],
        symptoms=[],
        redFlags=[flag.get("label", "") for flag in fx.get("flags") or [] if flag.get("label")],
        availableResources=_available_resources(text),
        careContext=_care_context(text),
        missing=[],
        confidence=0.55,
    )


def _split_patient_blocks(text: str) -> list[str]:
    """Best-effort split for labelled or numbered multi-patient vignettes."""
    pattern = re.compile(
        r"(?im)^\s*(?:patient|case)\s*(?:#|no\.?)?\s*[0-9A-Z]+\s*[:\-–—]"
    )
    matches = list(pattern.finditer(text))
    if len(matches) >= 2:
        blocks = []
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
            blocks.append(text[match.start() : end].strip())
        return blocks
    numbered = list(re.finditer(r"(?m)^\s*\d+[.)]\s+", text))
    if len(numbered) >= 2 and all(len(text[m.start() : m.end()]) < 12 for m in numbered):
        blocks = []
        for index, match in enumerate(numbered):
            end = numbered[index + 1].start() if index + 1 < len(numbered) else len(text)
            blocks.append(text[match.start() : end].strip())
        return blocks
    return [text]


def _patient_populated(patient: Any) -> set[str]:
    """Field names that actually carry a value in this patient snapshot."""
    populated: set[str] = set()
    labs = patient.labs.model_dump() if hasattr(patient.labs, "model_dump") else dict(patient.labs or {})
    for key, value in labs.items():
        if key == "other" and isinstance(value, dict):
            for other_key, other_value in value.items():
                if other_value is not None:
                    populated.add(str(other_key))
            continue
        if value is not None:
            populated.add(str(key))
    vitals = (
        patient.vitals.model_dump()
        if hasattr(patient.vitals, "model_dump")
        else dict(patient.vitals or {})
    )
    for key, value in vitals.items():
        if value is not None:
            populated.add(str(key))
    if getattr(patient, "weightKg", None) is not None:
        populated.add("weight_kg")
    if getattr(patient, "pregnant", None) is not None:
        populated.add("pregnancy")
    if getattr(patient, "medications", None):
        populated.add("active_medications")
    return populated


def reconcile_snapshot(snapshot: CaseSnapshot) -> CaseSnapshot:
    """Clear stale 'missing X' / absence warnings when X is populated.

    The LLM extraction can list a lab as missing while the same lab was merged
    in from the deterministic pass (or vice versa). Reconciliation runs on the
    final merged values only, so planning never sees a contradiction.
    """
    all_populated: set[str] = set()
    for patient in snapshot.patients:
        populated = _patient_populated(patient)
        all_populated |= populated
        patient.missing = F.reconcile_missing(patient.missing, populated)
    if all_populated:
        snapshot.missing = F.reconcile_missing(snapshot.missing, all_populated)
        snapshot.warnings = F.reconcile_warnings(snapshot.warnings, all_populated)
    return snapshot


def deterministic_snapshot(text: str) -> CaseSnapshot:
    blocks = _split_patient_blocks(text)
    patients = []
    for index, block in enumerate(blocks, 1):
        patient = _patient_from_facts(block)
        patient.label = f"Patient {index}" if len(blocks) > 1 else "Patient"
        patients.append(patient)
    warnings = []
    if len(blocks) == 1 and re.search(r"\b(?:patients|adults|children|people)\b", text, re.I):
        warnings.append(
            "The case may describe more than one patient. Review the extracted snapshot before confirming."
        )
    snapshot = CaseSnapshot(
        patients=patients,
        summary="; ".join(_patient_line(patient) for patient in patients),
        warnings=warnings,
        source="deterministic",
    )
    return reconcile_snapshot(snapshot)


def _available_resources(text: str) -> list[str]:
    resources: list[str] = []
    phrases = {
        "lumbar puncture": "lumbar puncture",
        "lp equipment": "lumbar puncture",
        "rapid antigen test": "rapid antigen testing",
        "icu": "ICU",
        "intensive care": "ICU",
        "dialysis": "dialysis",
    }
    sentences = re.split(r"(?<=[.!?])\s+", text)
    for sentence in sentences:
        if not re.search(r"\b(?:available|access to|can be performed|on site)\b", sentence, re.I):
            continue
        low = sentence.lower()
        for phrase, label in phrases.items():
            if phrase in low and label not in resources:
                resources.append(label)
    return resources


def _care_context(text: str) -> str | None:
    low = text.lower()
    if re.search(r"\bicu\b|intensive care", low):
        return "ICU"
    if re.search(r"\bhospital|inpatient|admitted\b", low):
        return "hospital"
    if re.search(r"\boutpatient|clinic\b", low):
        return "outpatient"
    return None


def _patient_line(patient: PatientSnapshot) -> str:
    parts = []
    if patient.age.value is not None:
        parts.append(f"{patient.age.value:g}-year-old")
    if patient.sexAtBirth:
        parts.append(patient.sexAtBirth)
    if patient.conditions:
        parts.append("conditions: " + ", ".join(patient.conditions))
    if patient.labs.cd4 is not None:
        parts.append(f"CD4 {patient.labs.cd4:g}")
    if patient.redFlags:
        parts.append("red flags: " + ", ".join(patient.redFlags[:4]))
    return " ".join(parts) or "case details not parsed"


def snapshot_context(snapshot: CaseSnapshot | None) -> str:
    if not snapshot or not snapshot.patients:
        return "not given"
    lines = []
    for index, patient in enumerate(snapshot.patients, 1):
        age = (
            f"{patient.age.value:g} {patient.age.unit} ({patient.age.band})"
            if patient.age.value is not None
            else "age unknown"
        )
        vitals = patient.vitals.model_dump(exclude_none=True)
        labs = patient.labs.model_dump(exclude_none=True)
        labs.pop("other", None)
        medications = [
            " ".join(
                part
                for part in (m.name, m.dose, m.route, m.frequency)
                if part
            )
            for m in patient.medications
        ]
        lines.append(
            f"{patient.label or f'Patient {index}'}: {age}; sex at birth {patient.sexAtBirth or 'unknown'}; "
            f"pregnant {patient.pregnant if patient.pregnant is not None else 'unknown'}; "
            f"conditions: {', '.join(patient.conditions) or 'none stated'}; "
            f"symptoms: {', '.join(patient.symptoms) or 'none stated'}; "
            f"red flags: {', '.join(patient.redFlags) or 'none stated'}; "
            f"available resources: {', '.join(patient.availableResources) or 'none stated'}; "
            f"care context: {patient.careContext or 'not stated'}; "
            f"vitals: {json.dumps(vitals, ensure_ascii=False)}; "
            f"labs: {json.dumps(labs, ensure_ascii=False)}; "
            f"medications: {'; '.join(medications) or 'none stated'}; "
            f"missing: {', '.join(patient.missing) or 'not recorded'}"
        )
    if snapshot.missing:
        lines.append("Case-level missing data: " + ", ".join(snapshot.missing))
    if snapshot.warnings:
        lines.append("Snapshot warnings: " + "; ".join(snapshot.warnings))
    return "\n".join(lines)


def case_entities(snapshot: CaseSnapshot | None, text: str = "") -> str:
    """Short entity string used to keep case context in search queries."""
    parts: list[str] = []
    if snapshot:
        for patient in snapshot.patients:
            parts.extend(patient.conditions)
            parts.extend(patient.symptoms[:4])
            parts.extend(patient.redFlags[:4])
            if patient.age.value is not None:
                parts.append(f"{patient.age.value:g} year old")
            if patient.age.band:
                parts.append(patient.age.band.replace("_", " "))
            if patient.sexAtBirth:
                parts.append(patient.sexAtBirth)
            if patient.labs.cd4 is not None:
                parts.append(f"CD4 {patient.labs.cd4:g}")
            if patient.pregnant is True:
                parts.append("pregnant")
    if not parts and text:
        # Deterministic fallback: keep the clinically salient opening terms.
        words = re.findall(r"[A-Za-z][A-Za-z-]{3,}", text)
        parts = words[:12]
    seen: set[str] = set()
    unique = []
    for part in parts:
        key = part.lower().strip()
        if key and key not in seen:
            seen.add(key)
            unique.append(part.strip())
    return ", ".join(unique[:16])


def build_snapshot_prompt(text: str) -> str:
    """Render the case-snapshot prompt (pure, no LLM call)."""
    return SNAPSHOT_PROMPT.format(case=text[:12000])


async def extract_case_snapshot(text: str, backend: Any) -> CaseSnapshot:
    """LLM extraction with a deterministic fallback; never raises for a bad reply."""
    raw = ""
    try:
        generate = getattr(backend, "generate_low_reasoning", backend.generate)
        raw = await generate(build_snapshot_prompt(text), 1800)
        data = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
        snapshot = CaseSnapshot.model_validate(data)
        if not snapshot.patients:
            raise ValueError("no patients extracted")
        for patient in snapshot.patients:
            if patient.age.band is None:
                patient.age.band = age_band(patient.age.value, patient.age.unit)
            if patient.age.band not in AGE_BANDS:
                patient.age.band = age_band(patient.age.value, patient.age.unit)
            normalize_labs(patient.labs)
            patient.confidence = patient.confidence or 0.8
        if len(snapshot.patients) == 1:
            patient = snapshot.patients[0]
            deterministic = _patient_from_facts(text)
            for field in (
                "phosphate",
                "calcium",
                "albumin",
                "bicarbonate",
                "chloride",
                "bun",
                "ast",
                "alt",
                "bilirubin",
                "inr",
                "potassium",
                "magnesium",
                "sodium",
                "glucose",
                "lactate",
                "creatinine",
                "hemoglobin",
                "wbc",
                "platelets",
                "cd4",
                "viralLoad",
            ):
                if getattr(patient.labs, field) is None and getattr(deterministic.labs, field) is not None:
                    setattr(patient.labs, field, getattr(deterministic.labs, field))
            for field in (
                "bloodPressure",
                "systolic",
                "diastolic",
                "meanArterialPressure",
                "heartRate",
                "respiratoryRate",
                "temperatureC",
                "spo2",
                "gcs",
            ):
                if getattr(patient.vitals, field) is None and getattr(deterministic.vitals, field) is not None:
                    setattr(patient.vitals, field, getattr(deterministic.vitals, field))
            if patient.age.value is None and deterministic.age.value is not None:
                patient.age = deterministic.age
            if patient.sexAtBirth is None and deterministic.sexAtBirth is not None:
                patient.sexAtBirth = deterministic.sexAtBirth
            known_meds = {med.name.lower() for med in patient.medications}
            for medication in deterministic.medications:
                if medication.name.lower() not in known_meds:
                    patient.medications.append(medication)
            normalize_labs(patient.labs)
            if not patient.availableResources:
                patient.availableResources = _available_resources(text)
            if patient.careContext is None:
                patient.careContext = _care_context(text)
        snapshot.source = "llm"
        snapshot.meta = getattr(backend, "last_generation_meta", {}) or {}
        if len(snapshot.patients) == 1 and re.search(
            r"\b(?:four|three|two|several)\s+(?:patients|adults|children|people)\b",
            text,
            re.I,
        ):
            snapshot.warnings.append(
                "The case appears to describe multiple patients, but only one snapshot was extracted. Review before confirming."
            )
        return reconcile_snapshot(snapshot)
    except Exception as exc:
        fallback = deterministic_snapshot(text)
        fallback.warnings.append(f"Structured extraction failed; deterministic fallback used: {exc}")
        fallback.meta = {"error": str(exc), "raw_chars": len(raw)}
        return reconcile_snapshot(fallback)
