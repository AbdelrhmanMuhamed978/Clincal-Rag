"""Deterministic clinical calculators (pure Python, no vendor JS execution).

Every calculator returns a dict with:
  status: "ok" | "incomplete" | "invalid"
  score / value: numeric result (None unless status == "ok")
  missing_fields: exact list of absent required inputs (never substituted with 0)
  units / formula / components: provenance for display and audit

These are research aids, not medical advice. No patient identifiers are logged.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from app.rag import units as unit_lib

Number = int | float


def _result(
    calculator: str,
    *,
    status: str,
    score: Number | None = None,
    value: Number | None = None,
    units: str = "",
    formula: str = "",
    missing_fields: list[str] | None = None,
    components: dict[str, int] | None = None,
    errors: list[str] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "calculator": calculator,
        "status": status,
        "score": score,
        "value": value,
        "units": units,
        "formula": formula,
        "missing_fields": missing_fields or [],
        "errors": errors or [],
    }
    if components is not None:
        out["components"] = components
    return out


def _missing(**inputs: Any) -> list[str]:
    return [name for name, value in inputs.items() if value is None]


def _positive(name: str, value: Number | None, errors: list[str]) -> None:
    if value is None:
        errors.append(f"{name} is missing")
        return
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
        errors.append(f"{name} must be a positive number")


def _sex(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"m", "male", "man"}:
        return "male"
    if text in {"f", "female", "woman"}:
        return "female"
    return "unknown"


def cockcroft_gault_crcl(
    age_years: Number | None,
    weight_kg: Number | None,
    scr_mg_dl: Number | None,
    sex: str | None,
) -> dict[str, Any]:
    """Cockcroft-Gault creatinine clearance in mL/min (not eGFR mL/min/1.73 m2)."""
    name = "cockcroft_gault_crcl"
    formula = "((140 - age) * weight_kg) / (72 * SCr mg/dL), x0.85 if female"
    missing = _missing(age_years=age_years, weight_kg=weight_kg, scr_mg_dl=scr_mg_dl, sex=sex)
    if missing:
        return _result(name, status="incomplete", units="mL/min", formula=formula, missing_fields=missing)
    assert age_years is not None and weight_kg is not None and scr_mg_dl is not None
    errors: list[str] = []
    _positive("age_years", age_years, errors)
    _positive("weight_kg", weight_kg, errors)
    _positive("scr_mg_dl", scr_mg_dl, errors)
    normalized_sex = _sex(sex)
    if normalized_sex == "unknown":
        errors.append("sex must be male or female")
    if age_years >= 140:
        errors.append("age_years must be < 140")
    if errors:
        return _result(name, status="invalid", units="mL/min", formula=formula, errors=errors)
    crcl = ((140 - float(age_years)) * float(weight_kg)) / (72.0 * float(scr_mg_dl))
    if normalized_sex == "female":
        crcl *= 0.85
    return _result(name, status="ok", value=round(crcl, 2), units="mL/min", formula=formula)


def curb65(
    confusion: bool | None,
    urea_mmol_l: Number | None,
    respiratory_rate: Number | None,
    systolic_bp: Number | None,
    diastolic_bp: Number | None,
    age_years: Number | None,
) -> dict[str, Any]:
    """CURB-65 pneumonia severity score (0-5)."""
    name = "curb65"
    formula = "confusion + urea>7 mmol/L + RR>=30 + (SBP<90 or DBP<=60) + age>=65"
    missing = _missing(
        confusion=confusion,
        urea_mmol_l=urea_mmol_l,
        respiratory_rate=respiratory_rate,
        systolic_bp=systolic_bp,
        diastolic_bp=diastolic_bp,
        age_years=age_years,
    )
    if missing:
        return _result(name, status="incomplete", units="points", formula=formula, missing_fields=missing)
    assert (
        urea_mmol_l is not None
        and respiratory_rate is not None
        and systolic_bp is not None
        and diastolic_bp is not None
        and age_years is not None
    )
    errors: list[str] = []
    for label, value in (
        ("urea_mmol_l", urea_mmol_l),
        ("respiratory_rate", respiratory_rate),
        ("systolic_bp", systolic_bp),
        ("diastolic_bp", diastolic_bp),
        ("age_years", age_years),
    ):
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
            errors.append(f"{label} must be a non-negative number")
    if errors:
        return _result(name, status="invalid", units="points", formula=formula, errors=errors)
    components = {
        "confusion": int(bool(confusion)),
        "urea_gt_7_mmol_l": int(float(urea_mmol_l) > 7.0),
        "respiratory_rate_gte_30": int(float(respiratory_rate) >= 30),
        "low_blood_pressure": int(float(systolic_bp) < 90 or float(diastolic_bp) <= 60),
        "age_gte_65": int(float(age_years) >= 65),
    }
    return _result(
        name,
        status="ok",
        score=sum(components.values()),
        units="points",
        formula=formula,
        components=components,
    )


def cha2ds2_vasc(
    chf: bool | None,
    hypertension: bool | None,
    age_years: Number | None,
    diabetes: bool | None,
    stroke_tia_history: bool | None,
    vascular_disease: bool | None,
    sex: str | None,
) -> dict[str, Any]:
    """CHA2DS2-VASc stroke risk score for atrial fibrillation (0-9)."""
    name = "cha2ds2_vasc"
    formula = "CHF 1 + HTN 1 + Age>=75 2 + DM 1 + Stroke/TIA 2 + Vascular 1 + Age 65-74 1 + Female 1"
    missing = _missing(
        chf=chf,
        hypertension=hypertension,
        age_years=age_years,
        diabetes=diabetes,
        stroke_tia_history=stroke_tia_history,
        vascular_disease=vascular_disease,
        sex=sex,
    )
    if missing:
        return _result(name, status="incomplete", units="points", formula=formula, missing_fields=missing)
    assert age_years is not None
    if not isinstance(age_years, (int, float)) or isinstance(age_years, bool) or age_years < 0:
        return _result(name, status="invalid", units="points", formula=formula, errors=["age_years must be a non-negative number"])
    normalized_sex = _sex(sex)
    if normalized_sex == "unknown":
        return _result(name, status="invalid", units="points", formula=formula, errors=["sex must be male or female"])
    components = {
        "chf": int(bool(chf)),
        "hypertension": int(bool(hypertension)),
        "age_gte_75": int(float(age_years) >= 75) * 2,
        "diabetes": int(bool(diabetes)),
        "stroke_tia_history": int(bool(stroke_tia_history)) * 2,
        "vascular_disease": int(bool(vascular_disease)),
        "age_65_74": int(65 <= float(age_years) < 75),
        "female_sex": int(normalized_sex == "female"),
    }
    return _result(
        name,
        status="ok",
        score=sum(components.values()),
        units="points",
        formula=formula,
        components=components,
    )


def has_bled(
    hypertension: bool | None,
    abnormal_renal: bool | None,
    abnormal_liver: bool | None,
    stroke_history: bool | None,
    bleeding_history: bool | None,
    labile_inr: bool | None,
    age_years: Number | None,
    drugs_antiplatelet_nsaid: bool | None,
    alcohol: bool | None,
) -> dict[str, Any]:
    """HAS-BLED major bleeding risk score (0-9)."""
    name = "has_bled"
    formula = "HTN + renal + liver + stroke + bleeding + labile INR + age>65 + drugs + alcohol (1 each)"
    missing = _missing(
        hypertension=hypertension,
        abnormal_renal=abnormal_renal,
        abnormal_liver=abnormal_liver,
        stroke_history=stroke_history,
        bleeding_history=bleeding_history,
        labile_inr=labile_inr,
        age_years=age_years,
        drugs_antiplatelet_nsaid=drugs_antiplatelet_nsaid,
        alcohol=alcohol,
    )
    if missing:
        return _result(name, status="incomplete", units="points", formula=formula, missing_fields=missing)
    assert age_years is not None
    if not isinstance(age_years, (int, float)) or isinstance(age_years, bool) or age_years < 0:
        return _result(name, status="invalid", units="points", formula=formula, errors=["age_years must be a non-negative number"])
    components = {
        "hypertension": int(bool(hypertension)),
        "abnormal_renal": int(bool(abnormal_renal)),
        "abnormal_liver": int(bool(abnormal_liver)),
        "stroke_history": int(bool(stroke_history)),
        "bleeding_history": int(bool(bleeding_history)),
        "labile_inr": int(bool(labile_inr)),
        "age_gt_65": int(float(age_years) > 65),
        "drugs_antiplatelet_nsaid": int(bool(drugs_antiplatelet_nsaid)),
        "alcohol": int(bool(alcohol)),
    }
    return _result(
        name,
        status="ok",
        score=sum(components.values()),
        units="points",
        formula=formula,
        components=components,
    )


def ideal_body_weight_kg(height_cm: Number | None, sex: str | None) -> dict[str, Any]:
    """Devine ideal body weight."""
    name = "ideal_body_weight"
    formula = "male: 50 + 2.3*(height_in - 60); female: 45.5 + 2.3*(height_in - 60)"
    missing = _missing(height_cm=height_cm, sex=sex)
    if missing:
        return _result(name, status="incomplete", units="kg", formula=formula, missing_fields=missing)
    assert height_cm is not None
    errors: list[str] = []
    _positive("height_cm", height_cm, errors)
    normalized_sex = _sex(sex)
    if normalized_sex == "unknown":
        errors.append("sex must be male or female")
    if errors:
        return _result(name, status="invalid", units="kg", formula=formula, errors=errors)
    height_in = float(height_cm) / 2.54
    base = 50.0 if normalized_sex == "male" else 45.5
    ibw = base + 2.3 * (height_in - 60.0)
    return _result(name, status="ok", value=round(max(ibw, 0.0), 2), units="kg", formula=formula)


def adjusted_body_weight_kg(
    actual_weight_kg: Number | None, height_cm: Number | None, sex: str | None
) -> dict[str, Any]:
    """Adjusted body weight = IBW + 0.4 * (actual - IBW)."""
    name = "adjusted_body_weight"
    formula = "IBW + 0.4 * (actual_weight_kg - IBW)"
    missing = _missing(actual_weight_kg=actual_weight_kg, height_cm=height_cm, sex=sex)
    if missing:
        return _result(name, status="incomplete", units="kg", formula=formula, missing_fields=missing)
    ibw = ideal_body_weight_kg(height_cm, sex)
    if ibw["status"] != "ok":
        return _result(name, status=ibw["status"], units="kg", formula=formula, errors=ibw["errors"])
    if not isinstance(actual_weight_kg, (int, float)) or isinstance(actual_weight_kg, bool) or actual_weight_kg <= 0:
        return _result(name, status="invalid", units="kg", formula=formula, errors=["actual_weight_kg must be a positive number"])
    adjbw = float(ibw["value"]) + 0.4 * (float(actual_weight_kg) - float(ibw["value"]))
    return _result(name, status="ok", value=round(adjbw, 2), units="kg", formula=formula)


def bsa_mosteller(weight_kg: Number | None, height_cm: Number | None) -> dict[str, Any]:
    """Mosteller body surface area in m^2."""
    name = "bsa_mosteller"
    formula = "sqrt(height_cm * weight_kg / 3600)"
    missing = _missing(weight_kg=weight_kg, height_cm=height_cm)
    if missing:
        return _result(name, status="incomplete", units="m^2", formula=formula, missing_fields=missing)
    assert weight_kg is not None and height_cm is not None
    errors: list[str] = []
    _positive("weight_kg", weight_kg, errors)
    _positive("height_cm", height_cm, errors)
    if errors:
        return _result(name, status="invalid", units="m^2", formula=formula, errors=errors)
    bsa = math.sqrt(float(height_cm) * float(weight_kg) / 3600.0)
    return _result(name, status="ok", value=round(bsa, 3), units="m^2", formula=formula)


def convert_units(value: Number | None, from_unit: str | None, to_unit: str | None) -> dict[str, Any]:
    """Exact scale conversion inside one dimension (never substance-specific)."""
    name = "unit_conversion"
    formula = "value * factor(from) / factor(to) within the same dimension"
    missing = _missing(value=value, from_unit=from_unit, to_unit=to_unit)
    if missing:
        return _result(name, status="incomplete", formula=formula, missing_fields=missing)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return _result(name, status="invalid", formula=formula, errors=["value must be a number"])
    src = unit_lib.normalize_unit(str(from_unit))
    dst = unit_lib.normalize_unit(str(to_unit))
    src_dim = unit_lib._DIMENSIONS.get(src)
    dst_dim = unit_lib._DIMENSIONS.get(dst)
    if not src_dim or not dst_dim or src_dim[0] != dst_dim[0]:
        return _result(
            name,
            status="invalid",
            formula=formula,
            errors=[f"incompatible or unknown units: {from_unit} -> {to_unit}"],
        )
    converted = float(value) * src_dim[1] / dst_dim[1]
    return _result(name, status="ok", value=round(converted, 6), units=dst, formula=formula)


CALCULATORS: dict[str, Callable[..., dict[str, Any]]] = {
    "cockcroft_gault_crcl": cockcroft_gault_crcl,
    "curb65": curb65,
    "cha2ds2_vasc": cha2ds2_vasc,
    "has_bled": has_bled,
    "ideal_body_weight": ideal_body_weight_kg,
    "ideal_body_weight_kg": ideal_body_weight_kg,
    "adjusted_body_weight": adjusted_body_weight_kg,
    "adjusted_body_weight_kg": adjusted_body_weight_kg,
    "bsa_mosteller": bsa_mosteller,
    "unit_conversion": convert_units,
    "convert_units": convert_units,
}


def compute(name: str, **inputs: Any) -> dict[str, Any]:
    """Dispatch by calculator id; unknown ids fail closed.

    Missing inputs are passed as ``None`` so every calculator returns
    ``status="incomplete"`` with the exact ``missing_fields`` list instead of
    raising a TypeError (never substitute 0).
    """
    import inspect

    func = CALCULATORS.get(str(name or "").strip().lower())
    if func is None:
        return _result(
            str(name or "unknown"),
            status="invalid",
            errors=[f"unknown calculator: {name}"],
        )
    try:
        signature = inspect.signature(func)
        kwargs: dict[str, Any] = {}
        for parameter in signature.parameters.values():
            if parameter.kind in (
                inspect.Parameter.VAR_KEYWORD,
                inspect.Parameter.VAR_POSITIONAL,
            ):
                continue
            kwargs[parameter.name] = inputs.get(parameter.name)
        return func(**kwargs)
    except TypeError as exc:
        return _result(str(name), status="invalid", errors=[f"invalid inputs: {exc}"])
