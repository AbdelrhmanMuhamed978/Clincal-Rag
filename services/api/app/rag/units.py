"""Unit-aware quantity checks for the deterministic verifier.

Only exact scale conversions inside a dimension are accepted (g to mg,
mg/dL to mg/L, 10^9/L to /uL). Substance-specific conversions such as
mg/dL to mmol/L need a molar mass, so they are deliberately never inferred
and surface as explicit unit mismatches instead.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")

_NUMBER = r"(?<![\w.,])(\d+(?:\.\d+)?)"
_UNIT = (
    r"("
    r"[x×]\s*10\s*\^?\s*[⁰¹²³⁴⁵⁶⁷⁸⁹0-9]+\s*/\s*[a-zµμ]+"
    r"|[a-zµμ%°]+(?:\s*/\s*[a-zµμ0-9^⁰¹²³⁴⁵⁶⁷⁸⁹]+)*"
    r"|/[a-zµμ0-9^⁰¹²³⁴⁵⁶⁷⁸⁹]+(?:/[a-zµμ0-9^⁰¹²³⁴⁵⁶⁷⁸⁹]+)*"
    r")"
)
_QUANTITY = re.compile(rf"{_NUMBER}\s*{_UNIT}", re.I)

# normalized unit -> (dimension, factor to the dimension base unit)
_DIMENSIONS: dict[str, tuple[str, float]] = {
    # mass / volume, base mg/dL
    "mg/dl": ("mass_volume", 1.0),
    "mg/l": ("mass_volume", 0.1),
    "g/l": ("mass_volume", 100.0),
    "g/dl": ("mass_volume", 1000.0),
    "mg/ml": ("mass_volume", 100.0),
    "ug/ml": ("mass_volume", 0.1),
    "ug/l": ("mass_volume", 0.0001),
    "ng/ml": ("mass_volume", 0.0001),
    "ng/l": ("mass_volume", 1e-7),
    "pg/ml": ("mass_volume", 1e-7),
    # amount / volume, base mmol/L
    "mmol/l": ("amount_volume", 1.0),
    "umol/l": ("amount_volume", 0.001),
    "nmol/l": ("amount_volume", 1e-6),
    "mol/l": ("amount_volume", 1000.0),
    # charge / volume; kept apart from mmol because equivalence is ion specific
    "meq/l": ("charge_volume", 1.0),
    # counts, base per litre
    "/ul": ("count_volume", 1e6),
    "/ml": ("count_volume", 1e3),
    "/l": ("count_volume", 1.0),
    "x109/l": ("count_volume", 1e9),
    "109/l": ("count_volume", 1e9),
    "k/ul": ("count_volume", 1e9),
    "x1012/l": ("count_volume", 1e12),
    "1012/l": ("count_volume", 1e12),
    # mass, base mg
    "mg": ("mass", 1.0),
    "g": ("mass", 1000.0),
    "ug": ("mass", 0.001),
    "ng": ("mass", 1e-6),
    "kg": ("mass", 1e6),
    # mass per mass, base mg/kg
    "mg/kg": ("mass_per_mass", 1.0),
    "ug/kg": ("mass_per_mass", 0.001),
    "g/kg": ("mass_per_mass", 1000.0),
    "mg/g": ("mass_per_mass", 1000.0),
    # mass per time, base mg/h
    "mg/h": ("mass_time", 1.0),
    "g/h": ("mass_time", 1000.0),
    "ug/h": ("mass_time", 0.001),
    "mg/min": ("mass_time", 60.0),
    "ug/min": ("mass_time", 0.06),
    "mg/day": ("mass_time", 1 / 24),
    "g/day": ("mass_time", 1000 / 24),
    "ug/day": ("mass_time", 0.001 / 24),
    # mass per mass per time, base mg/kg/h
    "mg/kg/h": ("mass_per_mass_time", 1.0),
    "ug/kg/h": ("mass_per_mass_time", 0.001),
    "ug/kg/min": ("mass_per_mass_time", 0.06),
    "mg/kg/day": ("mass_per_mass_time", 1 / 24),
    "ug/kg/day": ("mass_per_mass_time", 0.001 / 24),
    # volume per time, base mL/h
    "ml/h": ("volume_time", 1.0),
    "ml/min": ("volume_time", 60.0),
    "l/h": ("volume_time", 1000.0),
    "ml/kg/h": ("volume_per_mass_time", 1.0),
    "ml/kg/min": ("volume_per_mass_time", 60.0),
    # volume, base mL
    "ml": ("volume", 1.0),
    "l": ("volume", 1000.0),
    "dl": ("volume", 100.0),
    # time, base seconds
    "s": ("time", 1.0),
    "min": ("time", 60.0),
    "h": ("time", 3600.0),
    "day": ("time", 86400.0),
    "week": ("time", 604800.0),
    # pressure, base mmHg
    "mmhg": ("pressure", 1.0),
    "cmh2o": ("pressure", 0.735559),
    "percent": ("percent", 1.0),
    # activity and dose forms
    "u": ("activity", 1.0),
    "iu": ("activity", 1.0),
    "unit": ("activity", 1.0),
    "tablet": ("form:tablet", 1.0),
    "capsule": ("form:capsule", 1.0),
    "vial": ("form:vial", 1.0),
    "ampoule": ("form:ampoule", 1.0),
    "puff": ("form:puff", 1.0),
    "drop": ("form:drop", 1.0),
    "suppository": ("form:suppository", 1.0),
    "sachet": ("form:sachet", 1.0),
}

_ALIASES = {
    "mg/kg/d": "mg/kg/day",
    "ug/kg/d": "ug/kg/day",
    "g/kg/d": "g/kg/day",
    "ml/hr": "ml/h",
    "ml/hour": "ml/h",
    "l/hr": "l/h",
    "l/hour": "l/h",
    "mg/hr": "mg/h",
    "g/hr": "g/h",
    "ug/hr": "ug/h",
    "mg/kg/hr": "mg/kg/h",
    "ug/kg/hr": "ug/kg/h",
    "ml/kg/hr": "ml/kg/h",
    "ml/kg/hour": "ml/kg/h",
    "cells/ul": "/ul",
    "cell/ul": "/ul",
    "thou/ul": "k/ul",
    "x10*9/l": "x109/l",
    "10*9/l": "109/l",
    "x10*12/l": "x1012/l",
    "10*12/l": "1012/l",
    "cc": "ml",
    "litre": "l",
    "litres": "l",
    "liter": "l",
    "liters": "l",
    "millilitre": "ml",
    "millilitres": "ml",
    "milliliter": "ml",
    "milliliters": "ml",
    "milligram": "mg",
    "milligrams": "mg",
    "gram": "g",
    "grams": "g",
    "microgram": "ug",
    "micrograms": "ug",
    "kilogram": "kg",
    "kilograms": "kg",
    "sec": "s",
    "secs": "s",
    "second": "s",
    "seconds": "s",
    "mins": "min",
    "minute": "min",
    "minutes": "min",
    "hr": "h",
    "hrs": "h",
    "hour": "h",
    "hours": "h",
    "d": "day",
    "days": "day",
    "wk": "week",
    "wks": "week",
    "weeks": "week",
    "units": "unit",
    "iu/ml": "u/ml",
    "tablets": "tablet",
    "capsules": "capsule",
    "vials": "vial",
    "ampoules": "ampoule",
    "puffs": "puff",
    "drops": "drop",
    "suppositories": "suppository",
    "sachets": "sachet",
    "percent": "percent",
    "pct": "percent",
    "%": "percent",
}
_DIMENSIONS["u/ml"] = ("activity_volume", 1.0)

_AMOUNT_UNITS = {"mg", "g", "ug", "ng", "kg", "ml", "l", "dl"}
_DOSE_FORMS = {unit for unit, (dim, _) in _DIMENSIONS.items() if dim.startswith("form:")}


@dataclass(frozen=True)
class Quantity:
    raw: str
    value: float
    unit: str | None
    dimension: str | None
    base: float | None

    @property
    def text(self) -> str:
        return f"{self.value:g} {self.unit}" if self.unit else f"{self.value:g}"


def normalize_unit(raw: str) -> str:
    unit = raw.lower().strip().strip(".,;:")
    unit = unit.replace("μ", "u").replace("µ", "u").replace("×", "x")
    unit = unit.translate(_SUPERSCRIPTS).replace("^", "").replace("*", "")
    unit = unit.replace("mcg", "ug")
    unit = re.sub(r"\s+", "", unit)
    unit = _ALIASES.get(unit, unit)
    return unit


def _prepare(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    return text


def _quantity(match: re.Match[str]) -> Quantity:
    raw = match.group(0)
    value = float(match.group(1))
    unit = normalize_unit(match.group(2))
    dimension, factor = _DIMENSIONS.get(unit, (None, None))
    return Quantity(
        raw=raw,
        value=value,
        unit=unit or None,
        dimension=dimension,
        base=value * factor if factor is not None else None,
    )


def parse_quantities(text: str) -> list[Quantity]:
    return [_quantity(match) for match in _QUANTITY.finditer(_prepare(text))]


def _compatible(rec: Quantity, src: Quantity) -> bool:
    if rec.unit is None or src.unit is None:
        return True
    if rec.dimension and src.dimension:
        if rec.dimension != src.dimension:
            return False
        if rec.base is None or src.base is None:
            return False
        return math.isclose(rec.base, src.base, rel_tol=1e-6, abs_tol=0.0)
    # Unknown strings are compared only for clear dosing-form / activity units;
    # ordinary words after a number ("3 patients") must not force a rejection.
    if rec.unit in _DOSE_FORMS or src.unit in _DOSE_FORMS:
        return rec.unit == src.unit
    if rec.unit in _AMOUNT_UNITS or src.unit in _AMOUNT_UNITS:
        return rec.unit == src.unit
    return True


def _literal(number: str, text: str) -> bool:
    return bool(re.search(rf"(?<![\d.]){re.escape(number)}(?!\d)", text))


def number_issues(rec: str, source: str) -> list[str]:
    """Numbers must exist in the source, and their units must not contradict it."""
    source_text = _prepare(source)
    src_quantities = parse_quantities(source)
    issues: list[str] = []

    for number in re.findall(r"\d+(?:\.\d+)?", _prepare(rec)):
        if _literal(number, source_text):
            continue
        value = float(number)
        converted = any(
            quantity.unit
            and quantity.dimension
            and math.isclose(quantity.value, value)
            and quantity.base is not None
            and any(
                other.dimension == quantity.dimension
                and other.base is not None
                and math.isclose(other.base, quantity.base, rel_tol=1e-6)
                for other in src_quantities
            )
            for quantity in parse_quantities(rec)
        )
        if not converted:
            issues.append(f"number(s) not in source: {number}")

    for quantity in parse_quantities(rec):
        if not quantity.unit:
            continue
        same_value = [
            other
            for other in src_quantities
            if math.isclose(other.value, quantity.value, rel_tol=0.0)
        ]
        if not same_value:
            continue
        if any(_compatible(quantity, other) for other in same_value):
            continue
        converted_match = (
            quantity.dimension is not None
            and quantity.base is not None
            and any(
                other.dimension == quantity.dimension
                and other.base is not None
                and math.isclose(other.base, quantity.base, rel_tol=1e-6)
                for other in src_quantities
            )
        )
        if converted_match:
            continue
        issues.append(
            f"unit mismatch for {quantity.text}: source states {same_value[0].text}"
        )

    deduped: list[str] = []
    for issue in issues:
        if issue not in deduped:
            deduped.append(issue)
    return deduped
