"""Deterministic code: extract values, derive scores, flag abnormalities, normalise drug names, apply rules.json."""
import difflib, json, operator, re
from pathlib import Path

RULES_PATH = Path(__file__).parent / "rules.json"
OPS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}

PATTERNS = {
    "age": r"(\d{1,3})\s*[- ]?\s*years?\s*[- ]?old",
    "hr": r"\b(?:hr|heart rate|pulse)\s*[:=]?\s*(\d{2,3})\b",
    "rr": r"\b(?:rr|resp(?:iratory)? rate)\s*[:=]?\s*(\d{1,2})\b",
    "spo2": r"\bspo2\s*[:=]?\s*(\d{2,3})",
    "temp": r"\btemp(?:erature)?\s*[:=]?\s*(\d{2}(?:\.\d)?)",
    "hb": r"\b(?:hb|hgb|hemoglobin|haemoglobin)\s*[:=]?\s*(\d+(?:\.\d+)?)",
    "wbc": r"\b(?:tlc|wbc|wcc)\s*[:=]?\s*([\d,]+(?:\.\d+)?)",
    "platelets": r"\b(?:plt|platelets?)\s*[:=]?\s*([\d,]+(?:\.\d+)?)",
    "creatinine": r"\b(?:srcr|s\.?\s?cr|creatinine)\s*[:=]?\s*(\d+(?:\.\d+)?)",
    "potassium": r"\b(?:k|potassium)\s*[:=]\s*(\d+(?:\.\d+)?)",
    "magnesium": r"\b(?:mg|magnesium)\s*[:=]\s*(\d+(?:\.\d+)?)",
    "calcium": r"\b(?:ca|calcium)\s*[:=]\s*(\d+(?:\.\d+)?)",
    "albumin": r"\balbumin\s*[:=]?\s*(\d+(?:\.\d+)?)",
    "alt": r"\balt\s*[:=]?\s*(\d+)",
    "ast": r"\bast\s*[:=]?\s*(\d+)",
    "bilirubin": r"\b(?:t\.?\s?bil(?:irubin)?|total bilirubin)\s*[:=]?\s*(\d+(?:\.\d+)?)",
}
MENTATION = r"\b(dcl|depressed (?:level of )?consciousness|altered (?:mental|consciousness)|confus\w*|drows\w*|unresponsive)\b"
ASSUMPTIONS = ("Units assumed: creatinine, calcium, magnesium and bilirubin in mg/dL; potassium in mmol/L; "
               "haemoglobin and albumin in g/dL; WBC and platelets per µL (shown ×10³/µL); temperature in °C.")

# Dosing-relevant anthropometrics / renal status (additive; never changes the
# legacy keys used by rules.json).
EXTRA_PATTERNS = {
    "weight_kg": r"\b(?:body\s*weight|weight|wt)\s*[:=]?\s*(\d{2,3}(?:\.\d+)?)\s*(?:kg|kgs?|kilograms?)\b",
    "egfr": r"\b(?:egfr|gfr)\s*[:=]?\s*(\d{1,3}(?:\.\d+)?)\b",
}
_WEIGHT_BARE = re.compile(r"(?<![a-zA-Z/])(\d{2,3}(?:\.\d+)?)\s*kg\b(?!/)", re.I)
_HEIGHT_CM = re.compile(r"\b(?:height|ht)\s*[:=]?\s*(\d{2,3}(?:\.\d+)?)\s*cm\b", re.I)
_HEIGHT_M = re.compile(r"\b(?:height|ht)\s*[:=]?\s*(\d(?:\.\d{1,2})?)\s*m\b(?!\s*/)", re.I)
_CKD_STAGE = re.compile(r"\b(?:ckd\s*(?:stage\s*)?([1-5][ab]?)|stage\s*([1-5][ab]?)\s*(?:ckd|chronic kidney disease))\b", re.I)

# Allergy cross-reactivity: drug class -> members (normalized names).
ALLERGY_CLASS_MEMBERS = {
    "penicillin": "penicillin amoxicillin ampicillin piperacillin nafcillin oxacillin dicloxacillin flucloxacillin benzylpenicillin phenoxymethylpenicillin co-amoxiclav amoxicillin-clavulanate augmentin".split(),
    "cephalosporin": "cefazolin cefuroxime ceftriaxone cefotaxime ceftazidime cefepime cefixime cefdinir cephalexin cephradine cefadroxil".split(),
    "carbapenem": "meropenem imipenem ertapenem doripenem".split(),
    "sulfonamide": "sulfamethoxazole trimethoprim-sulfamethoxazole cotrimoxazole co-trimoxazole sulfasalazine sulfadiazine".split(),
    "nsaid": "ibuprofen diclofenac naproxen ketorolac celecoxib indomethacin meloxicam piroxicam aspirin".split(),
    "macrolide": "azithromycin clarithromycin erythromycin roxithromycin".split(),
    "fluoroquinolone": "ciprofloxacin levofloxacin moxifloxacin ofloxacin norfloxacin".split(),
    "aminoglycoside": "gentamicin amikacin tobramycin streptomycin".split(),
    "glycopeptide": "vancomycin teicoplanin".split(),
    "lactam_other": "aztreonam".split(),
}
# Penicillins and cephalosporins share beta-lactam cross-reactivity for warnings.
ALLERGY_CROSS_CLASS = {"penicillin": ["cephalosporin", "carbapenem", "lactam_other"]}

_ABSENCE = re.compile(
    r"\b(?:not\s+(?:recorded|documented|reported|available|given|provided|measured|known|stated)|"
    r"missing|absent|unknown|no\s+|without|not\s+mentioned|not\s+specified|nil)\b",
    re.I,
)
_NO_ALLERGY = re.compile(
    r"\b(?:nkda|no\s+known\s+(?:drug\s+)?allerg(?:y|ies)|no\s+allerg(?:y|ies)|"
    r"denies\s+(?:any\s+)?allerg(?:y|ies)|allerg(?:y|ies)\s*[:=]?\s*(?:none|nil|no))\b",
    re.I,
)
_ALLERGY_STATEMENT = re.compile(r"\ballerg(?:y|ies|ic)\s*(?:to|:|=)?\s*([^.;\n]+)", re.I)
_NOT_PREGNANT = re.compile(
    r"\b(?:not\s+pregnant|non-?pregnant|pregnancy\s+(?:test\s+)?(?:negative|excluded|ruled\s+out)|"
    r"no\s+pregnancy|negative\s+pregnancy\s+test|pregnancy\s+status\s*[:=]?\s*not\s+pregnant)\b",
    re.I,
)
_PREGNANT = re.compile(r"\b(?:pregnant|pregnancy\s+(?:status\s*[:=]?\s*)?(?:positive|confirmed)|gravid)\b", re.I)
_LACTATING = re.compile(r"\b(?:breast[- ]?feeding|lactating|nursing\s+mother|currently\s+nursing)\b", re.I)
_HEPATIC_TERMS = re.compile(
    r"\b(?:cirrhosis|hepatic\s+impairment|liver\s+(?:failure|disease|cirrhosis)|decompensated\s+liver|"
    r"hepatic\s+encephalopathy|child[- ]?pugh\s*(?:score\s*)?([abc])|child[- ]?pugh\s+class\s+([abc]))\b",
    re.I,
)
_DOSE_AFTER = re.compile(
    r"\s*(\d+(?:\.\d+)?\s*(?:mg|mcg|µg|g|units?|iu|ml|meq|mmol)(?:/(?:kg|day|d|dose))?"
    r"(?:\s+(?:once|twice|three\s+times|four\s+times)\s+(?:daily|a\s+day|per\s+day)|"
    r"\s+(?:every\s+\d+\s*(?:h|hours?)|daily|nightly|at\s+night|od|bd|tds|qid|q\d+[a-z]*))?)",
    re.I,
)

CLASSES = {
    "acei_arb": "valsartan losartan candesartan irbesartan telmisartan olmesartan lisinopril enalapril ramipril perindopril captopril".split(),
    "beta_blocker": "bisoprolol metoprolol atenolol carvedilol nebivolol propranolol".split(),
    "antiplatelet": "aspirin clopidogrel ticagrelor prasugrel".split(),
    "nsaid": "ibuprofen diclofenac naproxen ketorolac celecoxib indomethacin".split(),
    "diuretic": "furosemide torsemide bumetanide hydrochlorothiazide indapamide spironolactone".split(),
}
GENERIC_CLASS = {g: c for c, gs in CLASSES.items() for g in gs}
BRANDS = {"concor": "bisoprolol", "tareg": "valsartan", "diovan": "valsartan",
          "zestril": "lisinopril", "tenormin": "atenolol", "lopressor": "metoprolol", "coreg": "carvedilol",
          "plavix": "clopidogrel", "brilinta": "ticagrelor", "effient": "prasugrel", "lasix": "furosemide",
          "aldactone": "spironolactone", "voltaren": "diclofenac", "brufen": "ibuprofen"}
NAMES = {**{g: g for g in GENERIC_CLASS}, **BRANDS}


def _num(s): return float(s.replace(",", ""))


def extract_values(text):
    v = {}
    m = re.search(r"\b(?:blood pressure|bp)\s*[:=]?\s*(\d{2,3})\s*/\s*(\d{2,3})", text, re.I)
    if m: v["sbp"], v["dbp"] = float(m[1]), float(m[2])
    for k, pat in PATTERNS.items():
        m = re.search(pat, text, re.I)
        if m: v[k] = _num(m[1])
    for k in ("wbc", "platelets"):
        if k in v and v[k] >= 1000: v[k] /= 1000
    m = re.search(r"\b(female|woman|male|man)\b", text, re.I)
    if m: v["sex"] = "F" if m[1].lower() in ("female", "woman") else "M"
    m = re.search(MENTATION, text, re.I)
    v["altered_mentation"] = bool(m)
    v["mentation_term"] = m[1] if m else None
    for k, pat in EXTRA_PATTERNS.items():
        m = re.search(pat, text, re.I)
        if m:
            v[k] = _num(m[1])
    if "weight_kg" not in v:
        m = _WEIGHT_BARE.search(text)
        if m:
            v["weight_kg"] = _num(m[1])
    m = _HEIGHT_CM.search(text)
    if m:
        v["height_cm"] = _num(m[1])
    else:
        m = _HEIGHT_M.search(text)
        if m:
            v["height_cm"] = round(_num(m[1]) * 100, 1)
    m = _CKD_STAGE.search(text)
    if m:
        v["ckd_stage"] = (m[1] or m[2]).lower()
    return v


def derive(v):
    d = {}
    if "sbp" in v and "dbp" in v: d["map"] = round((v["sbp"] + 2 * v["dbp"]) / 3, 1)
    if "hr" in v and "sbp" in v: d["shock_index"] = round(v["hr"] / v["sbp"], 2)
    if "calcium" in v and "albumin" in v: d["corrected_ca"] = round(v["calcium"] + 0.8 * (4.0 - v["albumin"]), 1)
    if "rr" in v or "sbp" in v:
        d["qsofa"] = sum([v.get("rr", 0) >= 22, "sbp" in v and v["sbp"] <= 100, bool(v.get("altered_mentation"))])
    if "weight_kg" in v and v.get("height_cm") and v["height_cm"] > 0:
        d["bmi"] = round(v["weight_kg"] / ((v["height_cm"] / 100.0) ** 2), 1)
    if all(k in v for k in ("age", "sex", "weight_kg", "creatinine")):
        try:
            from app.rag import calculators as _calculators

            crcl = _calculators.cockcroft_gault_crcl(
                age_years=v["age"],
                weight_kg=v["weight_kg"],
                scr_mg_dl=v["creatinine"],
                sex=v["sex"],
            )
            if crcl.get("status") == "ok":
                d["crcl_ml_min"] = crcl.get("value")
        except Exception:
            pass
    return d


def flag_list(v, d):
    out = []
    def add(i, label, value, note=""): out.append({"id": i, "label": label, "value": value, "note": note})
    g = v.get
    if "sbp" in v and (v["sbp"] < 90 or d.get("map", 999) < 65):
        add("hypotension", "Hypotension", f"BP {v['sbp']:g}/{v.get('dbp', 0):g}, MAP {d.get('map', '?')}")
    if g("temp", 0) >= 38.0: add("fever", "Fever", f"{v['temp']:g} °C")
    if g("hr", 0) > 100: add("tachycardia", "Tachycardia", f"HR {v['hr']:g}")
    if g("rr", 0) >= 22: add("tachypnea", "Tachypnoea", f"RR {v['rr']:g}")
    if "spo2" in v and v["spo2"] < 90: add("hypoxemia", "Hypoxaemia", f"SpO₂ {v['spo2']:g} %")
    if g("wbc", 0) > 12: add("leukocytosis", "Leukocytosis", f"{v['wbc']:g} ×10³/µL")
    if "hb" in v and v["hb"] < (13 if g("sex") == "M" else 12): add("anemia", "Anaemia", f"Hb {v['hb']:g} g/dL")
    if "platelets" in v:
        p = v["platelets"]
        if p < 50: add("thrombocytopenia_severe", "Severe thrombocytopenia", f"{p:g} ×10³/µL")
        elif p < 100: add("thrombocytopenia_moderate", "Moderate thrombocytopenia", f"{p:g} ×10³/µL")
        elif p < 150: add("thrombocytopenia_mild", "Mild thrombocytopenia", f"{p:g} ×10³/µL")
    if g("creatinine", 0) >= 1.5: add("aki_possible", "Raised creatinine (possible AKI)", f"{v['creatinine']:g} mg/dL", "baseline unknown")
    if "potassium" in v and v["potassium"] < 3.5: add("hypokalemia", "Hypokalaemia", f"K {v['potassium']:g} mmol/L")
    if "magnesium" in v and v["magnesium"] < 1.7: add("magnesium_low", "Low magnesium", f"Mg {v['magnesium']:g} mg/dL")
    if "albumin" in v and v["albumin"] < 3.5: add("hypoalbuminemia", "Hypoalbuminaemia", f"{v['albumin']:g} g/dL")
    if g("alt", 0) > 41: add("alt_raised", "Mildly raised ALT", f"{v['alt']:g} U/L")
    if "bmi" in d and d["bmi"] >= 30:
        add("obesity", "Obesity (BMI ≥ 30)", f"BMI {d['bmi']:g}")
    if "bmi" in d and d["bmi"] < 18.5:
        add("underweight", "Underweight (BMI < 18.5)", f"BMI {d['bmi']:g}")
    if "egfr" in v:
        if v["egfr"] < 15:
            add("egfr_severe", "Severely reduced eGFR (<15)", f"eGFR {v['egfr']:g}")
        elif v["egfr"] < 60:
            add("egfr_reduced", "Reduced eGFR (<60)", f"eGFR {v['egfr']:g}")
    if "ckd_stage" in v:
        add("ckd_stage", f"CKD stage {str(v['ckd_stage']).upper()}", str(v["ckd_stage"]))
    return out


def extract_allergies(text):
    """Documented allergies with deterministic class cross-reactivity tags."""
    raw_text = str(text or "")
    result = {"documented": False, "raw": None, "list": [], "crossReactiveClasses": []}
    no_allergy = _NO_ALLERGY.search(raw_text)
    if no_allergy:
        result.update(documented=True, raw=no_allergy.group(0).strip(), list=[])
        return result
    statement = _ALLERGY_STATEMENT.search(raw_text)
    if not statement:
        return result
    fragment = statement.group(1).strip(" .;:")
    if not fragment or re.fullmatch(r"(?:none|nil|no|unknown|n/?a)", fragment, re.I):
        return {"documented": True, "raw": statement.group(0).strip(), "list": [], "crossReactiveClasses": []}
    items = []
    for part in re.split(r"\s*(?:,|/|;|\band\b|\bplus\b)\s*", fragment):
        part = part.strip(" .")
        if not part or len(part) > 60:
            continue
        normalized = " ".join(part.lower().split())
        classes = []
        members = []
        for cls, names in ALLERGY_CLASS_MEMBERS.items():
            if any(name == normalized or name in normalized.split() for name in names):
                classes.append(cls)
                members.extend(names)
        cross = []
        for cls in classes:
            for other in ALLERGY_CROSS_CLASS.get(cls, []):
                if other not in classes:
                    classes.append(other)
                    cross.extend(ALLERGY_CLASS_MEMBERS[other])
        items.append(
            {
                "raw": part,
                "normalized": normalized,
                "drugClass": classes[0] if classes else None,
                "classes": classes,
                "crossReactiveGenerics": sorted(set(members + cross)),
            }
        )
    cross_classes = sorted({cls for item in items for cls in item["classes"]})
    result.update(
        documented=True,
        raw=statement.group(0).strip(),
        list=items,
        crossReactiveClasses=cross_classes,
    )
    return result


def extract_pregnancy(text):
    raw = str(text or "")
    not_pregnant = bool(_NOT_PREGNANT.search(raw))
    lactating = bool(_LACTATING.search(raw))
    pregnant = bool(_PREGNANT.search(raw)) and not not_pregnant
    if pregnant:
        status = "pregnant"
    elif lactating:
        status = "lactating"
    elif not_pregnant:
        status = "not_pregnant"
    else:
        status = "unknown"
    return {
        "status": status,
        "pregnant": pregnant,
        "lactating": lactating,
        "documented": status != "unknown",
    }


def extract_hepatic(text):
    raw = str(text or "")
    positive = None
    negated_term = None
    for match in _HEPATIC_TERMS.finditer(raw):
        prefix = raw[max(0, match.start() - 24) : match.start()].lower()
        if re.search(r"\b(?:no|without|denies|negative\s+for)\s+(?:known\s+|history\s+of\s+)?$", prefix):
            negated_term = negated_term or match.group(0).strip()
            continue  # negated mention ("no hepatic impairment")
        positive = match
        break
    if positive is None:
        if negated_term:
            return {
                "documented": True,
                "impairment": "none",
                "childPugh": None,
                "term": negated_term,
            }
        return {"documented": False, "impairment": None, "childPugh": None, "term": None}
    term = positive.group(0).strip()
    lowered = raw.lower()
    child = (positive.group(1) or positive.group(2) or "").upper() or None
    if child is None:
        m = re.search(r"child[- ]?pugh\s*(?:score\s*)?([abc])\b", lowered)
        if m:
            child = m.group(1).upper()
    if child == "C" or "severe" in lowered or "decompensated" in lowered or "liver failure" in lowered:
        impairment = "severe"
    elif child == "B" or "moderate" in lowered:
        impairment = "moderate"
    elif child == "A" or "mild" in lowered:
        impairment = "mild"
    else:
        impairment = "unspecified"
    return {"documented": True, "impairment": impairment, "childPugh": child, "term": term}


_MED_VOCAB: dict[str, str] | None = None


def _med_vocabulary() -> dict[str, str]:
    """Normalized name -> canonical generic for the static drug vocabulary."""
    global _MED_VOCAB
    if _MED_VOCAB is None:
        vocab: dict[str, str] = {}
        for cls_members in CLASSES.values():
            for name in cls_members:
                vocab[name] = name
        for brand, generic in BRANDS.items():
            vocab[brand] = generic
        try:
            from app.rag import drugs as drug_vocab

            for name in set(drug_vocab.DRUG_WORDS) | set(drug_vocab.STATIC_EXTRA_GENERICS):
                vocab.setdefault(name, name)
            for brand, generic in drug_vocab.STATIC_BRANDS.items():
                vocab.setdefault(brand, generic)
        except Exception:
            pass
        _MED_VOCAB = vocab
    return _MED_VOCAB


def extract_active_medications(text, meds=None):
    """Structured active medication list (generic, class, dose text, confidence)."""
    raw_text = str(text or "")
    structured = []
    seen: set[str] = set()
    for med in meds if meds is not None else find_meds(raw_text):
        generic = med.get("generic")
        if not generic or generic in seen:
            continue
        seen.add(generic)
        dose = None
        for match in re.finditer(re.escape(str(med.get("input") or "")), raw_text, re.I):
            after = _DOSE_AFTER.match(raw_text, match.end())
            if after:
                dose = " ".join(after.group(1).split())
                break
        structured.append(
            {
                "raw": med.get("input"),
                "generic": generic,
                "class": med.get("class"),
                "confidence": med.get("confidence"),
                "doseText": dose,
            }
        )
    vocab = _med_vocabulary()
    allergy_spans = [m.span() for m in _ALLERGY_STATEMENT.finditer(raw_text)] + [
        m.span() for m in _NO_ALLERGY.finditer(raw_text)
    ]
    for match in re.finditer(r"\b([A-Za-z][A-Za-z-]{3,})\b", raw_text):
        if any(start <= match.start() < end for start, end in allergy_spans):
            continue  # drug names inside an allergy statement are allergens, not active medications
        word = match.group(1).lower()
        generic = vocab.get(word)
        if not generic or generic in seen:
            continue
        seen.add(generic)
        after = _DOSE_AFTER.match(raw_text, match.end())
        structured.append(
            {
                "raw": match.group(1),
                "generic": generic,
                "class": GENERIC_CLASS.get(generic),
                "confidence": "exact",
                "doseText": " ".join(after.group(1).split()) if after else None,
            }
        )
    return structured


_MISSING_ALIASES = {
    "weight_kg": ("weight", "body weight", "wt"),
    "height_cm": ("height", "ht"),
    "creatinine": ("creatinine", "scr", "srcr", "serum creatinine"),
    "egfr": ("egfr", "gfr"),
    "hemoglobin": ("hemoglobin", "haemoglobin", "hb", "hgb"),
    "wbc": ("wbc", "white blood cell", "white cell count", "tlc", "leukocyte"),
    "platelets": ("platelet", "platelets", "plt"),
    "potassium": ("potassium", "k+"),
    "magnesium": ("magnesium",),
    "sodium": ("sodium",),
    "glucose": ("glucose", "blood sugar"),
    "lactate": ("lactate", "lactic acid"),
    "bilirubin": ("bilirubin", "tbil"),
    "alt": ("alt",),
    "ast": ("ast",),
    "albumin": ("albumin",),
    "calcium": ("calcium",),
    "ckd_stage": ("ckd", "ckd stage", "chronic kidney disease"),
    "pregnancy": ("pregnancy", "pregnant"),
    "weight": ("weight", "body weight"),
    "renal_function": ("renal function", "egfr", "creatinine", "gfr"),
    "allergy_history": ("allergy", "allergies", "allergy history"),
    "allergy_status": ("allergy", "allergies", "allergy history"),
    "hepatic_status": ("hepatic", "liver function", "liver status"),
    "active_medications": ("medication", "medications", "medication list", "drug history", "home medications"),
}


def reconcile_missing(entries, populated):
    """Drop stale 'missing X' entries when X is populated in the final values."""
    kept = []
    for entry in entries or []:
        text = str(entry)
        lowered = text.lower()
        cleared = False
        for field in populated:
            for alias in _MISSING_ALIASES.get(field, (str(field).lower(),)):
                if re.search(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", lowered):
                    cleared = True
                    break
            if cleared:
                break
        if not cleared:
            kept.append(entry)
    return kept


def reconcile_warnings(warnings, populated):
    """Drop absence-style warnings about facts that are actually populated."""
    kept = []
    for warning in warnings or []:
        text = str(warning)
        if not _ABSENCE.search(text):
            kept.append(warning)
            continue
        lowered = text.lower()
        cleared = any(
            re.search(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", lowered)
            for field in populated
            for alias in _MISSING_ALIASES.get(field, (str(field).lower(),))
        )
        if not cleared:
            kept.append(warning)
    return kept


def dosing_missing_and_warnings(v, d, allergies, pregnancy, hepatic, active_medications):
    """Missing dosing facts and contradictions derived from FINAL values only."""
    missing = []
    if "weight_kg" not in v:
        missing.append({"field": "weight", "reason": "weight not documented", "requiredFor": ["weight-based dosing", "CrCl"]})
    if not any(k in v for k in ("egfr", "creatinine", "ckd_stage")):
        missing.append({"field": "renal_function", "reason": "eGFR/creatinine not documented", "requiredFor": ["renal dose band"]})
    if not allergies.get("documented"):
        missing.append({"field": "allergy_history", "reason": "allergy history not documented", "requiredFor": ["allergy safety gate"]})
    if not pregnancy.get("documented") and v.get("sex") == "F" and 12 <= v.get("age", 99) <= 55:
        missing.append({"field": "pregnancy_status", "reason": "pregnancy/lactation status not documented", "requiredFor": ["pregnancy safety gate"]})
    if not hepatic.get("documented"):
        missing.append({"field": "hepatic_status", "reason": "hepatic status not documented", "requiredFor": ["hepatic dose adjustment"]})
    if not active_medications:
        missing.append({"field": "active_medications", "reason": "active medication list not documented", "requiredFor": ["interaction screen"]})
    warnings = []
    if "creatinine" in v and "egfr" not in v and "ckd_stage" not in v:
        warnings.append("Creatinine is documented but eGFR/CKD stage is not; renal dosing bands need eGFR (mL/min or mL/min/1.73 m²).")
    if "ckd_stage" in v and "egfr" in v:
        stage_num = int(str(v["ckd_stage"])[0])
        egfr = v["egfr"]
        if stage_num <= 2 and egfr < 60:
            warnings.append(f"CKD stage {v['ckd_stage']} conflicts with eGFR {egfr:g}; confirm renal function before dosing.")
        if stage_num >= 4 and egfr >= 60:
            warnings.append(f"CKD stage {v['ckd_stage']} conflicts with eGFR {egfr:g}; confirm renal function before dosing.")
    if "weight_kg" in v and not (25 <= v["weight_kg"] <= 300):
        warnings.append(f"Documented weight {v['weight_kg']:g} kg is outside the plausible adult range; confirm before weight-based dosing.")
    if allergies.get("documented"):
        allergy_classes = set(allergies.get("crossReactiveClasses") or [])
        for med in active_medications:
            if med.get("class") in allergy_classes or med.get("generic") in {
                g for item in allergies.get("list") or [] for g in item.get("crossReactiveGenerics") or []
            }:
                warnings.append(
                    f"Documented allergy ({allergies.get('raw')}) is cross-reactive with active medication {med.get('generic')}."
                )
    return missing, warnings


def find_meds(text):
    found = {}
    for m in re.finditer(r"\b([A-Za-z][A-Za-z\-]{2,})\b", text):
        w = m[1].lower()
        if w in NAMES: found.setdefault(NAMES[w], {"input": m[1], "confidence": "exact"})
    for m in re.finditer(r"\b([A-Za-z][A-Za-z\-]{3,})\s+\d+(?:\.\d+)?\b", text):
        w = m[1].lower()
        if w in NAMES: continue
        close = difflib.get_close_matches(w, list(NAMES), n=1, cutoff=0.8)
        if close: found.setdefault(NAMES[close[0]], {"input": m[1], "confidence": "fuzzy"})
    return [{"generic": g, "class": GENERIC_CLASS[g], **info} for g, info in found.items()]


def load_rules(): return json.loads(RULES_PATH.read_text(encoding="utf-8"))


def _met(cond, ctx):
    try:
        return cond["field"] in ctx and OPS[cond["op"]](ctx[cond["field"]], cond["value"])
    except (KeyError, TypeError, ValueError):
        return False


def evaluate_rules(v, d, meds, rules=None):
    ctx = {**v, **d}
    med_flags, case_flags = [], []
    for r in (rules or load_rules())["rules"]:
        conditions = (r.get("applies_when") or {}).get("any", [])
        reasons = [f"{c['field']} {ctx[c['field']]:g} {c['op']} {c['value']:g}" for c in conditions if _met(c, ctx)]
        if not reasons: continue
        base = {k: r.get(k) for k in ("id", "title", "level", "message", "caveat")} | {
            "sources": r.get("sources", []),
            "reasons": reasons,
            "link_terms": r.get("link_terms"),
        }
        if r.get("case_level"): case_flags.append(base)
        else:
            drugs = [m for m in meds if m["class"] in r["drug_classes"]]
            if drugs: med_flags.append(base | {"drugs": drugs})
    return med_flags, case_flags


def patient_summary(v, d):
    parts = []
    if "age" in v: parts.append(f"{v['age']:g}-year-old" + (" woman" if v.get("sex") == "F" else " man" if v.get("sex") == "M" else ""))
    if "sbp" in v: parts.append(f"BP {v['sbp']:g}/{v.get('dbp', 0):g} (MAP {d.get('map', '?')})")
    for k, lab in (("hr", "HR"), ("rr", "RR"), ("spo2", "SpO2"), ("temp", "T")):
        if k in v: parts.append(f"{lab} {v[k]:g}")
    for k, lab in (("hb", "Hb"), ("wbc", "WBC"), ("platelets", "platelets"), ("creatinine", "creatinine"), ("potassium", "K")):
        if k in v: parts.append(f"{lab} {v[k]:g}")
    return "; ".join(parts) or "not given"


def analyze_facts(text, rules=None):
    """Deterministic case analysis. `rules` is an optional list in the rules.json shape."""
    v = extract_values(text); d = derive(v); meds = find_meds(text)
    allergies = extract_allergies(text)
    pregnancy = extract_pregnancy(text)
    hepatic = extract_hepatic(text)
    active_medications = extract_active_medications(text, meds)
    rule_set = {"rules": rules} if rules is not None else None
    mf, cf = evaluate_rules(v, d, meds, rule_set)
    flags = flag_list(v, d)
    if pregnancy.get("pregnant"):
        flags.append({"id": "pregnancy", "label": "Pregnancy documented", "value": pregnancy["status"], "note": ""})
    if pregnancy.get("lactating"):
        flags.append({"id": "lactation", "label": "Lactation documented", "value": pregnancy["status"], "note": ""})
    if hepatic.get("documented") and hepatic.get("impairment") not in (None, "none"):
        flags.append({"id": "hepatic_impairment", "label": "Hepatic impairment documented", "value": hepatic.get("impairment"), "note": hepatic.get("term") or ""})
    missing, warnings = dosing_missing_and_warnings(v, d, allergies, pregnancy, hepatic, active_medications)
    return {"values": v, "derived": d, "flags": flags, "meds": meds, "med_flags": mf, "case_flags": cf,
            "assumptions": [ASSUMPTIONS], "summary": patient_summary(v, d),
            "allergies": allergies, "pregnancy": pregnancy, "hepatic": hepatic,
            "active_medications": active_medications, "missing": missing, "warnings": warnings}
