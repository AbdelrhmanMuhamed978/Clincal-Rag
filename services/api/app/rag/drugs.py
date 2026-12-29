"""Common drug vocabulary used by deterministic parsers and medication tables.

Also hosts canonical drug entity resolution. When ``DRUG_KB_ENABLED=true`` the
resolver is built from ``clinical_drugs.drug_entities`` / ``drug_products``;
otherwise (and in DB-free unit tests) a deterministic static fallback derived
from the vocabulary below is used. Resolution never silently maps a combination
product to one ingredient and never silently accepts a fuzzy match: both are
flagged with ``requires_human_confirmation=True``.
"""
from __future__ import annotations

import difflib
import re
from typing import Any

DRUG_WORDS = {
    "amphotericin",
    "flucytosine",
    "fluconazole",
    "artemether",
    "lumefantrine",
    "artesunate",
    "amodiaquine",
    "mefloquine",
    "piperaquine",
    "sulfadoxine",
    "pyrimethamine",
    "cotrimoxazole",
    "trimethoprim",
    "isoniazid",
    "rifampicin",
    "rifampin",
    "pyrazinamide",
    "ethambutol",
    "tenofovir",
    "lamivudine",
    "emtricitabine",
    "dolutegravir",
    "efavirenz",
    "nevirapine",
    "lopinavir",
    "ritonavir",
    "dapsone",
    "azithromycin",
    "clarithromycin",
    "ceftriaxone",
    "cefepime",
    "piperacillin",
    "tazobactam",
    "meropenem",
    "vancomycin",
    "gentamicin",
    "amikacin",
    "doxycycline",
    "clindamycin",
    "metronidazole",
    "acyclovir",
    "ganciclovir",
    "prednisone",
    "dexamethasone",
    "hydrocortisone",
    "furosemide",
    "spironolactone",
    "insulin",
    "heparin",
    "warfarin",
    "norepinephrine",
    "epinephrine",
    "dopamine",
    "dobutamine",
    "vasopressin",
    "phenylephrine",
    "cefazolin",
    "nafcillin",
    "oxacillin",
    "ampicillin",
    "penicillin",
    "ceftazidime",
    "cefotaxime",
    "ertapenem",
    "imipenem",
    "cilastatin",
    "linezolid",
    "daptomycin",
    "colistin",
    "levofloxacin",
    "ciprofloxacin",
    "moxifloxacin",
    "caspofungin",
    "micafungin",
    "voriconazole",
    "posaconazole",
    "amoxicillin",
    "clavulanate",
    "aztreonam",
    "oseltamivir",
    "methylprednisolone",
    "clopidogrel",
    "aspirin",
    "apixaban",
    "rivaroxaban",
    "atorvastatin",
}

# ---------------------------------------------------------------------------
# Canonical entity resolution
# ---------------------------------------------------------------------------

# Static brand -> generic fallback (Egypt/common market examples). The full
# synonym graph comes from clinical_drugs when the drug KB is enabled.
STATIC_BRANDS = {
    "concor": "bisoprolol",
    "tareg": "valsartan",
    "diovan": "valsartan",
    "zestril": "lisinopril",
    "tenormin": "atenolol",
    "lopressor": "metoprolol",
    "coreg": "carvedilol",
    "plavix": "clopidogrel",
    "brilinta": "ticagrelor",
    "effient": "prasugrel",
    "lasix": "furosemide",
    "aldactone": "spironolactone",
    "voltaren": "diclofenac",
    "brufen": "ibuprofen",
    "amoxil": "amoxicillin",
    "augmentin": "amoxicillin",
    "zithromax": "azithromycin",
    "klacid": "clarithromycin",
    "rocephin": "ceftriaxone",
    "flagyl": "metronidazole",
    "coumadin": "warfarin",
    "eliquis": "apixaban",
    "xarelto": "rivaroxaban",
    "diflucan": "fluconazole",
    "lipitor": "atorvastatin",
    "zocor": "simvastatin",
    "norflox": "norfloxacin",
}

# Extra generics needed by the static fallback (not all are in DRUG_WORDS).
STATIC_EXTRA_GENERICS = {
    "bisoprolol", "valsartan", "lisinopril", "atenolol", "metoprolol",
    "carvedilol", "ticagrelor", "prasugrel", "diclofenac", "ibuprofen",
    "simvastatin", "norfloxacin", "losartan", "enalapril", "ramipril",
    "amlodipine", "omeprazole", "pantoprazole", "paracetamol", "acetaminophen",
    "ketoconazole", "amiodarone", "digoxin", "morphine", "fentanyl",
    "salbutamol", "budesonide", "fluticasone", "montelukast", "sitagliptin",
    "metformin", "glibenclamide", "gliclazide", "empagliflozin", "dapagliflozin",
}

SALT_WORDS = {
    "hydrochloride", "hcl", "sodium", "potassium", "disodium", "sulfate",
    "sulphate", "phosphate", "acetate", "maleate", "tartrate", "besylate",
    "besilate", "mesylate", "mesilate", "tosylate", "citrate", "hydrate",
    "trihydrate", "monohydrate", "dihydrate", "anhydrous", "hydrobromide",
    "hbr", "nitrate", "lactate", "succinate", "fumarate", "hemifumarate",
    "oxalate", "pamoate", "stearate", "valerate", "propionate", "dipropionate",
    "lysine", "arginine", "tromethamine", "trometamol", "xinafoate", "hyclate",
    "calcium", "magnesium", "aluminium", "aluminum", "zinc", "dihydrochloride",
    "sulphite", "sulfite", "chloride", "bromide", "iodide", "carbonate",
}

_COUNTRY_SUFFIX = re.compile(r"\((?:can|us|usa|uk|intl|international)\)\s*$", re.I)
_COMBO_SPLIT = re.compile(r"\s+(?:and|with|plus)\s+|\s*/\s*|\s*,\s*|\s*\+\s*", re.I)
_STRENGTH_SUFFIX = re.compile(
    r"\s+\d+(?:\.\d+)?\s*(?:mg|mcg|µg|g|ml|units?|iu|meq|mmol|%)\b.*$", re.I
)


def _strip_strength_suffix(raw: str) -> str:
    """``coumadin 5 mg`` -> ``coumadin`` (strength/form tail removed, then normalized)."""
    stripped = _STRENGTH_SUFFIX.sub("", str(raw or "").strip())
    return normalize_drug_name(stripped)


def normalize_drug_name(name: str) -> str:
    """Lowercase, strip punctuation/country suffixes and salt/hydrate words."""
    text = str(name or "").strip().lower()
    text = _COUNTRY_SUFFIX.sub("", text).strip()
    text = re.sub(r"\([^)]*\)", " ", text)  # drop parenthetical marketing notes
    text = re.sub(r"[^a-z0-9\s/+,-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" ,.-")
    tokens = text.split()
    while tokens and tokens[-1] in SALT_WORDS:
        tokens.pop()
    while tokens and tokens[0] in SALT_WORDS:
        tokens.pop(0)
    return " ".join(tokens)


def split_combination(name: str) -> list[str]:
    """Split a combination product name into component names (never merge)."""
    text = str(name or "").strip()
    if not text:
        return []
    parts = [part.strip() for part in _COMBO_SPLIT.split(text) if part and part.strip()]
    return parts if len(parts) > 1 else []


def _static_entities() -> list[dict[str, Any]]:
    generics = sorted(set(DRUG_WORDS) | STATIC_EXTRA_GENERICS | set(STATIC_BRANDS.values()))
    entities: list[dict[str, Any]] = []
    for generic in generics:
        synonyms = sorted({brand for brand, target in STATIC_BRANDS.items() if target == generic})
        entities.append(
            {
                "drugId": f"drug:{generic}",
                "canonicalName": generic,
                "normalizedName": generic,
                "synonyms": synonyms,
                "isCombination": False,
                "source": "static-fallback",
            }
        )
    return entities


class EntityResolver:
    """Deterministic exact-first resolver over canonical entity records."""

    def __init__(self, entities: list[dict[str, Any]]) -> None:
        self._exact: dict[str, list[dict[str, Any]]] = {}
        for entity in entities:
            names = {entity.get("canonicalName") or "", entity.get("normalizedName") or ""}
            names.update(entity.get("synonyms") or [])
            for raw in names:
                normalized = normalize_drug_name(raw)
                if not normalized:
                    continue
                bucket = self._exact.setdefault(normalized, [])
                if entity not in bucket:
                    bucket.append(entity)
        self._vocabulary = sorted(self._exact)

    @classmethod
    def static_fallback(cls) -> EntityResolver:
        return cls(_static_entities())

    @property
    def canonical_ids(self) -> set[str]:
        """Every canonical drug id known to this resolver."""
        return {
            str(entity.get("drugId"))
            for bucket in self._exact.values()
            for entity in bucket
            if entity.get("drugId")
        }

    def has_exact(self, raw_name: str) -> bool:
        """True when the normalized name maps exactly to at least one entity."""
        return bool(self._exact.get(normalize_drug_name(raw_name)))

    def _single(self, raw_name: str) -> dict[str, Any]:
        original = str(raw_name or "").strip()
        normalized = normalize_drug_name(original)
        result: dict[str, Any] = {
            "input": original,
            "normalized": normalized,
            "status": "unresolved",
            "drugId": None,
            "canonicalName": None,
            "candidates": [],
            "matchType": None,
            "requires_human_confirmation": False,
        }
        if not normalized:
            return result
        matches = self._exact.get(normalized) or []
        if not matches:
            stripped = _strip_strength_suffix(original)
            if stripped and stripped != normalized:
                stripped_matches = self._exact.get(stripped) or []
                if stripped_matches:
                    matches = stripped_matches
                    normalized = stripped
        if len(matches) == 1:
            entity = matches[0]
            result.update(
                status="resolved",
                drugId=entity.get("drugId"),
                canonicalName=entity.get("canonicalName"),
                matchType="exact",
            )
            return result
        if len(matches) > 1:
            result.update(
                status="ambiguous",
                candidates=[entity.get("drugId") for entity in matches],
                matchType="exact-multiple",
                requires_human_confirmation=True,
            )
            return result
        close = difflib.get_close_matches(normalized, self._vocabulary, n=3, cutoff=0.88)
        if close:
            candidates: list[str] = []
            for key in close:
                for entity in self._exact.get(key) or []:
                    candidates.append(str(entity.get("drugId")))
            result.update(
                status="ambiguous",
                candidates=candidates,
                matchType="fuzzy",
                requires_human_confirmation=True,
            )
        return result

    def resolve(self, raw_name: str) -> dict[str, Any]:
        """Resolve one raw name; combinations return every component id."""
        components = split_combination(raw_name)
        if components:
            resolved = [self._single(component) for component in components]
            ids = [item["drugId"] for item in resolved if item["status"] == "resolved"]
            unresolved = [item["input"] for item in resolved if item["status"] != "resolved"]
            status = "combo" if len(ids) == len(components) and ids else "unresolved"
            return {
                "input": raw_name,
                "normalized": normalize_drug_name(raw_name),
                "status": status if not unresolved else "unresolved",
                "drugId": None,
                "drugIds": ids,
                "canonicalName": None,
                "components": resolved,
                "unresolvedComponents": unresolved,
                "candidates": [],
                "matchType": "combination",
                # A combination is NEVER silently collapsed to a single ingredient.
                "requires_human_confirmation": True,
            }
        return self._single(raw_name)

    def resolve_many(self, raw_names: list[str]) -> dict[str, Any]:
        results = [self.resolve(name) for name in raw_names if str(name or "").strip()]
        resolved_ids: list[str] = []
        for item in results:
            if item["status"] == "resolved" and item["drugId"]:
                resolved_ids.append(item["drugId"])
            resolved_ids.extend(item.get("drugIds") or [])
        return {
            "results": results,
            "resolvedDrugIds": list(dict.fromkeys(resolved_ids)),
            "unresolved": [item["input"] for item in results if item["status"] == "unresolved"],
            "requiresHumanConfirmation": [
                item["input"] for item in results if item.get("requires_human_confirmation")
            ],
        }


_DEFAULT_RESOLVER: EntityResolver | None = None


def default_resolver() -> EntityResolver:
    global _DEFAULT_RESOLVER
    if _DEFAULT_RESOLVER is None:
        _DEFAULT_RESOLVER = EntityResolver.static_fallback()
    return _DEFAULT_RESOLVER


def resolve_drug_entities(
    raw_names: list[str], *, resolver: EntityResolver | None = None
) -> dict[str, Any]:
    """Public helper used by the drug knowledge facade and MCP tools."""
    return (resolver or default_resolver()).resolve_many(raw_names)

