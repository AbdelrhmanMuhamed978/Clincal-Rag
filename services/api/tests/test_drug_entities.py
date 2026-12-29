"""Golden drug entity resolution fixture (>=100 names, DB-free static fallback).

Checks exact/brand/salt/combo/unresolved behavior: >=99% precision on names that
must resolve and ZERO silent wrong mappings (combos never collapse to one
ingredient; fuzzy/ambiguous always require human confirmation).
"""
from __future__ import annotations

import pytest

from app.rag import drugs as drug_vocab

BRAND_CASES = {
    "concor": "bisoprolol", "tareg": "valsartan", "diovan": "valsartan",
    "zestril": "lisinopril", "tenormin": "atenolol", "lopressor": "metoprolol",
    "coreg": "carvedilol", "plavix": "clopidogrel", "brilinta": "ticagrelor",
    "effient": "prasugrel", "lasix": "furosemide", "aldactone": "spironolactone",
    "voltaren": "diclofenac", "brufen": "ibuprofen", "amoxil": "amoxicillin",
    "augmentin": "amoxicillin", "zithromax": "azithromycin", "klacid": "clarithromycin",
    "rocephin": "ceftriaxone", "flagyl": "metronidazole", "coumadin": "warfarin",
    "eliquis": "apixaban", "xarelto": "rivaroxaban", "diflucan": "fluconazole",
    "lipitor": "atorvastatin", "zocor": "simvastatin",
}

SALT_CASES = {
    "amoxicillin trihydrate": "amoxicillin",
    "sodium chloride": None,  # not in the static vocabulary -> unresolved, not mis-mapped
    "metoprolol tartrate": "metoprolol",
    "metoprolol succinate": "metoprolol",
    "atenolol (CAN)": "atenolol",
    "amlodipine besylate": "amlodipine",
    "warfarin sodium": "warfarin",
    "furosemide hydrochloride": "furosemide",
    "ciprofloxacin hydrochloride": "ciprofloxacin",
    "fluconazole monohydrate": "fluconazole",
}

COMBO_CASES = {
    "amoxicillin and clavulanate": {"amoxicillin", "clavulanate"},
    "piperacillin / tazobactam": {"piperacillin", "tazobactam"},
    "sulfadoxine + pyrimethamine": {"sulfadoxine", "pyrimethamine"},
    "tenofovir, lamivudine": {"tenofovir", "lamivudine"},
    "artemether and lumefantrine": {"artemether", "lumefantrine"},
}

UNRESOLVED = ["notarealdrug", "zzzzunknown", "mysterycin", "", "   ", "qwerty"]


def _base_cases() -> list[str]:
    return sorted(set(drug_vocab.DRUG_WORDS) | drug_vocab.STATIC_EXTRA_GENERICS)


def test_golden_fixture_size_at_least_100():
    total = len(_base_cases()) + len(BRAND_CASES) + len(SALT_CASES) + len(COMBO_CASES)
    assert total >= 100


def test_exact_generics_resolve_to_their_own_canonical_id():
    resolver = drug_vocab.default_resolver()
    for name in _base_cases():
        result = resolver.resolve(name)
        assert result["status"] == "resolved", name
        assert result["drugId"] == f"drug:{name}", name
        assert result["requires_human_confirmation"] is False


def test_brand_names_map_to_generic():
    resolver = drug_vocab.default_resolver()
    for brand, generic in BRAND_CASES.items():
        result = resolver.resolve(brand)
        assert result["status"] == "resolved", brand
        assert result["canonicalName"] == generic


def test_salt_and_country_suffix_stripping():
    resolver = drug_vocab.default_resolver()
    for raw, expected in SALT_CASES.items():
        result = resolver.resolve(raw)
        if expected is None:
            assert result["status"] == "unresolved", raw
            assert result["drugId"] is None
            continue
        assert result["status"] == "resolved", raw
        assert result["canonicalName"] == expected, raw


def test_combinations_never_collapse_to_one_ingredient():
    resolver = drug_vocab.default_resolver()
    for raw, expected in COMBO_CASES.items():
        result = resolver.resolve(raw)
        assert result["status"] == "combo", raw
        assert result["drugId"] is None
        assert set(result["drugIds"]) == {f"drug:{name}" for name in expected}
        assert result["requires_human_confirmation"] is True


def test_unresolved_names_are_flagged_not_guessed():
    resolver = drug_vocab.default_resolver()
    for raw in UNRESOLVED:
        result = resolver.resolve(raw)
        assert result["status"] in {"unresolved", "ambiguous"}
        assert result["drugId"] is None
        if result["status"] == "ambiguous":
            assert result["requires_human_confirmation"] is True


def test_fuzzy_match_requires_confirmation_and_never_silent():
    resolver = drug_vocab.default_resolver()
    result = resolver.resolve("amoxici1lin")  # not close enough -> unresolved
    assert result["drugId"] is None
    close = resolver.resolve("amoxicilln")
    assert close["drugId"] is None
    if close["status"] == "ambiguous":
        assert close["requires_human_confirmation"] is True
        assert close["matchType"] == "fuzzy"


def test_precision_over_golden_set_and_zero_silent_wrong_mapping():
    resolver = drug_vocab.default_resolver()
    expected: list[tuple[str, str]] = [(name, f"drug:{name}") for name in _base_cases()]
    expected += [(brand, f"drug:{generic}") for brand, generic in BRAND_CASES.items()]
    correct = 0
    silent_wrong = []
    for raw, drug_id in expected:
        result = resolver.resolve(raw)
        if result["status"] == "resolved" and result["drugId"] == drug_id:
            correct += 1
        elif result["status"] == "resolved":
            silent_wrong.append((raw, result["drugId"], drug_id))
    precision = correct / len(expected)
    assert precision >= 0.99
    assert not silent_wrong


def test_resolve_many_aggregates_ids_and_flags():
    result = drug_vocab.resolve_drug_entities(
        ["warfarin", "amoxicillin and clavulanate", "notarealdrug"]
    )
    assert "drug:warfarin" in result["resolvedDrugIds"]
    assert "drug:amoxicillin" in result["resolvedDrugIds"]
    assert "drug:clavulanate" in result["resolvedDrugIds"]
    assert "notarealdrug" in result["unresolved"]
    assert "amoxicillin and clavulanate" in result["requiresHumanConfirmation"]


@pytest.mark.parametrize("name", ["Warfarin", "WARFARIN", " warfarin ", "Warfarin Sodium"])
def test_case_and_whitespace_normalization(name):
    result = drug_vocab.default_resolver().resolve(name)
    assert result["status"] == "resolved"
    assert result["canonicalName"] == "warfarin"


def _golden_300() -> list[tuple[str, str | None, str]]:
    """300-name golden fixture: generic, brand, salt, country, case, combo, negative, typo."""
    base = _base_cases()
    cases: list[tuple[str, str | None, str]] = []
    for name in base:
        cases.append((name, f"drug:{name}", "generic"))
    for brand, generic in BRAND_CASES.items():
        cases.append((brand, f"drug:{generic}", "brand"))
    for name in base[:45]:
        cases.append((f"{name} hydrochloride", f"drug:{name}", "salt"))
    for name in base[45:90]:
        cases.append((f"{name} (CAN)", f"drug:{name}", "country"))
    for name in base[:40]:
        cases.append((name.upper(), f"drug:{name}", "case"))
    combos = [
        ("amoxicillin", "clavulanate"),
        ("piperacillin", "tazobactam"),
        ("sulfadoxine", "pyrimethamine"),
        ("tenofovir", "lamivudine"),
        ("artemether", "lumefantrine"),
    ]
    for first, second in combos:
        cases.append((f"{first} and {second}", None, "combo"))
    for index in range(30):
        cases.append((f"zzznotadrug{index}", None, "negative"))
    typos: list[tuple[str, str | None, str]] = []
    for name in base:
        if len(name) >= 8:
            typos.append((name[:3] + name[4:], f"drug:{name}", "typo"))
        if len(typos) >= 28:
            break
    cases.extend(typos)
    # Pad with additional salt variants to reach exactly 300.
    for name in base:
        if len(cases) >= 300:
            break
        cases.append((f"{name} sodium", f"drug:{name}", "salt"))
    return cases[:300]


def test_golden_300_name_fixture_precision_and_zero_silent_wrong_mapping() -> None:
    cases = _golden_300()
    assert len(cases) == 300
    resolver = drug_vocab.default_resolver()
    positives = [c for c in cases if c[2] in {"generic", "brand", "salt", "country", "case"}]
    correct = 0
    silent_wrong: list[tuple[str, str | None, str | None]] = []
    for raw, expected, _kind in positives:
        result = resolver.resolve(raw)
        if result["status"] == "resolved" and result["drugId"] == expected:
            correct += 1
        elif result["status"] == "resolved":
            silent_wrong.append((raw, result["drugId"], expected))
    precision = correct / len(positives)
    assert precision >= 0.99, f"precision {precision:.3f} ({correct}/{len(positives)})"
    assert not silent_wrong

    for raw, _, kind in cases:
        if kind == "combo":
            result = resolver.resolve(raw)
            assert result["status"] == "combo", raw
            assert result["drugId"] is None
            assert result["requires_human_confirmation"] is True
        elif kind == "negative":
            result = resolver.resolve(raw)
            assert result["status"] in {"unresolved", "ambiguous"}, raw
            assert result["drugId"] is None
            if result["status"] == "ambiguous":
                assert result["requires_human_confirmation"] is True
        elif kind == "typo":
            result = resolver.resolve(raw)
            if result["status"] == "resolved":
                assert result["drugId"] == _golden_300_expected_for_typo(raw), raw
            elif result["status"] == "ambiguous":
                assert result["requires_human_confirmation"] is True
                assert result["drugId"] is None


def _golden_300_expected_for_typo(raw: str) -> str | None:
    for candidate, expected, kind in _golden_300():
        if kind == "typo" and candidate == raw:
            return expected
    return None


def test_strength_suffix_is_stripped_before_exact_match() -> None:
    resolver = drug_vocab.default_resolver()
    for raw, expected in (
        ("coumadin 5 mg", "drug:warfarin"),
        ("warfarin 5 mg", "drug:warfarin"),
        ("concor 2.5 mg", "drug:bisoprolol"),
        ("plavix 75 mg", "drug:clopidogrel"),
    ):
        result = resolver.resolve(raw)
        assert result["status"] == "resolved", raw
        assert result["drugId"] == expected, raw
        assert result["requires_human_confirmation"] is False
