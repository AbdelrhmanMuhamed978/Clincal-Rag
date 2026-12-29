"""DB-free ETL tests with in-memory SQLite fixtures (join-key and exclusion rules)."""
from __future__ import annotations

import sqlite3

from app.rag import drug_etl


def _gbx() -> sqlite3.Connection:
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.executescript(
        """
        CREATE TABLE ActiveIngredient (_id INTEGER, Name TEXT, Lexi_id INTEGER, Lexi_GlobalId INTEGER, Lexi_name TEXT, Mart_id INTEGER, Mart_name TEXT);
        CREATE TABLE Form (_id INTEGER, Name TEXT);
        CREATE TABLE Company (_id INTEGER, Name TEXT);
        CREATE TABLE Medicine_ActiveIngredient_Unit (_id INTEGER, Name TEXT);
        CREATE TABLE Medicine_ActiveIngredient (_id INTEGER, Medicine_id INTEGER, ActiveIngredient_id INTEGER, Concentration TEXT, Unit_id INTEGER);
        CREATE TABLE Medicine (_id INTEGER, Name TEXT, Form_id INTEGER, Company_id INTEGER, Price REAL, Size TEXT);
        CREATE TABLE persons (_id INTEGER, Name TEXT);
        CREATE TABLE favorites (_id INTEGER, Name TEXT);
        CREATE TABLE history (_id INTEGER, Name TEXT);
        INSERT INTO ActiveIngredient VALUES (1, 'warfarin sodium', 101, 201, 'Warfarin', 301, 'Warfarin Sodium');
        INSERT INTO ActiveIngredient VALUES (2, 'amoxicillin', 102, 202, 'Amoxicillin', 302, 'Amoxicillin');
        INSERT INTO ActiveIngredient VALUES (3, 'clavulanate potassium', 103, 203, 'Clavulanate', 303, 'Clavulanic Acid');
        INSERT INTO Form VALUES (10, 'Tablet'), (11, 'Vial');
        INSERT INTO Company VALUES (20, 'Company A');
        INSERT INTO Medicine_ActiveIngredient_Unit VALUES (30, 'mg'), (31, 'mg/mL');
        INSERT INTO Medicine VALUES (100, 'Warfarin 5 mg tablet', 10, 20, 25.0, '30');
        INSERT INTO Medicine VALUES (101, 'Amoxicillin 500 mg capsule', 10, 20, 12.5, '21');
        INSERT INTO Medicine VALUES (102, 'Amoxicillin/Clavulanate 1 g vial', 11, 20, 60.0, '1');
        INSERT INTO Medicine VALUES (103, 'Unlinked Product', 10, 20, 1.0, '1');
        INSERT INTO Medicine_ActiveIngredient VALUES (1, 100, 1, '5', 30);
        INSERT INTO Medicine_ActiveIngredient VALUES (2, 101, 2, '500', 30);
        INSERT INTO Medicine_ActiveIngredient VALUES (3, 102, 2, '875', 30);
        INSERT INTO Medicine_ActiveIngredient VALUES (4, 102, 3, '125', 30);
        INSERT INTO persons VALUES (1, 'Some Person Product 10 mg');
        INSERT INTO favorites VALUES (1, 'Favourite Product');
        INSERT INTO history VALUES (1, 'History Product');
        """
    )
    return con


def test_gbx_excludes_persons_favorites_history_and_unlinked_products() -> None:
    result = drug_etl.load_gbx(_gbx())
    assert len(result["entities"]) == 3
    names = {e["canonicalName"] for e in result["entities"]}
    assert names == {"warfarin sodium", "amoxicillin", "clavulanate potassium"}
    products = result["products"]
    assert {p["productId"] for p in products} == {"gbx:100", "gbx:101", "gbx:102"}
    assert not any("Person" in p["name"] or "Favourite" in p["name"] or "History" in p["name"] for p in products)
    combo = next(p for p in products if p["productId"] == "gbx:102")
    assert combo["isCombination"] is True
    assert combo["canonicalDrugIds"] == ["drug:amoxicillin", "drug:clavulanate"]
    assert combo["priceNote"] == "catalog snapshot, not a quote"
    assert combo["currency"] == "EGP" and combo["market"] == "EG"
    tablet = next(p for p in products if p["productId"] == "gbx:100")
    assert tablet["form"] == "tablet"
    assert tablet["ingredientAmounts"][0]["amount"] == "5"
    assert tablet["ingredientAmounts"][0]["unit"] == "mg"
    assert tablet["snapshotDate"] if "snapshotDate" in tablet else True


def test_gbx_form_normalization_keeps_raw_form() -> None:
    assert drug_etl.normalize_form("Tabs") == "tablet"
    assert drug_etl.normalize_form("Syrup") == "syrup"
    assert drug_etl.normalize_form("weird form") == "weird form"
    assert drug_etl.normalize_form("") == "unspecified"


def _lxp() -> sqlite3.Connection:
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.executescript(
        """
        CREATE TABLE version (productcode TEXT, version_id INTEGER, laststatement_id INTEGER, build INTEGER);
        CREATE TABLE Lexi_Field_Label (_id INTEGER, view_id INTEGER, fieldtype_id INTEGER, label TEXT, sequence INTEGER);
        CREATE TABLE Lexi_Field (_id INTEGER, fieldtype_id INTEGER, document_id INTEGER, content TEXT);
        CREATE TABLE Lexi_Document (_id INTEGER, globalid INTEGER, chapter_id INTEGER, title TEXT);
        INSERT INTO version VALUES ('1_patch_f', 17, 1, 0);
        INSERT INTO Lexi_Field_Label VALUES (1, 22731, 1, 'Dosing: Adult', 1), (2, 22731, 2, 'Contraindications', 2), (3, 99999, 1, 'Other view', 1);
        INSERT INTO Lexi_Document VALUES (10, 500, 2, 'Warfarin'), (11, 500, 1, 'Warfarin legacy'), (12, 501, 2, 'Heparin');
        INSERT INTO Lexi_Field VALUES (1, 1, 10, '<p>5 mg once daily</p>'), (2, 2, 10, '<p>pregnancy</p>'), (3, 1, 11, '<p>legacy dosing</p>'), (4, 1, 12, '<p>5000 units</p>');
        """
    )
    return con


def test_lxp_chapter2_wins_over_legacy_and_uses_view_22731() -> None:
    assert drug_etl.lxp_version(_lxp()) == {
        "productcode": "1_patch_f",
        "version_id": 17,
        "laststatement_id": 1,
        "build": 0,
        "sourceVersion": "lxp:1_patch_f:17",
    }
    monos = drug_etl.lxp_monographs(_lxp())
    by_title = {}
    for mono in monos:
        by_title.setdefault(mono["title"], []).append(mono)
    # Same globalid in chapter 2 and chapter 1 -> only chapter 2 is kept.
    assert len(by_title["Warfarin"]) == 1
    warfarin = by_title["Warfarin"][0]
    assert warfarin["legacy"] is False
    assert warfarin["sourceDocId"] == 10
    labels = [s["sectionLabel"] for s in warfarin["sections"]]
    assert labels == ["Dosing: Adult", "Contraindications"]
    # Labels from another view_id are ignored.
    assert all("Other view" not in s["label"] for m in monos for s in m["sections"])
    assert by_title["Heparin"][0]["sections"][0]["rawHtml"] == "<p>5000 units</p>"


def test_mrd_joins_on_mart_id_not_underscore_id() -> None:
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.executescript(
        """
        CREATE TABLE mart_viewfield (_id INTEGER, view_id INTEGER, fieldtype_id INTEGER, label TEXT, sequence INTEGER);
        CREATE TABLE mart_field (_id INTEGER, fieldtype_id INTEGER, document_id INTEGER, content TEXT);
        CREATE TABLE mart_document_shortened (_id INTEGER, mart_id INTEGER, mart_name TEXT);
        INSERT INTO mart_viewfield VALUES (1, 26751, 7, 'Uses', 1), (2, 26752, 8, 'Dosing', 2);
        INSERT INTO mart_document_shortened VALUES (1, 777, 'Atropine'), (2, 777, 'Atropine duplicate'), (3, 778, 'Heparin');
        INSERT INTO mart_field VALUES (1, 7, 777, '<p>Atropine uses text</p>'), (2, 8, 777, '<p>Atropine dosing text</p>'), (3, 7, 778, '<p>Heparin uses</p>');
        """
    )
    monos = drug_etl.mrd_monographs(con)
    assert len(monos) == 2  # duplicate mart_id deduped
    atropine = next(m for m in monos if m["title"] == "Atropine")
    assert atropine["sourceDocId"] == 777
    assert [s["sectionLabel"] for s in atropine["sections"]] == ["Uses", "Dosing"]
    assert all(m["population"] == "international/off-label" for m in monos)


def test_npd_uses_view_22891() -> None:
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.executescript(
        """
        CREATE TABLE pdh_viewfield (_id INTEGER, view_id INTEGER, fieldtype_id INTEGER, label TEXT, sequence INTEGER);
        CREATE TABLE pdh_field (_id INTEGER, fieldtype_id INTEGER, document_id INTEGER, content TEXT);
        CREATE TABLE pdh_document (_id INTEGER, globalid INTEGER, title TEXT);
        INSERT INTO pdh_viewfield VALUES (1, 22891, 5, 'Dosing: Pediatric', 1), (2, 1, 6, 'Ignored', 1);
        INSERT INTO pdh_document VALUES (1, 900, 'Amoxicillin pediatric');
        INSERT INTO pdh_field VALUES (1, 5, 1, '<p>25 mg/kg/day</p>'), (2, 6, 1, '<p>ignored</p>');
        """
    )
    monos = drug_etl.npd_monographs(con)
    assert len(monos) == 1
    assert monos[0]["population"] == "pediatric/neonatal"
    assert [s["sectionLabel"] for s in monos[0]["sections"]] == ["Dosing: Pediatric"]


def test_ddi_joins_item_id_not_underscore_id_and_prefers_generic() -> None:
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.executescript(
        """
        CREATE TABLE item (_id INTEGER, item_id INTEGER, brand_id INTEGER, name TEXT);
        CREATE TABLE severity (_id INTEGER, severity TEXT);
        CREATE TABLE onset (_id INTEGER, onset TEXT);
        CREATE TABLE reliability (_id INTEGER, reliability TEXT);
        CREATE TABLE monograph (_id INTEGER, risk INTEGER, object_id INTEGER, precipitant_id INTEGER, summary TEXT, severity_id INTEGER, onset_id INTEGER, reliability_id INTEGER, management TEXT);
        INSERT INTO item VALUES (1, 3428, NULL, 'Warfarin'), (2, 3428, 9, 'Coumadin'), (3, 871, NULL, 'Clopidogrel'), (4, 871, 8, 'Plavix');
        INSERT INTO severity VALUES (1, 'Major'), (2, 'Moderate');
        INSERT INTO onset VALUES (1, 'Rapid');
        INSERT INTO reliability VALUES (1, 'Fair');
        INSERT INTO monograph VALUES (1, 3, 3428, 871, 'Clopidogrel may enhance warfarin.', 1, 1, 1, 'Monitor bleeding.');
        """
    )
    rows = drug_etl.ddi_interactions(con)
    assert len(rows) == 1
    row = rows[0]
    assert row["objectName"] == "Warfarin"
    assert row["precipitantName"] == "Clopidogrel"
    assert row["objectResolvedGeneric"] is True
    assert row["precipitantResolvedGeneric"] is True
    assert row["severityLabel"] == "Major" and row["riskRaw"] == 3
    assert row["onsetLabel"] == "Rapid" and row["reliabilityLabel"] == "Fair"
    assert row["summary"] == "Clopidogrel may enhance warfarin."
    assert row["management"] == "Monitor bleeding."
    assert row["objectItemId"] == 3428 and row["precipitantItemId"] == 871


def test_cco_plans_and_clc_inventory() -> None:
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.executescript(
        """
        CREATE TABLE f5cc_fieldlabel (_id INTEGER, view_id INTEGER, fieldtype_id INTEGER, label TEXT, sequence INTEGER);
        CREATE TABLE f5cc_field (_id INTEGER, fieldtype_id INTEGER, document_id INTEGER, content TEXT);
        CREATE TABLE f5cc_indexitem (_id INTEGER, indextype_id INTEGER, name TEXT);
        CREATE TABLE f5cc_indexitem_document (_id INTEGER, indexitem_id INTEGER, document_id INTEGER);
        INSERT INTO f5cc_fieldlabel VALUES (1, 9243, 838, 'Basics', 1), (2, 9243, 840, 'Treatment', 2);
        INSERT INTO f5cc_indexitem VALUES (1, 1, 'J18 - Pneumonia'), (2, 1, 'Community-acquired pneumonia');
        INSERT INTO f5cc_indexitem_document VALUES (1, 1, 55), (2, 2, 55);
        INSERT INTO f5cc_field VALUES (1, 838, 55, '<p>Basics text</p>'), (2, 840, 55, '<ul><li>Give antibiotics</li></ul>');
        CREATE TABLE clc_viewfield (_id INTEGER, view_id INTEGER, fieldtype_id INTEGER, label TEXT, sequence INTEGER);
        CREATE TABLE clc_document (_id INTEGER, globalid INTEGER, chapter_id INTEGER, title TEXT);
        CREATE TABLE clc_field (_id INTEGER, fieldtype_id INTEGER, document_id INTEGER, content TEXT);
        INSERT INTO clc_viewfield VALUES (1, 1, 3, 'Formula', 1);
        INSERT INTO clc_document VALUES (1, 1, 1, 'Cockcroft-Gault');
        INSERT INTO clc_field VALUES (1, 3, 1, '<script>alert(1)</script>formula');
        """
    )
    plans = drug_etl.cco_plans(con)
    assert len(plans) == 1
    plan = plans[0]
    assert plan["conditionId"] == "cco:55"
    assert plan["icd10"] == ["J18"]
    assert "Community-acquired pneumonia" in plan["name"] or "Pneumonia" in plan["name"]
    assert plan["use"] == "plan-checklist-only"
    assert plan["sections"]["basics"] == "Basics text"
    assert "- Give antibiotics" in plan["sections"]["treatment"]

    inventory = drug_etl.clc_calculators(con)
    assert inventory[0]["calculatorId"] == "clc:1"
    assert inventory[0]["name"] == "Cockcroft-Gault"
    assert inventory[0]["executable"] is False
    assert inventory[0]["labels"] == ["Formula"]


def test_extract_dose_rules_are_unreviewed_with_numeric_provenance() -> None:
    monograph = {
        "source": "lexicomp",
        "sourceDocId": 6346,
        "title": "Amoxicillin",
        "sections": [
            {
                "sectionLabel": "Dosing: Adult",
                "rawHtml": (
                    "<p><b>Community-acquired pneumonia:</b> 500 mg orally every 12 hours for 5 days.</p>"
                    "<p>Maximum dose: 4 g/day.</p>"
                    "<p>CrCl 30 to 50 mL/min: 250 mg every 12 hours.</p>"
                ),
            },
            {"sectionLabel": "Contraindications", "rawHtml": "<p>penicillin allergy</p>"},
        ],
    }
    rules = drug_etl.extract_dose_rules(monograph, "drug:amoxicillin", "amoxicillin")
    assert rules, "expected at least one seed dose rule"
    first = rules[0]
    assert first["ruleId"].startswith("lxp:6346:dosing-adult:")
    assert first["drugId"] == "drug:amoxicillin"
    assert first["population"]["ageGroup"] == "adult"
    assert first["route"] == "oral"
    assert first["dose"]["amount"] == 500.0 and first["dose"]["unit"] == "mg"
    assert first["frequency"] == "every 12 hours"
    assert first["duration"] == "for 5 days"
    assert first["review"] == {"status": "unreviewed", "reviewer": None, "reviewedAt": None}
    assert first["extraction"]["method"] == "deterministic-seed-parser"
    quote = first["source"]["quote"]
    assert "500 mg orally every 12 hours" in quote
    for token in ("500", "12", "5"):
        assert token in quote
    assert all(r["review"]["status"] == "unreviewed" for r in rules)
    # Every numeric token extracted must appear in its own source quote.
    for rule in rules:
        quote_numbers = set(drug_etl._numeric_tokens(rule["source"]["quote"]))
        for token in drug_etl._numeric_tokens(rule["dose"]["text"]):
            assert token in quote_numbers, rule["ruleId"]
        if rule["maxDose"]:
            for token in drug_etl._numeric_tokens(rule["maxDose"]["amount"]):
                assert token in quote_numbers
    # Renal band is captured with explicit unit.
    renal_rules = [r for r in rules if r["renalBands"]]
    assert renal_rules, rules
    band = renal_rules[0]["renalBands"][0]
    assert band["minGfr"] == 30 and band["maxGfr"] == 50
    assert band["gfrUnit"] == "mL/min"
    # Non-formulary drugs yield no seed rules.
    other = drug_etl.extract_dose_rules(monograph, "drug:unknown", "madeupium")
    assert other == []
    assert drug_etl.in_formulary("Amoxicillin and Clavulanate")
    assert not drug_etl.in_formulary("Madeupium")


def test_monograph_section_chunks_keep_exact_spans_and_metadata() -> None:
    monograph = {
        "source": "lexicomp",
        "sourceDocId": 1,
        "population": "adult",
        "legacy": False,
        "sections": [
            {"sectionLabel": "Dosing: Adult", "rawHtml": "<p>500 mg every 8 hours.</p>"}
        ],
    }
    chunks = list(
        drug_etl.monograph_section_chunks(
            monograph,
            "drug:amoxicillin",
            "amoxicillin",
            count_tokens=lambda text: max(1, len(text.split())),
            max_tokens=50,
            snapshot_date="2026-12-29",
            keep_raw_html=False,
        )
    )
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk["text"] == "500 mg every 8 hours."
    assert chunk["charStart"] == 0 and chunk["charEnd"] == len(chunk["text"])
    assert chunk["drugId"] == "drug:amoxicillin"
    assert chunk["source"] == "lexicomp"
    assert chunk["sectionLabel"] == "Dosing: Adult"
    assert chunk["evidenceClass"] == "drug_label"
    assert chunk["reviewStatus"] == "unreviewed"
    assert "rawHtml" not in chunk
