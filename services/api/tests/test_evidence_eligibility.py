"""Synthetic tests for the deterministic evidence-eligibility classifier."""
from __future__ import annotations

from app.rag import evidence_eligibility as ee


def _label(text: str, **kwargs: object) -> str | None:
    return ee.classify_unit(text, **kwargs)  # type: ignore[arg-type]


def test_toc_with_dotted_leaders_is_non_evidence() -> None:
    page_text = (
        "Contents\n"
        "7.2.6 Anticoagulation in patients undergoing catheter ablation .... 46\n"
        "7.2.7 Stroke prevention in atrial fibrillation ........ 47\n"
        "7.2.8 Bleeding risk assessment ........ 48\n"
    )
    signals = ee.analyze_page(page_text)
    assert signals.toc_like is True
    unit = "7.2.6 Anticoagulation in patients undergoing catheter ablation .... 46"
    assert (
        _label(
            unit,
            section="Contents",
            section_path=["Contents"],
            page_signals=signals,
            page_number=2,
            page_count=10,
        )
        == "toc"
    )


def test_toc_entries_with_trailing_page_numbers_on_own_lines() -> None:
    page_text = (
        "Table of contents\n"
        "1. Introduction\n"
        "5\n"
        "2. Methods\n"
        "9\n"
        "3. Results\n"
        "14\n"
        "4. Recommendations\n"
        "21\n"
    )
    signals = ee.analyze_page(page_text)
    assert signals.toc_like is True
    unit = "1. Introduction\n2. Methods\n3. Results\n4. Recommendations"
    assert (
        _label(unit, page_signals=signals, page_number=2, page_count=30)
        == "toc"
    )


def test_reference_list_is_non_evidence() -> None:
    page_text = (
        "References\n"
        "1. Ware LB, Matthay MA. The acute respiratory distress syndrome. "
        "N Engl J Med 2000; 342: 1334-1349. doi:10.1056/NEJM200005043421801\n"
        "2. Matthay MA, Zemans RL. The acute respiratory distress syndrome: "
        "pathogenesis and treatment. Annu Rev Pathol 2011; 6: 147-163.\n"
        "3. Bellani G, Laffey JG, Pham T, et al. Epidemiology, patterns of care, "
        "and mortality for patients with ARDS. JAMA 2016; 315: 788-800. "
        "PMID: 26903338\n"
        "4. Thompson BT, Chambers RC, Liu KD. Acute respiratory distress "
        "syndrome. N Engl J Med 2017; 377: 562-572.\n"
    )
    signals = ee.analyze_page(page_text)
    assert signals.reference_like is True
    unit = (
        "1. Ware LB, Matthay MA. The acute respiratory distress syndrome. "
        "N Engl J Med 2000; 342: 1334-1349. doi:10.1056/NEJM200005043421801\n"
        "2. Matthay MA, Zemans RL. The acute respiratory distress syndrome: "
        "pathogenesis and treatment. Annu Rev Pathol 2011; 6: 147-163."
    )
    assert (
        _label(
            unit,
            section="References",
            section_path=["References"],
            page_signals=signals,
            page_number=10,
            page_count=20,
        )
        == "references"
    )
    # A unit on the same page that continues the list without the heading.
    continuation = (
        "3. Bellani G, Laffey JG, Pham T, et al. Epidemiology, patterns of care, "
        "and mortality for patients with ARDS. JAMA 2016; 315: 788-800.\n"
        "4. Thompson BT, Chambers RC, Liu KD. Acute respiratory distress "
        "syndrome. N Engl J Med 2017; 377: 562-572."
    )
    assert (
        _label(
            continuation,
            section="Post-PE care",
            page_signals=signals,
            page_number=10,
            page_count=20,
        )
        == "references"
    )


def test_esc_style_reference_entries_with_standalone_numbers() -> None:
    page_text = (
        "References\n"
        "1\n"
        "Mazzolai L, Aboyans V, Ageno W, et al. Diagnosis and management of "
        "acute deep vein thrombosis. Eur Heart J 2018; 39: 4208-4218.\n"
        "2\n"
        "Raskob GE, Angchaisuksiri P, Blanco AN, et al. Thrombosis: a major "
        "contributor to global disease burden. Arterioscler Thromb Vasc Biol "
        "2014; 34: 2363-2371.\n"
        "3\n"
        "Wendelboe AM, Raskob GE. Global burden of thrombosis: epidemiologic "
        "aspects. Circ Res 2016; 118: 1340-1347.\n"
        "4\n"
        "Keller K, Hobohm L, Ebner M, et al. Trends in thrombolytic treatment "
        "and outcomes of acute pulmonary embolism. Eur Heart J 2019; in press "
        "[https://doi.org/10.1093/eurheartj/ehz236].\n"
    )
    signals = ee.analyze_page(page_text)
    assert signals.reference_like is True
    unit = (
        "Eur Heart J 2019; in press [https://doi.org/10.1093/eurheartj/ehz236].\n"
        "2\n"
        "Raskob GE, Angchaisuksiri P, Blanco AN, et al. Thrombosis: a major "
        "contributor to global disease burden. Arterioscler Thromb Vasc Biol "
        "2014; 34: 2363-2371.\n"
        "3\n"
        "Wendelboe AM, Raskob GE. Global burden of thrombosis: epidemiologic "
        "aspects. Circ Res 2016; 118: 1340-1347."
    )
    assert (
        _label(unit, page_signals=signals, page_number=54, page_count=54)
        == "references"
    )


def test_acknowledgements_and_disclosures_are_non_evidence() -> None:
    page_text = (
        "Acknowledgements\n"
        "The authors thank Dr. Jane Smith for her assistance with data "
        "collection.\n"
        "Author Disclosures: J.D. received research support from Acme Pharma. "
        "M.S. served as a consultant for Beta Inc. and reports personal fees "
        "from Gamma.\n"
        "All other authors report no potential conflicts.\n"
    )
    signals = ee.analyze_page(page_text)
    unit = (
        "The authors thank Dr. Jane Smith for her assistance with data "
        "collection.\n"
        "Author Disclosures: J.D. received research support from Acme Pharma. "
        "M.S. served as a consultant for Beta Inc.\n"
        "All other authors report no potential conflicts."
    )
    assert (
        _label(
            unit,
            section="Acknowledgements",
            section_path=["Acknowledgements"],
            page_signals=signals,
            page_number=16,
            page_count=18,
        )
        == "acknowledgements"
    )


def test_author_and_affiliation_block_is_non_evidence() -> None:
    unit = (
        "John A. Smith, M.D., Ph.D.1, Maria B. Garcia, M.D.2, "
        "Wei Chen, M.B.B.S.3, and Peter D. Jones, M.D.4\n"
        "1 Department of Internal Medicine, University of Michigan, Ann Arbor, MI, USA\n"
        "2 Division of Pulmonary and Critical Care Medicine, Hospital Clinic, "
        "Barcelona, Spain\n"
        "3 Department of Critical Care Medicine, Peking Union Medical College "
        "Hospital, Beijing, China\n"
        "4 School of Medicine, University of Toronto, Toronto, Canada\n"
    )
    assert _label(unit) == "acknowledgements"


def test_abbreviations_list_is_non_evidence() -> None:
    page_text = (
        "Abbreviations\n"
        "AKI Acute kidney injury\n"
        "ARDS Acute respiratory distress syndrome\n"
        "CI Confidence interval\n"
        "CRRT Continuous renal replacement therapy\n"
        "ICU Intensive care unit\n"
        "RCT Randomized controlled trial\n"
    )
    signals = ee.analyze_page(page_text)
    unit = (
        "AKI Acute kidney injury\n"
        "ARDS Acute respiratory distress syndrome\n"
        "CI Confidence interval\n"
        "CRRT Continuous renal replacement therapy\n"
        "ICU Intensive care unit\n"
        "RCT Randomized controlled trial"
    )
    assert (
        _label(
            unit,
            section="Abbreviations",
            section_path=["Abbreviations"],
            page_signals=signals,
            page_number=10,
            page_count=40,
        )
        == "abbreviations"
    )


def test_cover_page_is_non_evidence() -> None:
    unit = (
        "Clinical Practice Guidelines for the Management of Sepsis and "
        "Septic Shock\n"
        "© 2026 Society of Critical Care Medicine\n"
        "All rights reserved.\n"
        "Correspondence: John Doe, Department of Medicine, Example Hospital\n"
    )
    assert (
        _label(
            unit,
            section="Title",
            page_number=1,
            page_count=57,
        )
        == "cover"
    )


def test_index_page_is_non_evidence() -> None:
    page_text = (
        "Index\n"
        "Sepsis, 12\n"
        "Shock, 33\n"
        "Ventilation, 78\n"
        "Antibiotics, 41\n"
        "Fluids, 55\n"
    )
    signals = ee.analyze_page(page_text)
    unit = "Sepsis, 12\nShock, 33\nVentilation, 78\nAntibiotics, 41\nFluids, 55"
    assert (
        _label(
            unit,
            section="Index",
            section_path=["Index"],
            page_signals=signals,
            page_number=499,
            page_count=499,
        )
        == "index"
    )


def test_recommendation_table_with_page_numbers_stays_eligible() -> None:
    table_text = (
        "Table 5. Recommendations for anticoagulation in venous thromboembolism\n"
        "We recommend anticoagulation for 3 months (Class I, Level A). Page 46\n"
        "We suggest a direct oral anticoagulant over vitamin K antagonist "
        "(Class IIa, Level B). 47\n"
    )
    # Tables are clinical evidence candidates even with page numbers or leaders.
    assert (
        _label(
            table_text,
            section="Recommendations",
            page_signals=ee.analyze_page("Contents\n" + table_text),
            page_number=46,
            page_count=54,
            is_table=True,
        )
        is None
    )
    # The same text without the table flag is still a recommendation, not a TOC.
    assert (
        _label(
            table_text,
            section="Recommendations",
            page_number=46,
            page_count=54,
        )
        is None
    )


def test_recommendation_paragraph_with_citations_stays_eligible() -> None:
    unit = (
        "We recommend anticoagulation for at least 3 months in patients with "
        "proximal deep vein thrombosis (Class I, Level A) [1, 2]. Patients "
        "should be reassessed at 3 to 6 months (page 46)."
    )
    assert _label(unit, section="Treatment", page_number=12, page_count=54) is None


def test_mixed_clinical_paragraph_with_committee_list_stays_eligible() -> None:
    unit = (
        "The potential benefits or synergies of\n"
        "combined or sequential treatments with\n"
        "interventions included in this guideline have\n"
        "not been explicitly studied, and therefore no\n"
        "recommendations have been made. Most\n"
        "recent studies of ventilatory interventions,\n"
        "however, have used low tidal volume ventilation in\n"
        "recognition of supportive clinical and\n"
        "experimental evidence. Novel analytical\n"
        "strategies and future randomized trials may\n"
        "provide additional insights into important\n"
        "questions of bundled or sequential\n"
        "interventions.\n"
        "Members of the committee are as follows:\n"
        "OGNJEN GAJIC, M.D., M.SC.\n"
        "DEAN HESS, R.R.T., PH.D.\n"
        "EILEEN RUBIN, J.D.\n"
        "LAURENT J. BROCHARD, M.D. (Co-Chair)\n"
        "EDDY FAN, M.D., PH.D. (Co-Chair)\n"
    )
    assert _label(unit, section="Conclusions", page_number=7, page_count=11) is None


def test_empty_text_is_eligible() -> None:
    assert _label("") is None
    assert _label("   \n  ") is None


def test_classify_units_uses_page_signals() -> None:
    pages = [
        {
            "page": 1,
            "text": (
                "Contents\n"
                "1. Introduction ........ 3\n"
                "2. Methods ........ 5\n"
                "3. Results ........ 9\n"
            ),
        },
        {
            "page": 2,
            "text": (
                "1. Introduction\n"
                "Sepsis is a life-threatening organ dysfunction caused by a "
                "dysregulated host response to infection.\n"
            ),
        },
    ]
    units = [
        {
            "page": 1,
            "text": "1. Introduction ........ 3\n2. Methods ........ 5",
            "section": "Contents",
            "sectionPath": ["Contents"],
            "unitType": "child",
        },
        {
            "page": 2,
            "text": (
                "Sepsis is a life-threatening organ dysfunction caused by a "
                "dysregulated host response to infection."
            ),
            "section": "1. Introduction",
            "sectionPath": ["1. Introduction"],
            "unitType": "child",
        },
    ]
    labels = ee.classify_units(units, pages)
    assert labels == ["toc", None]
