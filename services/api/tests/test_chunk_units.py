"""Synthetic Phase C2 tests for structure-first chunker units (chunker v3).

Every fixture is a small synthetic guideline page with fake font metadata.
No real guideline text or patient data is used.
"""
from __future__ import annotations

from typing import Any

from app.rag import chunk_units, chunker, rec_adapters, structure

VALID_REASONS = {"heading", "recommendation", "size", "table", "paragraph", "merge"}
FLAG_KEYS = {"figureAdjacent", "headingFontDisagreement", "gradeMissing", "overLimit"}

IDSA_TEXT = (
    "Diagnostic Evaluation\n"
    "1.\n"
    "Routine history, physical examination, and laboratory studies will "
    "identify most patients with suspected infection (A-II).\n"
    "2.\n"
    "In adult patients not undergoing immediate laparotomy, computed "
    "tomography is the imaging modality of choice (B-II).\n"
    "3. Blood cultures should be obtained before antibiotics are started (C-III).\n"
)

KDIGO_LINES = [
    "Recommendation 2.1.2: We recommend using externally validated clinical "
    "risk models to identify adults at risk (1C).",
    "Recommendation 2.1.3: We suggest using serum cystatin C when creatinine "
    "is less accurate (2B).",
    "Practice Point 1.1.2: A baseline serum creatinine value should be "
    "ascertained for all patients with suspected AKI.",
]

SSC_LINES = [
    "1. For hospitals and health systems, we \u201crecommend\u201d using a "
    "performance improvement program (strong recommendation, moderate "
    "certainty evidence for screening) (strong recommendation, very low "
    "certainty evidence for standard operating procedures).",
    "2. We recommend norepinephrine as the first-line vasopressor "
    "(strong recommendation, high certainty evidence).",
    "3. We suggest noninvasive sampling rather than invasive sampling "
    "(weak recommendation, low-quality evidence).",
]

ESC_LINES = [
    "Anticoagulation is recommended for patients with high-risk pulmonary "
    "embolism (Class I, Level A).",
    "Thrombolysis may be considered in haemodynamically unstable patients "
    "(Class IIa, Level B).",
    "Routine vena cava filters are not recommended (Class III, Level B).",
]

GENERIC_TEXT = (
    "General Care\n"
    "We recommend early administration of antibiotics in suspected sepsis. "
    "Patients should be reassessed within one hour. "
    "The appendix lists the search strategy. "
    "We suggest using lactate to guide resuscitation. "
    "Renal replacement therapy is not recommended for every patient."
)


def _words(text: str) -> int:
    """Deterministic fake tokenizer: one token per whitespace word."""
    return max(1, len(text.split()))


def _plain(number: int, text: str, **extra: Any) -> dict[str, Any]:
    return {"page": number, "text": text, **extra}


def _styled_page(
    number: int,
    specs: list[tuple[str, float, bool, list[float]]],
    *,
    figures: dict[str, Any] | None = None,
) -> dict[str, Any]:
    blocks: list[dict[str, Any]] = []
    texts: list[str] = []
    for text, size, bold, bbox in specs:
        line = {"text": text, "bbox": bbox, "size": size, "bold": bold, "font": "Fake"}
        blocks.append({"bbox": bbox, "text": text, "lines": [line]})
        texts.append(text)
    page: dict[str, Any] = {
        "page": number,
        "text": "\n".join(texts),
        "blocks": blocks,
        "tables": [],
        "width": 612,
        "height": 792,
    }
    if figures is not None:
        page["figures"] = figures
    return page


def _body_page(
    number: int,
    heading: str,
    lines: list[str],
    *,
    figures: dict[str, Any] | None = None,
) -> dict[str, Any]:
    specs: list[tuple[str, float, bool, list[float]]] = [
        (heading, 16, True, [40, 40, 500, 70])
    ]
    y = 80.0
    for line in lines:
        specs.append((line, 10, False, [40, y, 560, y + 20]))
        y += 40.0
    return _styled_page(number, specs, figures=figures)


def _stream(pages: list[dict[str, Any]]) -> str:
    return "".join(str(page["text"]) + "\n" for page in pages)


def _by_type(units: list[dict[str, Any]], unit_type: str) -> list[dict[str, Any]]:
    return [unit for unit in units if unit["unitType"] == unit_type]


def test_idsa_fixture_emits_numbered_rec_units_with_grades() -> None:
    pages = [_plain(1, IDSA_TEXT)]
    units = chunk_units.build_units(
        pages, plan={"chunkerStrategy": "structure_v3"}, count_tokens=_words
    )
    recs = _by_type(units, "rec")
    assert [rec["recommendation"] for rec in recs] == [1, 2, 3]
    assert [rec["grade"] for rec in recs] == ["A-II", "B-II", "C-III"]
    assert {rec["gradeSystem"] for rec in recs} == {"idsa"}
    assert all(rec["boundaryReason"] == "recommendation" for rec in recs)
    assert all(rec["sectionPath"] == ["Diagnostic Evaluation"] for rec in recs)
    assert all(rec["flags"]["gradeMissing"] is False for rec in recs)
    # No font metadata on plain pages: the disagreement flag needs a font
    # signal, so it stays False.
    assert all(rec["flags"]["headingFontDisagreement"] is False for rec in recs)
    parents = _by_type(units, "parent")
    assert len(parents) == 1
    assert parents[0]["text"].startswith("Diagnostic Evaluation")
    assert all(rec["parentKey"] == parents[0]["parentKey"] for rec in recs)
    assert all(rec["verbatim"] for rec in units)


def test_kdigo_fixture_marks_practice_point_grade_missing() -> None:
    page = _body_page(1, "Chapter 2.1 Risk Assessment", KDIGO_LINES)
    units = chunk_units.build_units(
        [page], plan={"chunkerStrategy": "structure_v3"}, count_tokens=_words
    )
    recs = _by_type(units, "rec")
    assert [rec["recommendation"] for rec in recs] == ["2.1.2", "2.1.3", "1.1.2"]
    assert [rec["grade"] for rec in recs] == ["1C", "2B", ""]
    assert [rec["strength"] for rec in recs] == ["1", "2", ""]
    assert [rec["evidenceQuality"] for rec in recs] == ["C", "B", ""]
    assert {rec["gradeSystem"] for rec in recs} == {"kdigo"}
    assert [rec["flags"]["gradeMissing"] for rec in recs] == [False, False, True]
    assert all(rec["sectionPath"] == ["Chapter 2.1 Risk Assessment"] for rec in recs)
    assert all(rec["flags"]["headingFontDisagreement"] is False for rec in recs)
    assert all(rec["bboxes"] for rec in recs)


def test_ssc_fixture_uses_ssc_adapter_strength_and_certainty() -> None:
    page = _body_page(1, "Hemodynamics", SSC_LINES)
    units = chunk_units.build_units(
        [page], plan={"chunkerStrategy": "structure_v3"}, count_tokens=_words
    )
    recs = _by_type(units, "rec")
    assert [rec["recommendation"] for rec in recs] == [1, 2, 3]
    assert [rec["strength"] for rec in recs] == ["strong", "strong", "weak"]
    assert [rec["evidenceQuality"] for rec in recs] == ["moderate", "high", "low"]
    assert {rec["gradeSystem"] for rec in recs} == {"ssc"}
    assert all(rec["flags"]["gradeMissing"] is False for rec in recs)
    assert recs[0]["text"].startswith("1. For hospitals")


def test_esc_fixture_uses_class_and_level() -> None:
    page = _body_page(1, "Anticoagulation", ESC_LINES)
    units = chunk_units.build_units(
        [page], plan={"chunkerStrategy": "structure_v3"}, count_tokens=_words
    )
    recs = _by_type(units, "rec")
    assert [rec["grade"] for rec in recs] == [
        "Class I, Level A",
        "Class IIa, Level B",
        "Class III, Level B",
    ]
    assert [rec["strength"] for rec in recs] == ["Class I", "Class IIa", "Class III"]
    assert [rec["evidenceQuality"] for rec in recs] == ["Level A", "Level B", "Level B"]
    assert {rec["gradeSystem"] for rec in recs} == {"esc"}


def test_generic_fixture_detects_ungraded_recommendations_and_child() -> None:
    units = chunk_units.build_units(
        [_plain(1, GENERIC_TEXT)],
        plan={"chunkerStrategy": "structure_v3"},
        count_tokens=_words,
    )
    recs = _by_type(units, "rec")
    assert len(recs) == 4
    assert {rec["gradeSystem"] for rec in recs} == {"generic"}
    assert all(rec["grade"] == "" for rec in recs)
    assert all(rec["flags"]["gradeMissing"] is True for rec in recs)
    children = _by_type(units, "child")
    assert [child["text"] for child in children] == [
        "The appendix lists the search strategy."
    ]
    assert children[0]["boundaryReason"] == "paragraph"
    assert children[0]["flags"]["gradeMissing"] is False


def test_rec_spanning_two_pages_has_page_range_and_verbatim_text() -> None:
    pages = [
        _plain(
            1,
            "Septic Shock\n"
            "1. For hospitals and health systems, we recommend using a performance "
            "improvement program (strong recommendation, moderate certainty "
            "evidence).\n"
            "2. In adults with septic shock, we recommend",
        ),
        _plain(
            2,
            "norepinephrine as the first-line vasopressor (strong recommendation, "
            "high certainty evidence).\n"
            "3. We suggest noninvasive sampling rather than invasive sampling "
            "(weak recommendation, low-quality evidence).",
        ),
    ]
    units = chunk_units.build_units(
        pages, plan={"chunkerStrategy": "structure_v3"}, count_tokens=_words
    )
    recs = _by_type(units, "rec")
    assert len(recs) == 3
    spanning = recs[1]
    assert spanning["recommendation"] == 2
    assert spanning["pageStart"] == 1
    assert spanning["pageEnd"] == 2
    assert spanning["page"] == 1
    assert "we recommend\nnorepinephrine" in spanning["text"]
    assert spanning["grade"] == "strong recommendation, high certainty evidence"
    assert spanning["verbatim"] is True
    assert spanning["text"] in _stream(pages)
    parent = _by_type(units, "parent")[0]
    assert (parent["pageStart"], parent["pageEnd"]) == (1, 2)
    assert spanning["text"] in parent["text"]
    assert recs[2]["pageStart"] == 2
    assert recs[2]["pageEnd"] == 2


def test_table_inside_section_keeps_header_rows_and_parent() -> None:
    heading = "Initial Resuscitation"
    body = "Fluids should be given early."
    table_bbox = [40, 200, 560, 300]
    page = {
        "page": 1,
        "text": (
            f"{heading}\n{body}\nIntervention | Dose\n"
            "Norepinephrine | 0.1 mcg/kg/min\nVasopressin | 0.03 U/min"
        ),
        "blocks": [
            {
                "bbox": [40, 40, 500, 70],
                "text": heading,
                "lines": [
                    {
                        "text": heading,
                        "bbox": [40, 40, 500, 70],
                        "size": 16,
                        "bold": True,
                    }
                ],
            },
            {
                "bbox": [40, 80, 560, 100],
                "text": body,
                "lines": [
                    {
                        "text": body,
                        "bbox": [40, 80, 560, 100],
                        "size": 10,
                        "bold": False,
                    }
                ],
            },
            {
                "bbox": table_bbox,
                "text": "Intervention\nDose\nNorepinephrine\n0.1 mcg/kg/min\n"
                "Vasopressin\n0.03 U/min",
                "lines": [],
            },
        ],
        "tables": [
            {
                "bbox": table_bbox,
                "rows": [
                    ["Intervention", "Dose"],
                    ["Norepinephrine", "0.1 mcg/kg/min"],
                    ["Vasopressin", "0.03 U/min"],
                ],
                "rowCount": 3,
                "colCount": 2,
            }
        ],
        "width": 612,
        "height": 792,
    }
    units = chunk_units.build_units(
        [page],
        plan={"chunkerStrategy": "structure_v3", "preserveTables": True},
        count_tokens=_words,
    )
    tables = _by_type(units, "table")
    assert len(tables) == 1
    table = tables[0]
    assert table["text"] == (
        "Table (page 1)\nIntervention | Dose\n"
        "Norepinephrine | 0.1 mcg/kg/min\nVasopressin | 0.03 U/min"
    )
    assert table["boundaryReason"] == "table"
    assert table["textSource"] == "table_cells"
    assert table["table"] is True
    assert table["tableBBox"] == [float(value) for value in table_bbox]
    assert table["bboxes"] == [[float(value) for value in table_bbox]]
    assert table["sectionPath"] == [heading]
    assert table["section"] == heading
    assert (table["pageStart"], table["pageEnd"]) == (1, 1)
    assert table["verbatim"] is True
    assert table["flags"]["overLimit"] is False
    parents = {unit["parentKey"]: unit for unit in _by_type(units, "parent")}
    assert table["parentKey"] in parents
    parent = parents[table["parentKey"]]
    assert parent["text"] == f"{heading}\n{body}"
    assert "Norepinephrine" not in parent["text"]
    # The normal-text block inside the section is a unit under the same parent.
    others = [unit for unit in units if unit["unitType"] in {"rec", "child"}]
    assert others and all(unit["sectionPath"] == [heading] for unit in others)


def test_no_embeddable_unit_exceeds_embedder_limit_with_fake_tokenizer() -> None:
    body = " ".join(
        f"Observation sentence number {i} describes careful bedside monitoring "
        "in detail."
        for i in range(1, 31)
    )
    pages = [_plain(1, f"Monitoring\n{body}")]
    document = {
        "title": "Synthetic ICU Guideline",
        "society": "TEST",
        "year": 2026,
        "fileName": "synthetic.pdf",
    }
    limit = 100
    units = chunk_units.build_units(
        pages,
        plan={
            "chunkerStrategy": "structure_v3",
            "targetTokens": 30,
            "childMinTokens": 0,
            "childMaxTokens": 45,
            "parentMaxTokens": 120,
            "overlapSentences": 1,
        },
        document=document,
        count_tokens=_words,
        embedder_limit=limit,
    )
    embeddable = [unit for unit in units if unit["unitType"] != "parent"]
    assert len(embeddable) >= 3
    for unit in embeddable:
        header = chunker.context_header(document, unit)
        payload = chunker.embedding_input({**unit, "contextHeader": header})
        assert _words(payload) <= limit
        assert unit["flags"]["overLimit"] is False
    assert all(unit["flags"]["overLimit"] is False for unit in units)
    parents = _by_type(units, "parent")
    assert len(parents) >= 2
    assert all(_words(parent["text"]) <= 120 for parent in parents)


def test_long_rec_is_split_at_word_boundaries_under_the_limit() -> None:
    long_rec = (
        "We recommend "
        + " ".join(f"step{i} should be performed carefully" for i in range(1, 12))
        + "."
    )
    text = (
        f"Protocol\n{long_rec} We suggest reassessment within one hour. "
        "Patients should be monitored closely. "
        "Renal therapy is not recommended routinely."
    )
    limit = 50
    units = chunk_units.build_units(
        [_plain(1, text)],
        plan={
            "chunkerStrategy": "structure_v3",
            "recMaxTokens": 20,
            "targetTokens": 20,
            "childMaxTokens": 25,
            "headerBudgetTokens": 10,
        },
        count_tokens=_words,
        embedder_limit=limit,
    )
    recs = _by_type(units, "rec")
    long_pieces = [rec for rec in recs if rec.get("recommendationPart")]
    assert [piece["recommendationPart"] for piece in long_pieces] == [1, 2, 3]
    assert long_pieces[0]["boundaryReason"] == "recommendation"
    assert all(piece["boundaryReason"] == "size" for piece in long_pieces[1:])
    for piece in long_pieces:
        assert _words(piece["text"]) <= limit - 10
        assert piece["flags"]["overLimit"] is False
        assert piece["verbatim"] is True
    # Pieces are contiguous verbatim windows of the original statement.
    joined = " ".join(piece["text"] for piece in long_pieces)
    assert joined in text


def test_overlap_is_one_verbatim_sentence_only_on_children() -> None:
    sentences = [
        f"Sentence number {i} reports a monitoring observation." for i in range(1, 10)
    ]
    pages = [_plain(1, "Monitoring\n" + " ".join(sentences))]
    units = chunk_units.build_units(
        pages,
        plan={
            "chunkerStrategy": "structure_v3",
            "targetTokens": 16,
            "childMinTokens": 0,
            "childMaxTokens": 30,
            "recMaxTokens": 40,
            "headerBudgetTokens": 10,
            "overlapSentences": 1,
        },
        count_tokens=_words,
        embedder_limit=60,
    )
    children = _by_type(units, "child")
    assert len(children) >= 3
    overlapped = [child for child in children if child.get("overlap")]
    assert overlapped
    for index, child in enumerate(children):
        if index == 0:
            assert "overlap" not in child
            continue
        previous = children[index - 1]
        previous_sentences = rec_adapters.sentence_spans(previous["text"])
        last_start, last_end = previous_sentences[-1]
        last_sentence = previous["text"][last_start:last_end]
        if child.get("overlap"):
            assert child["text"].startswith(last_sentence)
            assert child["text"].count(last_sentence) == 1
            assert child["verbatim"] is True
    assert all("overlap" not in rec for rec in _by_type(units, "rec"))
    assert all(
        "overlap" not in table for table in _by_type(units, "table")
    )


def test_every_content_unit_carries_required_fields_and_parent_pointer() -> None:
    page = _body_page(1, "Septic Shock", SSC_LINES)
    units = chunk_units.build_units(
        [page], plan={"chunkerStrategy": "structure_v3"}, count_tokens=_words
    )
    parents = {unit["parentKey"]: unit for unit in _by_type(units, "parent")}
    assert parents
    assert [unit["chunkIndex"] for unit in units] == list(range(len(units)))
    for unit in units:
        assert unit["chunkerVersion"] == "3"
        assert unit["boundaryReason"] in VALID_REASONS
        assert set(unit["flags"]) == FLAG_KEYS
        assert isinstance(unit["sectionPath"], list)
        assert isinstance(unit["pageStart"], int)
        assert isinstance(unit["pageEnd"], int)
        assert unit["pageStart"] <= unit["pageEnd"]
        assert isinstance(unit["bboxes"], list)
        assert unit["parentKey"] in parents
        if unit["unitType"] == "parent":
            assert unit["parentId"] is None
            assert unit["bboxes"] == []
            assert unit["flags"]["overLimit"] is False
        else:
            assert unit["unitType"] in {"rec", "child", "table"}
            assert unit["parentId"] == unit["parentKey"]
            parent = parents[unit["parentKey"]]
            if unit["unitType"] in {"rec", "child"}:
                assert unit["text"] in parent["text"]
                assert unit["verbatim"] is True
                assert unit["text"] in _stream([page])


def test_duplicate_text_is_kept_once_and_records_also_on_pages() -> None:
    paragraph = (
        "Reassess the patient within 48 hours and adjust therapy to culture results."
    )
    pages = [
        _plain(1, f"Follow-up\n{paragraph}"),
        _plain(2, f"Follow-up\n{paragraph}"),
    ]
    units = chunk_units.build_units(
        pages, plan={"chunkerStrategy": "structure_v3"}, count_tokens=_words
    )
    children = _by_type(units, "child")
    assert len(children) == 1
    assert children[0]["page"] == 1
    assert children[0]["alsoOnPages"] == [2]


def test_flags_figure_adjacent_and_excluded_pages() -> None:
    page = _body_page(
        1,
        "Resuscitation",
        ["Patients should be reassessed within one hour."],
        figures={"largeImage": True, "imageAreaRatio": 0.2},
    )
    caption_page = _plain(
        2,
        "Algorithms\nAlgorithm 1. Sepsis bundle overview\n"
        "We recommend early antibiotics for suspected sepsis.",
    )
    units = chunk_units.build_units(
        [page, caption_page],
        plan={"chunkerStrategy": "structure_v3"},
        count_tokens=_words,
    )
    page_one = [unit for unit in units if unit["pageStart"] == 1]
    assert page_one and all(unit["flags"]["figureAdjacent"] for unit in page_one)
    caption_units = [unit for unit in units if unit["pageStart"] == 2]
    assert caption_units and all(
        unit["flags"]["figureAdjacent"] for unit in caption_units
    )
    excluded = chunk_units.build_units(
        [page, caption_page],
        plan={"chunkerStrategy": "structure_v3", "excludePages": [2]},
        count_tokens=_words,
    )
    assert all(unit["pageEnd"] < 2 for unit in excluded)


def test_two_chunker_versions_coexist_behind_strategy_flag() -> None:
    pages = [_plain(1, IDSA_TEXT)]
    default_chunks = chunker.chunk_pages(pages, max_tokens=400)
    explicit_v2 = chunker.chunk_pages(
        pages,
        max_tokens=400,
        plan={"chunkerStrategy": "page_bounded_v2"},
    )
    assert default_chunks == explicit_v2
    assert all(chunk["chunkerVersion"] == "2" for chunk in default_chunks)
    assert all("unitType" not in chunk for chunk in default_chunks)

    v3_units = chunker.chunk_pages(
        pages,
        max_tokens=400,
        plan={"chunkerStrategy": "structure_v3"},
        count_tokens=_words,
        embedder_limit=350,
    )
    assert v3_units
    assert all(unit["chunkerVersion"] == "3" for unit in v3_units)
    assert all("unitType" in unit for unit in v3_units)
    assert {unit["unitType"] for unit in v3_units} >= {"parent", "rec"}

    units_with_stack, stack = chunker.chunk_pages(
        pages,
        plan={"chunkerStrategy": "structure_v3"},
        count_tokens=_words,
        return_stack=True,
    )
    assert units_with_stack[0]["unitType"] == "parent"
    assert stack.leaf == "Diagnostic Evaluation"
    assert chunker.CHUNKER_VERSION == "2"
    assert chunker.CHUNKER_VERSION_V3 == "3"
    assert chunk_units.CHUNKER_VERSION_V3 == "3"


def test_numbering_font_disagreement_helper() -> None:
    assert structure.numbering_font_disagreement(
        {"text": "3.1 Fluid Management", "size": 10, "bold": False}, 10
    ) is True
    assert structure.numbering_font_disagreement(
        {"text": "2.1 Risk Assessment", "size": 16, "bold": True}, 10
    ) is True
    assert structure.numbering_font_disagreement(
        {"text": "1.2.3 Target Population", "size": 12, "bold": True}, 10
    ) is False
    assert structure.numbering_font_disagreement(
        {"text": "Background", "size": 16, "bold": True}, 10
    ) is False
    assert structure.numbering_font_disagreement(
        {"text": "1. Introduction", "size": 0, "bold": False}, 10
    ) is False


def test_numbered_heading_at_body_size_sets_disagreement_flag() -> None:
    page = _styled_page(
        1,
        [
            ("3.1 Fluid Management", 10, False, [40, 40, 500, 60]),
            ("We recommend balanced crystalloids for initial resuscitation.", 10, False, [40, 80, 560, 100]),
        ],
    )
    units = chunk_units.build_units(
        [page], plan={"chunkerStrategy": "structure_v3"}, count_tokens=_words
    )
    embeddable = [unit for unit in units if unit["unitType"] != "parent"]
    assert embeddable
    assert all(unit["flags"]["headingFontDisagreement"] is True for unit in embeddable)
    assert all(unit["sectionPath"] == ["3.1 Fluid Management"] for unit in embeddable)
