"""Synthetic Phase C1 tests: font-aware headings and section stack carry-over.

All fixtures are small synthetic pages with fake font metadata. No real
guideline text or patient data is used.
"""
from __future__ import annotations

from typing import Any

from app.core.config import Settings
from app.rag import chunker, pdf_repair, structure


def _styled_line(
    text: str,
    *,
    size: float,
    bold: bool = False,
    bbox: list[float] | None = None,
    font: str = "Fake",
) -> dict[str, Any]:
    return {
        "text": text,
        "bbox": bbox or [40, 0, 560, 20],
        "size": size,
        "bold": bold,
        "font": font,
    }


def _page(
    number: int,
    specs: list[tuple[str, float, bool, list[float]]],
    *,
    height: float = 792,
) -> dict[str, Any]:
    blocks = []
    texts = []
    for text, size, bold, bbox in specs:
        line = _styled_line(text, size=size, bold=bold, bbox=bbox)
        blocks.append({"bbox": bbox, "text": text, "lines": [line]})
        texts.append(text)
    return {
        "page": number,
        "text": "\n".join(texts),
        "blocks": blocks,
        "tables": [],
        "width": 612,
        "height": height,
    }


PAGES = [
    _page(
        1,
        [
            ("Diagnosis", 18, True, [40, 40, 500, 70]),
            (
                "In adults with suspected infection, obtain blood cultures "
                "before starting antibiotics.",
                10,
                False,
                [40, 80, 560, 100],
            ),
            ("1.1 Clinical assessment", 13, True, [40, 110, 500, 130]),
            (
                "History and examination should guide the initial assessment "
                "of severity.",
                10,
                False,
                [40, 140, 560, 160],
            ),
        ],
    ),
    _page(
        2,
        [
            (
                "Repeat lactate within two hours when the initial value is "
                "elevated.",
                10,
                False,
                [40, 40, 560, 60],
            ),
            ("Management", 18, True, [40, 90, 500, 120]),
            (
                "Early source control improves outcomes in complicated infection.",
                10,
                False,
                [40, 130, 560, 150],
            ),
        ],
    ),
    _page(
        3,
        [
            ("Antibiotics", 14, True, [40, 40, 500, 60]),
            (
                "We recommend empiric therapy within one hour of recognition.",
                10,
                False,
                [40, 70, 560, 90],
            ),
            ("2.1 Follow-up", 13, True, [40, 110, 500, 130]),
            (
                "Reassess the patient within 48 hours and adjust therapy to "
                "culture results.",
                10,
                False,
                [40, 140, 560, 160],
            ),
        ],
    ),
]

# Captured from the pre-C1 chunker with these pages and the same plan. With the
# flag off the output must stay byte-identical, including hashes and the
# absence of sectionPath.
GOLDEN_FLAG_OFF = [
    {
        "page": 1,
        "section": "Diagnosis",
        "text": (
            "Diagnosis\nIn adults with suspected infection, obtain blood cultures "
            "before starting antibiotics.\n1.1 Clinical assessment\nHistory and "
            "examination should guide the initial assessment of severity."
        ),
        "verbatim": True,
        "contentHash": "58c8ca3d801193b927548b3bad61d0f85c4930a2a3d68f3551b5fd2b3fd0fff0",
        "chunkerVersion": "2",
        "planStrategy": "page_bounded",
        "chunkIndex": 0,
    },
    {
        "page": 2,
        "section": None,
        "text": "Repeat lactate within two hours when the initial value is elevated.",
        "verbatim": True,
        "contentHash": "7aca9b6b09531f865ad620e00c9fc2dc8f6bc5f7643e5ba1b4f00e4e1a5834b9",
        "chunkerVersion": "2",
        "planStrategy": "page_bounded",
        "chunkIndex": 1,
    },
    {
        "page": 2,
        "section": "Management",
        "text": "Management\nEarly source control improves outcomes in complicated infection.",
        "verbatim": True,
        "contentHash": "750cdcc27646ddca8a89fb7595ab99b1e0d6e70eae72be40cc2cf4a398452948",
        "chunkerVersion": "2",
        "planStrategy": "page_bounded",
        "chunkIndex": 2,
    },
    {
        "page": 3,
        "section": "Antibiotics",
        "text": (
            "Antibiotics\nWe recommend empiric therapy within one hour of "
            "recognition.\n2.1 Follow-up\nReassess the patient within 48 hours "
            "and adjust therapy to culture results."
        ),
        "verbatim": True,
        "contentHash": "e4c6c670b3d036a68ecd29e8b7bceea67192d6b18789effd4477c819ab0f4e34",
        "chunkerVersion": "2",
        "planStrategy": "page_bounded",
        "chunkIndex": 3,
    },
]

PLAN_OFF = {
    "maxTokens": 400,
    "minTokens": 0,
    "preserveTables": False,
    "detectHeadings": True,
}
PLAN_ON = {**PLAN_OFF, "structureEnabled": True}


def test_structure_flag_defaults_off() -> None:
    assert Settings.model_fields["chunk_structure_enabled"].default is False


def test_body_font_size_is_character_weighted_mode() -> None:
    pages = [
        {
            "page": 1,
            "blocks": [
                {
                    "lines": [
                        _styled_line("A" * 100, size=10.0),
                        _styled_line("B" * 10, size=18.0),
                        _styled_line("C" * 30, size=10.0),
                    ]
                }
            ],
        }
    ]
    assert structure.body_font_size(pages) == 10.0
    assert structure.body_font_size(pages[0]) == 10.0
    assert structure.body_font_size([]) > 0


def test_heading_level_from_size_bold_numbering_and_all_caps() -> None:
    body = 10.0

    def _line(text: str, size: float = 10.0, bold: bool = False) -> dict[str, Any]:
        return _styled_line(text, size=size, bold=bold)

    assert structure.heading_level(_line("Diagnosis", 18.0, True), body) == 1
    assert structure.heading_level(_line("Clinical assessment", 13.0, True), body) == 2
    assert structure.heading_level(_line("Laboratory tests", 12.0), body) == 3
    assert structure.heading_level(_line("Diagnosis", 10.0, True), body) == 3

    assert structure.heading_level(_line("1. Introduction"), body) == 1
    assert structure.heading_level(_line("2.1 Clinical assessment"), body) == 2
    assert structure.heading_level(_line("3.2.4 Laboratory tests"), body) == 3
    assert structure.heading_level(_line("Recommendation 5"), body) == 3
    assert structure.heading_level(_line("Chapter 3"), body) == 1
    assert structure.heading_level(_line("SEPTIC SHOCK"), body) == 2


def test_heading_level_rejects_prose_long_lines_and_boilerplate() -> None:
    body = 10.0
    prose = (
        "In adults with suspected infection, obtain blood cultures before "
        "starting antibiotics."
    )
    assert structure.heading_level(_styled_line(prose, size=11.0), body) is None
    assert (
        structure.heading_level(
            _styled_line(
                "1. We recommend antibiotics for all adults.", size=10.0, bold=True
            ),
            body,
        )
        is None
    )
    long_numbered = _styled_line(
        "1. In adults with septic shock we recommend norepinephrine as the "
        "first-line vasopressor over dopamine and epinephrine.",
        size=10.0,
    )
    assert structure.heading_level(long_numbered, body) is None
    # Numbered body list items and numeric data lines are not headings.
    assert (
        structure.heading_level(
            _styled_line("1. The recommendations for the following", size=10.0), body
        )
        is None
    )
    assert (
        structure.heading_level(
            _styled_line("6.8 6 1.2 ml/kg PBW, compared with", size=10.0), body
        )
        is None
    )
    # All-caps author/degree lines are not headings.
    assert (
        structure.heading_level(
            _styled_line("EILEEN RUBIN, J.D.3", size=9.5), body
        )
        is None
    )
    assert (
        structure.heading_level(
            _styled_line("Synthetic Journal", size=18.0, bold=True),
            body,
            boilerplate=True,
        )
        is None
    )
    assert (
        structure.heading_level(
            _styled_line("© Synthetic Society 2026", size=18.0, bold=True), body
        )
        is None
    )


def test_section_stack_pops_deeper_levels() -> None:
    stack = structure.SectionStack()
    assert stack.path == []
    assert stack.leaf is None
    stack.push(1, "Diagnosis")
    stack.push(2, "Clinical assessment")
    stack.push(3, "Laboratory")
    assert stack.path == ["Diagnosis", "Clinical assessment", "Laboratory"]
    assert stack.leaf == "Laboratory"
    stack.push(2, "Imaging")
    assert stack.path == ["Diagnosis", "Imaging"]
    stack.push(1, "Management")
    assert stack.path == ["Management"]
    copied = stack.copy()
    copied.push(2, "Antibiotics")
    assert stack.path == ["Management"]
    assert copied.path == ["Management", "Antibiotics"]
    assert structure.SectionStack.coerce(["A", "B"]).path == ["A", "B"]


def test_flag_off_output_is_byte_identical_to_before() -> None:
    chunks = chunker.chunk_pages(PAGES, max_tokens=400, plan=PLAN_OFF)
    assert chunks == GOLDEN_FLAG_OFF
    assert all("sectionPath" not in chunk for chunk in chunks)
    explicit_off = chunker.chunk_pages(
        PAGES, max_tokens=400, plan={**PLAN_OFF, "structureEnabled": False}
    )
    assert explicit_off == GOLDEN_FLAG_OFF


def test_flag_on_carries_section_path_across_pages() -> None:
    chunks, final_stack = chunker.chunk_pages(
        PAGES, max_tokens=400, plan=PLAN_ON, return_stack=True
    )
    assert all(isinstance(chunk["sectionPath"], list) for chunk in chunks)
    assert all(chunk["verbatim"] for chunk in chunks)
    for chunk in chunks:
        page_text = PAGES[chunk["page"] - 1]["text"]
        assert chunker.is_verbatim(chunk["text"], page_text)

    page1 = [chunk for chunk in chunks if chunk["page"] == 1]
    assert page1[0]["section"] == "Diagnosis"
    assert page1[0]["sectionPath"] == ["Diagnosis"]
    assert page1[1]["section"] == "1.1 Clinical assessment"
    assert page1[1]["sectionPath"] == ["Diagnosis", "1.1 Clinical assessment"]

    # F3: page 2 starts with body text and no heading, so it inherits the
    # section leaf and full path from page 1 instead of resetting to None.
    page2 = [chunk for chunk in chunks if chunk["page"] == 2]
    assert page2[0]["section"] == "1.1 Clinical assessment"
    assert page2[0]["sectionPath"] == ["Diagnosis", "1.1 Clinical assessment"]
    assert page2[1]["section"] == "Management"
    assert page2[1]["sectionPath"] == ["Management"]

    page3 = [chunk for chunk in chunks if chunk["page"] == 3]
    assert page3[0]["section"] == "Antibiotics"
    assert page3[0]["sectionPath"] == ["Management", "Antibiotics"]
    assert page3[1]["section"] == "2.1 Follow-up"
    assert page3[1]["sectionPath"] == ["Management", "2.1 Follow-up"]
    assert final_stack.path == ["Management", "2.1 Follow-up"]


def test_split_page_accepts_initial_stack_and_returns_final_stack() -> None:
    initial = structure.SectionStack()
    initial.push(1, "Diagnosis")
    initial.push(2, "Clinical assessment")
    chunks, final_stack = chunker.split_page(
        "Body text without a heading.\nMore body text.",
        max_tokens=400,
        min_tokens=0,
        structure_enabled=True,
        line_styles=[None, None],
        has_font_data=False,
        body_size=10.0,
        section_stack=initial,
        return_stack=True,
    )
    assert chunks
    assert chunks[0]["section"] == "Clinical assessment"
    assert chunks[0]["sectionPath"] == ["Diagnosis", "Clinical assessment"]
    assert final_stack.path == ["Diagnosis", "Clinical assessment"]


def test_running_header_never_becomes_a_heading_or_section() -> None:
    journal = "Synthetic Journal of Testing"
    body1 = (
        "In adults with synthetic condition alpha, we recommend synthetic "
        "intervention beta for at least three days."
    )
    body2 = "Repeat the synthetic assessment after two hours of observation."
    body3 = "Continue synthetic supportive care while monitoring response."
    pages = [
        _page(
            1,
            [
                (journal, 18, True, [0, 10, 600, 30]),
                ("Diagnosis", 16, True, [0, 50, 600, 80]),
                (body1, 10, False, [0, 90, 600, 130]),
            ],
        ),
        _page(
            2,
            [
                (journal, 18, True, [0, 10, 600, 30]),
                (body2, 10, False, [0, 50, 600, 90]),
            ],
        ),
        _page(
            3,
            [
                (journal, 18, True, [0, 10, 600, 30]),
                (body3, 10, False, [0, 50, 600, 90]),
            ],
        ),
    ]
    plan = {
        **PLAN_ON,
        "boilerplateBandRatio": 0.12,
        "boilerplateMinPages": 3,
        "boilerplatePageRatio": 0.30,
    }
    chunks, final_stack = chunker.chunk_pages(
        pages, max_tokens=400, plan=plan, return_stack=True
    )
    assert chunks
    for chunk in chunks:
        assert chunk["section"] != journal
        assert journal not in chunk["sectionPath"]
    page2 = [chunk for chunk in chunks if chunk["page"] == 2]
    assert page2[0]["section"] == "Diagnosis"
    assert page2[0]["sectionPath"] == ["Diagnosis"]
    assert final_stack.path == ["Diagnosis"]


def test_no_font_data_falls_back_to_old_text_heuristic_with_paths() -> None:
    pages = [
        {
            "page": 1,
            "text": "Diagnosis\nBody text without font metadata.",
        }
    ]
    chunks = chunker.chunk_pages(pages, max_tokens=400, plan=PLAN_ON)
    assert chunks
    assert chunks[0]["section"] == "Diagnosis"
    assert chunks[0]["sectionPath"] == ["Diagnosis"]
    assert chunks[0]["verbatim"] is True


def test_table_chunk_gets_section_path_when_structure_enabled() -> None:
    page = {
        "page": 1,
        "text": (
            "Diagnosis\n"
            "Body paragraph.\n"
            "Table 1. Synthetic\n"
            "Header A | Header B\n"
            "Row 1 | Value 1"
        ),
        "blocks": [
            {
                "bbox": [0, 0, 500, 30],
                "text": "Diagnosis",
                "lines": [_styled_line("Diagnosis", size=18, bold=True)],
            },
            {
                "bbox": [0, 35, 500, 55],
                "text": "Body paragraph.",
                "lines": [_styled_line("Body paragraph.", size=10)],
            },
            {
                "bbox": [0, 80, 500, 180],
                "text": "Header A\nHeader B\nRow 1\nValue 1",
                "lines": [
                    _styled_line("Header A", size=10),
                    _styled_line("Header B", size=10),
                    _styled_line("Row 1", size=10),
                    _styled_line("Value 1", size=10),
                ],
            },
        ],
        "tables": [
            {
                "bbox": [0, 80, 500, 180],
                "rows": [["Header A", "Header B"], ["Row 1", "Value 1"]],
                "rowCount": 2,
                "colCount": 2,
            }
        ],
    }
    chunks = chunker.chunk_pages(
        [page],
        max_tokens=400,
        plan={**PLAN_ON, "preserveTables": True},
    )
    tables = [chunk for chunk in chunks if chunk.get("table")]
    assert len(tables) == 1
    assert tables[0]["section"] == "Diagnosis"
    assert tables[0]["sectionPath"] == ["Diagnosis"]


class _Rect:
    width = 612.0
    height = 792.0


class _FakePage:
    rect = _Rect()

    def __init__(self, blocks: list[dict[str, Any]]) -> None:
        self._blocks = blocks

    def get_text(self, _kind: str) -> dict[str, Any]:
        return {"blocks": self._blocks}


def _text_block(
    text: str, bbox: list[float], *, size: float, bold: bool = False
) -> dict[str, Any]:
    return {
        "type": 0,
        "bbox": bbox,
        "lines": [
            {
                "bbox": bbox,
                "spans": [
                    {
                        "font": "Fake-Bold" if bold else "Fake",
                        "text": text,
                        "size": size,
                        "flags": 16 if bold else 0,
                    }
                ],
            }
        ],
    }


def test_two_column_page_keeps_line_metadata_and_headings() -> None:
    raw_blocks = [
        _text_block("Diagnosis", [40, 40, 260, 70], size=18, bold=True),
        _text_block("Left column body text.", [40, 80, 260, 100], size=10),
        _text_block("Management", [352, 40, 572, 70], size=18, bold=True),
        _text_block("Right column body text.", [352, 80, 572, 100], size=10),
    ]
    text, blocks = pdf_repair.page_content(_FakePage(raw_blocks))
    assert text == (
        "Diagnosis\nLeft column body text.\n"
        "Management\nRight column body text."
    )
    assert [block["text"] for block in blocks] == [
        "Diagnosis",
        "Left column body text.",
        "Management",
        "Right column body text.",
    ]
    assert all(len(block["lines"]) == 1 for block in blocks)
    assert blocks[0]["lines"][0]["size"] == 18.0
    assert blocks[0]["lines"][0]["bold"] is True
    assert blocks[1]["lines"][0]["bold"] is False

    page = {
        "page": 1,
        "text": text,
        "blocks": blocks,
        "tables": [],
        "width": 612,
        "height": 792,
    }
    chunks = chunker.chunk_pages([page], max_tokens=400, plan=PLAN_ON)
    assert [chunk["section"] for chunk in chunks] == ["Diagnosis", "Management"]
    assert chunks[0]["sectionPath"] == ["Diagnosis"]
    assert chunks[1]["sectionPath"] == ["Management"]


def test_page_content_adds_line_metadata_additively() -> None:
    raw_blocks = [
        {
            "type": 0,
            "bbox": [10, 20, 500, 100],
            "lines": [
                {
                    "bbox": [10, 20, 500, 50],
                    "spans": [
                        {
                            "font": "ABCDEF+Fake",
                            "text": "Septic ",
                            "size": 10.0,
                            "flags": 0,
                        },
                        {
                            "font": "ABCDEF+Fake-Bold",
                            "text": "Shock",
                            "size": 14.0,
                            "flags": 0,
                        },
                    ],
                },
                {
                    "bbox": [10, 55, 500, 75],
                    "spans": [
                        {
                            "font": "ABCDEF+Fake",
                            "text": "Body text.",
                            "size": 10.0,
                            "flags": 0,
                        }
                    ],
                },
                {
                    "bbox": [10, 80, 500, 98],
                    "spans": [
                        {
                            "font": "Fake",
                            "text": "Flagged bold",
                            "size": 10.0,
                            "flags": 16,
                        }
                    ],
                },
            ],
        }
    ]
    text, blocks = pdf_repair.page_content(_FakePage(raw_blocks))
    assert text == "Septic Shock\nBody text.\nFlagged bold"
    assert blocks[0]["bbox"] == [10.0, 20.0, 500.0, 100.0]
    assert blocks[0]["text"] == text
    lines = blocks[0]["lines"]
    assert len(lines) == 3
    assert lines[0] == {
        "text": "Septic Shock",
        "bbox": [10.0, 20.0, 500.0, 50.0],
        "size": 14.0,
        "bold": True,
        "font": "ABCDEF+Fake",
    }
    assert lines[1]["text"] == "Body text."
    assert lines[1]["size"] == 10.0
    assert lines[1]["bold"] is False
    assert lines[1]["font"] == "ABCDEF+Fake"
    assert lines[2]["bold"] is True
    assert lines[2]["size"] == 10.0
