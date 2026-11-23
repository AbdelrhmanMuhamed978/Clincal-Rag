from app.rag import chunker


def test_chunks_are_verbatim_and_page_bound():
    pages = [
        {
            "page": 1,
            "text": "Hemodynamics\nIn adults with septic shock, we recommend norepinephrine.\n"
            "We suggest a MAP target of 65 mmHg.",
        },
        {
            "page": 2,
            "text": "Antimicrobials\nWe recommend empirical antibiotics within one hour.",
        },
    ]
    chunks = chunker.chunk_pages(pages, max_tokens=100)
    assert chunks
    assert all(chunk["verbatim"] for chunk in chunks)
    assert {chunk["page"] for chunk in chunks} == {1, 2}
    assert any(chunk["section"] == "Hemodynamics" for chunk in chunks)
    assert all(chunk["text"] in pages[chunk["page"] - 1]["text"] for chunk in chunks)


def test_max_tokens_splits_long_text():
    text = " ".join(f"Sentence number {i} in a long guideline paragraph." for i in range(80))
    chunks = chunker.split_page(f"Section\n{text}", max_tokens=60)
    assert len(chunks) > 1
    assert all(chunk["section"] == "Section" for chunk in chunks)


def test_no_cross_page_merge():
    pages = [
        {"page": 1, "text": "A" * 10 + " first page sentence."},
        {"page": 2, "text": "A" * 10 + " second page sentence."},
    ]
    chunks = chunker.chunk_pages(pages, max_tokens=100)
    for chunk in chunks:
        page_text = pages[chunk["page"] - 1]["text"]
        assert chunker.is_verbatim(chunk["text"], page_text)


def test_heading_is_attached_to_content_not_emitted_alone():
    pages = [
        {
            "page": 1,
            "text": "Septic Shock\n"
            "In adults with septic shock, we recommend norepinephrine as the first-line\n"
            "vasopressor over dopamine. We recommend a target mean arterial pressure of 65 mmHg.",
        }
    ]
    chunks = chunker.chunk_pages(pages, max_tokens=400)
    assert len(chunks) == 1
    assert chunks[0]["section"] == "Septic Shock"
    assert "In adults" in chunks[0]["text"]
    assert chunks[0]["text"] != "Septic Shock"


def test_plan_merges_heading_only_chunks_and_excludes_pages():
    pages = [
        {
            "page": 1,
            "text": "Contact\nWorld Health Organization\n"
            "1. Recommendations\nCD4 testing is recommended as the preferred method "
            "to identify advanced HIV disease in people living with HIV.",
        },
        {
            "page": 2,
            "text": "References\nA reference list that should be excluded.",
        },
    ]
    chunks = chunker.chunk_pages(
        pages,
        max_tokens=200,
        plan={"minTokens": 80, "excludePages": [2]},
    )
    assert chunks
    assert all(chunk["page"] == 1 for chunk in chunks)
    assert all(chunk["verbatim"] for chunk in chunks)
    assert not any(chunk["text"].strip() == "Contact" for chunk in chunks)


def test_table_aware_chunks_keep_table_rows_and_exclude_table_text():
    page = {
        "page": 10,
        "text": "Before table\nHeader A | Header B\nRow 1 | Value 1\nAfter table",
        "blocks": [
            {"bbox": [0, 0, 500, 40], "text": "Before table"},
            {
                "bbox": [0, 50, 500, 150],
                "text": "Header A\nHeader B\nRow 1\nValue 1",
            },
            {"bbox": [0, 160, 500, 200], "text": "After table"},
        ],
        "tables": [
            {
                "bbox": [0, 50, 500, 150],
                "rows": [["Header A", "Header B"], ["Row 1", "Value 1"]],
                "rowCount": 2,
                "colCount": 2,
            }
        ],
    }
    plan = {
        "preserveTables": True,
        "minTokens": 0,
        "maxTokens": 400,
        "detectHeadings": True,
        "strategy": "table_aware",
    }
    chunks = chunker.chunk_pages([page], plan=plan)
    tables = [chunk for chunk in chunks if chunk.get("table")]
    assert len(tables) == 1
    assert "Header A | Header B" in tables[0]["text"]
    assert "Row 1 | Value 1" in tables[0]["text"]
    assert tables[0]["tableBBox"] == [0, 50, 500, 150]
    normal = [chunk for chunk in chunks if not chunk.get("table")]
    assert normal
    assert all("Header A" not in chunk["text"] for chunk in normal)


def test_preserve_tables_false_uses_normal_text_chunking():
    page = {
        "page": 1,
        "text": "Header A | Header B\nRow 1 | Value 1",
        "blocks": [{"bbox": [0, 0, 500, 100], "text": "Header A\nHeader B"}],
        "tables": [
            {
                "bbox": [0, 0, 500, 100],
                "rows": [["Header A", "Header B"], ["Row 1", "Value 1"]],
            }
        ],
    }
    chunks = chunker.chunk_pages(
        [page],
        plan={"preserveTables": False, "minTokens": 0, "maxTokens": 400},
    )
    assert not any(chunk.get("table") for chunk in chunks)


def test_oversized_single_table_row_is_split_under_the_cap():
    huge_row = ["Recommendation text"] + ["word "] * 400
    page = {
        "page": 5,
        "text": "Table (page 5)",
        "blocks": [{"bbox": [0, 0, 500, 800], "text": "table"}],
        "tables": [
            {
                "bbox": [0, 0, 500, 800],
                "rows": [["Header A", "Header B"], huge_row],
            }
        ],
    }
    chunks = chunker.chunk_pages(
        [page],
        plan={"preserveTables": True, "minTokens": 0, "maxTokens": 100},
    )
    tables = [chunk for chunk in chunks if chunk.get("table")]
    assert len(tables) > 1
    assert all(chunker._tok(chunk["text"]) <= 100 for chunk in tables)
    assert all(chunk["tableBBox"] == [0, 0, 500, 800] for chunk in tables)


def test_long_sentence_like_line_is_not_a_heading():
    pages = [
        {
            "page": 1,
            "text": "In adults with septic shock, we recommend norepinephrine as the first-line\n"
            "vasopressor over dopamine. This sentence continues the same paragraph.",
        }
    ]
    assert chunker.is_heading(
        "In adults with septic shock, we recommend norepinephrine as the first-line"
    ) is False
    chunks = chunker.chunk_pages(pages, max_tokens=400)
    assert len(chunks) == 1
    assert "vasopressor" in chunks[0]["text"]
