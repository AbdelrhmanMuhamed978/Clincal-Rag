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


def test_prose_row_inside_table_is_emitted_as_text_without_caption():
    prose = (
        "31. Ampicillin-sulbactam is not recommended for use because of high rates "
        "of resistance to this agent among community-acquired E. coli (B-II). "
        "32. Cefotetan and clindamycin are not recommended for use because of "
        "increasing prevalence of resistance to these agents (B-II). "
        "33. Because of the availability of less toxic agents, aminoglycosides are "
        "not recommended for routine use in adults (B-II). "
        "34. Empiric coverage of Enterococcus is not necessary (A-I). "
        "35. Empiric antifungal therapy for Candida is not recommended (B-II). "
        "36. Aztreonam plus metronidazole is an alternative (B-III). "
    )
    page = {
        "page": 4,
        "text": "Table 3. Recommendations\nDrug A | Drug B\nprose",
        "blocks": [{"bbox": [600, 0, 900, 600], "text": "Table 3"}],
        "tables": [
            {
                "bbox": [0, 0, 560, 720],
                "rows": [
                    ["Table 3. Recommendations for Empiric Therapy", "", ""],
                    ["MRSA | Recommended | Not recommended", "", ""],
                    [prose, "", ""],
                ],
            }
        ],
    }
    chunks = chunker.chunk_pages(
        [page], plan={"preserveTables": True, "minTokens": 0, "maxTokens": 100}
    )
    prose_chunks = [chunk for chunk in chunks if "Ampicillin" in chunk["text"]]
    assert prose_chunks
    assert all(not chunk.get("table") for chunk in prose_chunks)
    assert all(chunk.get("section") is None for chunk in prose_chunks)
    assert all("Table 3." not in chunk["text"] for chunk in prose_chunks)
    assert all(chunker._tok(chunk["text"]) <= 100 for chunk in prose_chunks)
    assert any(chunk.get("table") for chunk in chunks)


def test_prose_only_table_is_emitted_as_body_text():
    intro = (
        "Evidence-based guidelines for managing patients with intra-abdominal "
        "infection were prepared by an Expert Panel of the Surgical Infection "
        "Society and the Infectious Diseases Society of America. The "
        "recommendations are graded by the quality of evidence and the strength "
        "of the recommendation. The panel reviewed the published literature and "
        "the available clinical trial data. The document summarizes diagnosis "
        "and management for adults and children with complicated infection. "
    )
    summary = (
        "EXECUTIVE SUMMARY The 2009 update contains evidence-based recommendations "
        "for the initial diagnosis and subsequent management of patients. Initial "
        "diagnosis should include a history, physical examination and laboratory "
        "studies. Imaging is advised when the diagnosis remains uncertain after "
        "clinical assessment. Antimicrobial therapy should be started promptly "
        "once the diagnosis is suspected. Source control remains the cornerstone "
        "of therapy for most patients with complicated infection. "
    )
    page = {
        "page": 1,
        "text": "Title\n" + intro + summary,
        "blocks": [{"bbox": [0, 0, 900, 600], "text": "Title"}],
        "tables": [
            {
                "bbox": [0, 0, 560, 628],
                "rows": [["Guideline title", "", ""], [intro, "", ""], [summary, "", ""]],
            }
        ],
    }
    chunks = chunker.chunk_pages(
        [page], plan={"preserveTables": True, "minTokens": 0, "maxTokens": 100}
    )
    assert chunks
    assert not any(chunk.get("table") for chunk in chunks)
    assert all(chunk.get("section") is None for chunk in chunks)
    assert all("Table (page 1)" not in chunk["text"] for chunk in chunks)
    joined = " ".join(
        chunker.normalize(chunk["text"]) for chunk in chunks
    ).lower()
    assert "executive summary" in joined
    assert "source control" in joined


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


def test_identical_page_text_is_stored_once():
    text = "Septic shock\nWe recommend norepinephrine as the first-line vasopressor."
    pages = [
        {"page": 1, "text": text},
        {"page": 2, "text": text},
    ]
    chunks = chunker.chunk_pages(pages, max_tokens=400, plan={"minTokens": 0})
    normalized = [chunker.normalize(chunk["text"]) for chunk in chunks]
    assert len(normalized) == len(set(normalized))
    assert len(chunks) == 1


def test_table_rows_already_in_normal_text_are_not_duplicated():
    page = {
        "page": 3,
        "text": "Prophylaxis\nTrimethoprim 160 mg | sulfamethoxazole 800 mg | daily",
        "blocks": [
            {"bbox": [600, 0, 900, 60], "text": "Prophylaxis"},
            {
                "bbox": [600, 70, 900, 120],
                "text": "Trimethoprim 160 mg | sulfamethoxazole 800 mg | daily",
            },
        ],
        "tables": [
            {
                "bbox": [0, 0, 500, 120],
                "rows": [
                    ["Drug", "Dose", "Frequency"],
                    ["Trimethoprim 160 mg", "sulfamethoxazole 800 mg", "daily"],
                ],
            }
        ],
    }
    chunks = chunker.chunk_pages(
        [page],
        plan={"preserveTables": True, "minTokens": 0, "maxTokens": 400},
    )
    fingerprints = [
        chunker._table_fingerprint(chunk["text"])
        for chunk in chunks
        if chunk.get("table")
    ]
    normal_text = " ".join(
        chunker.normalize(chunk["text"])
        for chunk in chunks
        if not chunk.get("table")
    )
    assert all(not fingerprint or fingerprint not in normal_text for fingerprint in fingerprints)


def test_duplicate_tables_on_one_page_are_deduplicated():
    rows = [["Drug", "Dose"], ["Trimethoprim", "160 mg"]]
    page = {
        "page": 4,
        "text": "Table (page 4)",
        "blocks": [{"bbox": [600, 0, 900, 40], "text": "Prophylaxis"}],
        "tables": [
            {"bbox": [0, 0, 500, 120], "rows": rows},
            {"bbox": [0, 140, 500, 260], "rows": rows},
        ],
    }
    chunks = chunker.chunk_pages(
        [page],
        plan={"preserveTables": True, "minTokens": 0, "maxTokens": 400},
    )
    tables = [chunk for chunk in chunks if chunk.get("table")]
    assert len(tables) == 1


def test_degenerate_table_fragments_fall_back_to_normal_text():
    caption = "Table 3. Recommendations for Empiric Antimicrobial Therapy"
    page = {
        "page": 4,
        "text": caption + "\nOrganism | Regimen\nEnterobacterales | Meropenem",
        "blocks": [
            {"bbox": [0, 0, 500, 40], "text": caption},
            {
                "bbox": [0, 50, 500, 90],
                "text": "Organism | Regimen\nEnterobacterales | Meropenem",
            },
        ],
        "tables": [
            {"bbox": [0, 0, 500, 40], "rows": [[caption], ["\u2013"]]},
            {"bbox": [0, 50, 500, 90], "rows": [[caption], ["\u2013"]]},
            {"bbox": [0, 95, 500, 140], "rows": [[caption + " (continued)"], ["\u2013"]]},
        ],
    }
    chunks = chunker.chunk_pages(
        [page], plan={"preserveTables": True, "minTokens": 0}
    )
    assert not any(chunk.get("table") for chunk in chunks)
    text = " ".join(chunker.normalize(chunk["text"]) for chunk in chunks)
    assert "Meropenem" in text


def test_identical_table_across_pages_is_stored_once():
    rows = [["Drug", "Dose"], ["Trimethoprim", "160 mg"]]
    pages = [
        {
            "page": page_number,
            "text": f"Table (page {page_number})",
            "blocks": [{"bbox": [600, 0, 900, 40], "text": "Prophylaxis"}],
            "tables": [{"bbox": [0, 0, 500, 120], "rows": rows}],
        }
        for page_number in (4, 5)
    ]
    chunks = chunker.chunk_pages(
        pages, plan={"preserveTables": True, "minTokens": 0}
    )
    tables = [chunk for chunk in chunks if chunk.get("table")]
    assert len(tables) == 1


def test_numeric_table_cells_count_as_content():
    page = {
        "page": 2,
        "text": "Table 1. Thresholds\nLactate | 4 mmol/L",
        "blocks": [{"bbox": [600, 0, 900, 40], "text": "Sepsis"}],
        "tables": [
            {
                "bbox": [0, 0, 500, 120],
                "rows": [["Marker", "Cutoff"], ["Lactate", "4"], ["MAP", "65"]],
            }
        ],
    }
    chunks = chunker.chunk_pages(
        [page], plan={"preserveTables": True, "minTokens": 0}
    )
    tables = [chunk for chunk in chunks if chunk.get("table")]
    assert len(tables) == 1
    assert "Lactate" in tables[0]["text"]


def test_caption_only_table_fragments_are_deduplicated():
    caption = "Table 3. Recommendations for Empiric Therapy"
    page = {
        "page": 4,
        "text": caption,
        "blocks": [{"bbox": [600, 0, 900, 40], "text": "Therapy"}],
        "tables": [
            {
                "bbox": [0, 0, 500, 80],
                "rows": [[caption, "Regimen"], ["Meropenem", "x"]],
            },
            {
                "bbox": [0, 90, 500, 140],
                "rows": [[caption + " (continued)"], ["\u2013"]],
            },
            {
                "bbox": [0, 150, 500, 200],
                "rows": [[caption + " (continued)"], ["\u2013"]],
            },
        ],
    }
    chunks = chunker.chunk_pages(
        [page], plan={"preserveTables": True, "minTokens": 0}
    )
    assert len([chunk for chunk in chunks if chunk.get("table")]) == 1
    first = chunker._table_fingerprint("Table (page 4)\nCaption | –")
    second = chunker._table_fingerprint("Table (page 9) (continued)\nCaption | –")
    assert first and first == second

