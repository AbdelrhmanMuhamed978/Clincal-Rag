"""Synthetic multi-page tests for running header/footer boilerplate detection.

The pages below are fake PyMuPDF-shaped pages: each block has a bbox and the page
has a height. No real guideline text or patient data is used.
"""
from __future__ import annotations

from typing import Any

from app.rag import chunker

JOURNAL = "Synthetic Journal of Testing"
BODY = (
    "In adults with synthetic condition alpha, we recommend synthetic "
    "intervention beta for at least three days."
)
PLAN = {
    "preserveTables": False,
    "minTokens": 0,
    "maxTokens": 400,
    "detectHeadings": True,
}


def _page(number: int, heading: str | None, body: str = BODY) -> dict[str, Any]:
    blocks: list[dict[str, Any]] = [
        {"bbox": [0, 0, 600, 24], "text": JOURNAL},
    ]
    if heading:
        blocks.append({"bbox": [0, 36, 600, 58], "text": heading})
    blocks.extend(
        [
            {"bbox": [0, 70, 600, 130], "text": body},
            {"bbox": [0, 760, 600, 792], "text": f"Page {number}"},
        ]
    )
    return {
        "page": number,
        "text": "\n".join(block["text"] for block in blocks),
        "blocks": blocks,
        "tables": [],
        "height": 792,
    }


PAGES = [
    _page(1, "Hemodynamics"),
    _page(2, "Follow-up"),
    _page(3, "Follow-up"),
    _page(4, "Monitoring"),
    _page(5, None),
]


def _chunks(pages: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    return chunker.chunk_pages(
        PAGES if pages is None else pages, max_tokens=400, plan=PLAN
    )


def test_running_header_never_becomes_a_section_or_embedding_text() -> None:
    chunks = _chunks()
    assert chunks
    assert all(chunk.get("section") != JOURNAL for chunk in chunks)
    assert not any("Synthetic Journal" in chunker.embedding_text(chunk) for chunk in chunks)
    assert not any(
        "Synthetic Journal" in chunker.embedding_input(chunk) for chunk in chunks
    )
    assert not any("Synthetic Journal" in (chunk.get("contextHeader") or "") for chunk in chunks)


def test_repeated_footer_page_numbers_are_not_embedded() -> None:
    chunks = _chunks()
    assert chunks
    for number in range(1, len(PAGES) + 1):
        marker = f"Page {number}"
        assert not any(marker in chunker.embedding_text(chunk) for chunk in chunks)
        assert not any(marker in chunker.embedding_input(chunk) for chunk in chunks)
        assert not any(
            marker in (chunk.get("contextHeader") or "") for chunk in chunks
        )


def test_real_short_heading_survives_boilerplate_detection() -> None:
    chunks = _chunks()
    sections = {chunk.get("section") for chunk in chunks}
    assert "Hemodynamics" in sections
    assert "Monitoring" in sections


def test_heading_repeated_on_only_two_pages_is_not_boilerplate() -> None:
    chunks = _chunks()
    follow_up = [chunk for chunk in chunks if chunk.get("section") == "Follow-up"]
    assert follow_up
    assert all(chunk.get("boilerplateKeys") is not None for chunk in follow_up)
    assert all("follow-up" not in chunk.get("boilerplateKeys", []) for chunk in follow_up)


def test_chunk_text_stays_verbatim_and_page_bounded() -> None:
    chunks = _chunks()
    assert chunks
    assert any(JOURNAL in chunk["text"] for chunk in chunks)
    for chunk in chunks:
        page = PAGES[chunk["page"] - 1]
        assert chunker.is_verbatim(chunk["text"], page["text"])
        assert f"Page {chunk['page']}" in chunk["text"]


def test_boilerplate_only_block_is_merged_into_the_page_chunk() -> None:
    chunks = _chunks()
    page_one = [chunk for chunk in chunks if chunk["page"] == 1]
    assert len(page_one) == 1
    assert page_one[0]["text"].startswith(JOURNAL)
    assert page_one[0]["section"] == "Hemodynamics"


def test_default_merge_keeps_header_text_but_not_header_section() -> None:
    # Production defaults merge tiny blocks (minTokens=80). The header may stay
    # in the verbatim text, but it must not own the section or the embedding.
    chunks = chunker.chunk_pages(
        PAGES,
        max_tokens=400,
        plan={"preserveTables": False, "maxTokens": 400},
    )
    page_one = [chunk for chunk in chunks if chunk["page"] == 1]
    assert page_one
    chunk = page_one[0]
    assert chunk["section"] == "Hemodynamics"
    assert JOURNAL in chunk["text"]
    assert chunker.is_verbatim(chunk["text"], PAGES[0]["text"])
    assert JOURNAL not in chunker.embedding_text(chunk)
    assert JOURNAL not in chunker.embedding_input(chunk)


def test_marked_lines_are_stripped_only_from_derived_inputs() -> None:
    chunk = {
        "contextHeader": "Synthetic Guideline · p.7",
        "text": f"{JOURNAL}\nA real recommendation.\nPage 7",
        "boilerplateKeys": [
            chunker._boilerplate_key(JOURNAL),
            chunker._boilerplate_key("Page 7"),
        ],
    }
    assert chunker.embedding_text(chunk) == (
        "Synthetic Guideline · p.7\nA real recommendation."
    )
    assert chunker.embedding_input(chunk) == (
        "Synthetic Guideline · p.7\nA real recommendation."
    )
    assert chunk["text"] == f"{JOURNAL}\nA real recommendation.\nPage 7"


def test_every_chunk_records_the_chunker_version() -> None:
    chunks = _chunks()
    assert chunks
    assert all(
        chunk.get("chunkerVersion") == chunker.CHUNKER_VERSION for chunk in chunks
    )


def test_boilerplate_thresholds_are_overridable_per_plan() -> None:
    # A threshold of 2 makes the two-page "Follow-up" heading boilerplate; a
    # threshold of 5 leaves it alone. This pins both directions of the setting.
    pages = [
        _page(1, "Follow-up"),
        _page(2, "Follow-up"),
        _page(3, "Monitoring"),
        _page(4, None),
        _page(5, None),
    ]
    strict = chunker.chunk_pages(
        pages, max_tokens=400, plan={**PLAN, "boilerplateMinPages": 2}
    )
    assert strict
    assert all(chunk.get("section") != "Follow-up" for chunk in strict)
    assert "Monitoring" in {chunk.get("section") for chunk in strict}

    relaxed = chunker.chunk_pages(
        pages, max_tokens=400, plan={**PLAN, "boilerplateMinPages": 5}
    )
    assert "Follow-up" in {chunk.get("section") for chunk in relaxed}
