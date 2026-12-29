"""New chunking methods (whole_page, related_pages, tokenizer), parse-only workflow,
and the manual chunking-method plan field."""
from __future__ import annotations

from typing import Any

import pymupdf
import pytest

from app.api.v1 import documents as documents_api
from app.models.schemas import DocumentProfileUpdate
from app.rag import chunker, page_chunkers
from app.services import document_profile
from app.services import documents as documents_service
from tests.test_dev_llm_inspector import USER, _db


def _count(text: str) -> int:
    return max(1, len(text.split()))


def _page(
    number: int,
    text: str,
    *,
    tables: list[dict[str, Any]] | None = None,
    blocks: list[dict[str, Any]] | None = None,
    figures: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "page": number,
        "text": text,
        "blocks": blocks or [],
        "tables": tables or [],
        "figures": figures or {},
        "width": 612,
        "height": 792,
    }


def _table_page() -> dict[str, Any]:
    normal = "Initial Management\nNorepinephrine is recommended as first-line vasopressor (Class I)."
    table = {
        "bbox": [72.0, 200.0, 540.0, 320.0],
        "rows": [
            ["Drug", "Dose"],
            ["Norepinephrine", "0.1 mcg/kg/min"],
            ["Vasopressin", "0.03 units/min"],
        ],
    }
    blocks = [
        {"bbox": [72.0, 72.0, 540.0, 150.0], "text": normal},
        {"bbox": [72.0, 200.0, 540.0, 320.0], "text": "Drug | Dose\nNorepinephrine | 0.1"},
    ]
    return _page(
        1,
        normal + "\nDrug | Dose\nNorepinephrine | 0.1 mcg/kg/min\nVasopressin | 0.03 units/min",
        tables=[table],
        blocks=blocks,
        figures={"imageAreaRatio": 0.2, "largeImage": True},
    )


def _plan(**overrides: Any) -> dict[str, Any]:
    base = {
        "chunkerStrategy": "whole_page",
        "targetTokens": 40,
        "preserveTables": True,
        "excludePages": [],
    }
    base.update(overrides)
    return base


def test_whole_page_one_chunk_per_page_plus_table_unit() -> None:
    page = _table_page()
    units = page_chunkers.build_units(
        [page], method="whole_page", plan=_plan(), count_tokens=_count, embedder_limit=350
    )
    children = [u for u in units if u["unitType"] == "child"]
    tables = [u for u in units if u["unitType"] == "table"]
    assert len(children) == 1
    assert children[0]["pageStart"] == children[0]["pageEnd"] == 1
    assert children[0]["page"] == 1
    assert children[0]["verbatim"] is True
    assert children[0]["flags"]["figureAdjacent"] is True
    assert "Norepinephrine" in children[0]["text"]
    assert "Norepinephrine |" not in children[0]["text"], "table text stays out of page text"
    assert len(tables) == 1
    assert tables[0]["table"] is True
    assert tables[0]["tableRows"] == 3
    assert "Norepinephrine" in tables[0]["text"]
    assert tables[0]["pageStart"] == tables[0]["pageEnd"] == 1
    assert tables[0]["verbatim"] is True


def test_whole_page_splits_long_page_within_the_page() -> None:
    long_text = " ".join(
        f"Norepinephrine is recommended as the first-line vasopressor in septic shock scenario {i}."
        for i in range(1, 25)
    )
    page = _page(1, long_text)
    units = page_chunkers.build_units(
        [page], method="whole_page", plan=_plan(), count_tokens=_count, embedder_limit=60
    )
    assert len(units) > 1
    for unit in units:
        assert unit["pageStart"] == unit["pageEnd"] == 1
        assert unit["text"] in long_text
        assert unit["verbatim"] is True


def test_related_pages_merges_same_section_and_starts_new_on_heading() -> None:
    pages = [
        _page(1, "Initial Management\nStart norepinephrine as first-line vasopressor."),
        _page(2, "Continue fluid resuscitation and reassess lactate within two hours."),
        _page(3, "Diagnosis\nMeasure serum lactate at presentation."),
    ]
    units = page_chunkers.build_units(
        [p for p in pages],
        method="related_pages",
        plan=_plan(chunkerStrategy="related_pages", targetTokens=200),
        count_tokens=_count,
        embedder_limit=350,
    )
    children = [u for u in units if u["unitType"] == "child"]
    assert len(children) == 2
    first, second = children
    assert first["pageStart"] == 1 and first["pageEnd"] == 2
    assert first["boundaryReason"] == "section_group"
    assert "norepinephrine" in first["text"].lower()
    assert "lactate" in first["text"].lower()
    assert first["verbatim"] is True
    assert second["pageStart"] == second["pageEnd"] == 3
    assert second["section"] == "Diagnosis"


def test_tokenizer_windows_are_verbatim_and_can_span_pages() -> None:
    pages = [
        _page(1, "Norepinephrine is recommended as the first-line vasopressor in septic shock. " * 6),
        _page(2, "Antibiotics should be started within one hour of recognition of septic shock. " * 6),
    ]
    units = page_chunkers.build_units(
        pages,
        method="tokenizer",
        plan=_plan(chunkerStrategy="tokenizer", targetTokens=30, overlapTokens=5),
        count_tokens=_count,
        embedder_limit=350,
    )
    assert units
    assert all(u["unitType"] == "child" for u in units)
    assert all(u["verbatim"] is True for u in units)
    assert any(u["pageStart"] != u["pageEnd"] for u in units), "windows can cross pages"
    for unit in units:
        assert 1 <= unit["pageStart"] <= unit["pageEnd"] <= 2
        assert unit["boundaryReason"] == "token_window"


def test_new_methods_skip_excluded_pages_and_dispatch_with_eligibility() -> None:
    pages = [_table_page(), _page(2, "Cover page copyright notice and disclaimer.")]
    for method in ("whole_page", "related_pages", "tokenizer"):
        chunks = chunker.chunk_pages(
            pages,
            max_tokens=500,
            plan={
                "chunkerStrategy": method,
                "excludePages": [2],
                "targetTokens": 60,
                "preserveTables": True,
            },
            count_tokens=_count,
            embedder_limit=350,
        )
        assert chunks
        assert all(int(c["page"]) == 1 for c in chunks)
        assert all(c["pageStart"] == c["pageEnd"] == 1 for c in chunks)
        assert all("evidenceEligible" in c for c in chunks)
        assert all(c["chunkerVersion"] == "3" for c in chunks)
        assert all(c["planStrategy"] == method for c in chunks)


def test_flowchart_yes_no_labels_are_not_section_headings() -> None:
    page = _page(
        2,
        "YES\nNO\nFIGURE 1: Initial Evaluation and Treatment of Community-Acquired Pneumonia\nStart antibiotics.",
    )
    units = page_chunkers.build_units(
        [page], method="whole_page", plan=_plan(), count_tokens=_count, embedder_limit=350
    )
    assert units
    assert all(u["section"] != "YES" for u in units)
    assert units[0]["section"] is not None
    assert units[0]["section"].startswith("FIGURE 1")


def test_whole_page_keeps_page_whole_at_profile_limit() -> None:
    long_text = " ".join(
        f"Norepinephrine is recommended as the first-line vasopressor in septic shock scenario {i}."
        for i in range(1, 25)
    )
    page = _page(1, long_text)
    units = page_chunkers.build_units(
        [page],
        method="whole_page",
        plan=_plan(),
        count_tokens=_count,
        embedder_limit=32768,
    )
    children = [u for u in units if u["unitType"] == "child"]
    assert len(children) == 1, "a whole page fits in one chunk at the profile limit"
    assert children[0]["pageStart"] == children[0]["pageEnd"] == 1
    assert children[0]["text"] == long_text


def test_related_pages_groups_pages_at_profile_limit() -> None:
    pages = [
        _page(1, "Initial Management\nStart norepinephrine as first-line vasopressor."),
        _page(2, "Continue fluid resuscitation and reassess lactate within two hours."),
        _page(3, "Measure serum lactate at presentation."),
    ]
    units = page_chunkers.build_units(
        pages,
        method="related_pages",
        plan=_plan(chunkerStrategy="related_pages"),
        count_tokens=_count,
        embedder_limit=32768,
    )
    children = [u for u in units if u["unitType"] == "child"]
    assert len(children) == 1
    assert children[0]["pageStart"] == 1
    assert children[0]["pageEnd"] == 3


def test_tokenizer_large_model_max_length_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.rag import embed_tokens

    class _FakeTokenizer:
        model_max_length = 131072

    def _no_config(*args: Any, **kwargs: Any) -> str:
        raise OSError("no sentence_bert_config.json")

    monkeypatch.setattr(embed_tokens, "_hf_hub_download", _no_config)
    limit, source = embed_tokens._read_max_seq_length(
        "Qwen/Qwen3-Embedding-0.6B", _FakeTokenizer()
    )
    assert limit == 131072
    assert source == "tokenizer.model_max_length"


def test_page_text_with_table_in_middle_stays_verbatim() -> None:
    # A detected table sits in the middle of the page text: the remaining page
    # text is not a contiguous substring, but must still be accepted verbatim.
    normal_top = "TABLE 1: Diagnosis of Community-acquired Pneumonia\nRow one\nRow two"
    table2_rows = [["Major Criteria", "Septic shock"], ["Minor Criteria", "RR >= 30"]]
    footnote = "Footnote line at the bottom."
    page_text = (
        normal_top
        + "\nMajor Criteria | Septic shock\nMinor Criteria | RR >= 30\n"
        + footnote
    )
    blocks = [
        {"bbox": [72.0, 60.0, 540.0, 150.0], "text": normal_top},
        {"bbox": [72.0, 200.0, 540.0, 320.0], "text": "Major Criteria | Septic shock\nMinor Criteria | RR >= 30"},
        {"bbox": [72.0, 340.0, 540.0, 360.0], "text": footnote},
    ]
    table = {"bbox": [72.0, 200.0, 540.0, 320.0], "rows": table2_rows}
    page = _page(3, page_text, tables=[table], blocks=blocks)
    units = page_chunkers.build_units(
        [page],
        method="whole_page",
        plan=_plan(chunkerStrategy="whole_page"),
        count_tokens=_count,
        embedder_limit=32768,
    )
    children = [u for u in units if u["unitType"] == "child"]
    tables = [u for u in units if u["unitType"] == "table"]
    assert len(children) == 1
    assert len(tables) == 1
    assert children[0]["verbatim"] is True
    assert "TABLE 1" in children[0]["text"]
    assert "Footnote line" in children[0]["text"]
    assert "Major Criteria |" not in children[0]["text"]
    assert tables[0]["verbatim"] is True


def test_coerce_plan_accepts_manual_method_only() -> None:
    assert document_profile._fallback_plan().chunkerStrategy == "structure_v3"
    assert (
        document_profile._coerce_plan({"chunkerStrategy": "whole_page"}, 10).chunkerStrategy
        == "structure_v3"
    )
    for method in ("whole_page", "related_pages", "tokenizer", "structure_v3"):
        plan = document_profile._coerce_plan({}, 10, chunker_strategy=method)
        assert plan.chunkerStrategy == method
        assert plan.pageByPage is False
    paged = document_profile._coerce_plan(
        {}, 10, page_by_page=True, chunker_strategy="whole_page"
    )
    assert paged.pageByPage is False
    paged_v3 = document_profile._coerce_plan(
        {}, 10, page_by_page=True, chunker_strategy="structure_v3"
    )
    assert paged_v3.pageByPage is True


@pytest.mark.asyncio
async def test_patch_profile_persists_chunking_method_and_audits() -> None:
    db = _db(
        documents=[
            {
                "_id": "doc-1",
                "workspaceId": "ws-1",
                "fileName": "guideline.pdf",
                "pageCount": 10,
                "chunkingPlan": document_profile._fallback_plan().model_dump(),
            }
        ]
    )
    result = await documents_api.update_document_profile(
        workspace_id="ws-1",
        document_id="doc-1",
        body=DocumentProfileUpdate(chunkerStrategy="whole_page"),
        user=USER,
        db=db,
    )
    assert result.plan.chunkerStrategy == "whole_page"
    stored = db.docs("documents")[0]
    assert stored["chunkingPlan"]["chunkerStrategy"] == "whole_page"
    event = db.docs("audit_events")[-1]
    assert event["details"]["chunkerStrategy"] == "whole_page"


@pytest.mark.asyncio
async def test_parse_document_stops_after_profile_without_chunking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(
        pymupdf.Rect(72, 72, 520, 700),
        "Initial Management. Norepinephrine is recommended as the first-line "
        "vasopressor in septic shock to maintain a mean arterial pressure of at "
        "least 65 mmHg.",
        fontsize=11,
    )
    pdf_bytes = doc.tobytes()
    doc.close()

    async def _read_bytes(key: str) -> bytes:
        return pdf_bytes

    async def _forbidden_chunk(*args: Any, **kwargs: Any) -> int:
        raise AssertionError("parse_document must not chunk automatically")

    monkeypatch.setattr(documents_service.files, "read_bytes", _read_bytes)
    monkeypatch.setattr(documents_service.chunking, "chunk_document", _forbidden_chunk)

    db = _db(
        documents=[
            {
                "_id": "doc-1",
                "workspaceId": "ws-1",
                "fileName": "guideline.pdf",
                "storageKey": "k",
                "status": "uploaded",
            }
        ]
    )
    result = await documents_service.parse_document(
        db, workspace_id="ws-1", document_id="doc-1", inference=None
    )
    assert result["pages"] == 1
    assert db.docs("documents")[0]["status"] == "parsed"
    assert db.docs("document_pages"), "pages must be stored"
    assert not db.docs("chunks"), "no chunks should be created by parsing"
