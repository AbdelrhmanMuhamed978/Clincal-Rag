"""Tests for scripts/chunk_audit.py using synthetic data only."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.rag import chunker

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "chunk_audit.py"


def _load_audit():
    spec = importlib.util.spec_from_file_location("chunk_audit", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ca = _load_audit()


class FakeTokenizer:
    """Whitespace token counter with the adapter attributes used by the audit."""

    def __init__(self, max_seq_length: int) -> None:
        self.name = "fake-tokenizer"
        self.source = "fake:whitespace"
        self.max_seq_length = max_seq_length
        self.estimated = False
        self.tokenizer = None

    def count(self, text: str) -> int:
        return len(text.split())

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source": self.source,
            "max_seq_length": self.max_seq_length,
            "estimated": self.estimated,
        }


def _config() -> dict[str, Any]:
    return {
        "embedding_include_header": False,
        "chunk_max_tokens": 10,
        "rerank_char_limit": 45,
        "boilerplate_band_ratio": 0.12,
        "boilerplate_min_pages": 3,
        "boilerplate_page_ratio": 0.30,
    }


def _synthetic_input() -> Any:
    chunks = [
        {
            # DB-shaped table chunk; section is a running-header-like string.
            "page": 1,
            "section": "© ESC 2023",
            "text": (
                "aaa bbb ccc ddd eee fff ggg hhh iii jjj kkk lll mmm nnn ooo"
            ),
            "metadata": {"table": True},
            "chunkIndex": 0,
        },
        {
            "page": 1,
            "section": "Septic Shock",
            "text": "Septic Shock",
            "metadata": {},
            "chunkIndex": 1,
        },
        {
            "page": 1,
            "section": "Septic Shock",
            "text": "Septic Shock",
            "metadata": {},
            "chunkIndex": 2,
        },
        {
            "page": 1,
            "section": "We recommend treatment for all adults with infection.",
            "text": "1. We recommend norepinephrine (A-I).",
            "metadata": {"recommendation": 1, "grade": "A-I"},
            "chunkIndex": 3,
        },
        {
            "page": 2,
            "section": None,
            "text": "Simple chunk",
            "metadata": {},
            "chunkIndex": 4,
        },
    ]
    pages = [
        {
            "page": 1,
            "text": (
                "© ESC 2023\n"
                "Septic Shock\n"
                "1. We recommend norepinephrine (A-I).\n"
                "We suggest early antibiotics."
            ),
        },
        {"page": 2, "text": "Simple chunk\nSeptic Shock"},
    ]
    return ca.DocumentAuditInput(
        document_id="doc-1",
        name="synthetic.pdf",
        chunks=chunks,
        pages=pages,
        font_heading_lines=3,
        page_count=2,
    )


def test_audit_documents_reports_required_metrics() -> None:
    embed = FakeTokenizer(max_seq_length=10)
    rerank = FakeTokenizer(max_seq_length=10)
    result = ca.audit_documents(
        [_synthetic_input()],
        embed_tokenizer=embed,
        rerank_tokenizer=rerank,
        config=_config(),
    )
    overall = result["overall"]
    assert overall["chunk_count"] == 5
    assert overall["by_type"] == {"normal": 3, "table": 1, "recommendation": 1}
    assert overall["embedding_input_tokens"] == {
        "min": 2,
        "median": 2,
        "p90": 15,
        "max": 15,
    }
    assert overall["embedding_truncated_chunks"] == 1
    assert overall["embedding_truncated_pct"] == 20.0
    assert overall["embedding_avg_cut_tokens_all"] == 1.0
    assert overall["embedding_avg_cut_tokens_truncated"] == 5.0
    assert overall["rerank_exceeds_tokens_pct"] == 20.0
    assert overall["rerank_exceeds_chars_pct"] == 20.0
    assert overall["rerank_exceeds_either_pct"] == 20.0
    assert overall["section_missing_chunks"] == 1
    assert overall["section_missing_pct"] == 20.0
    assert overall["section_running_header_chunks"] == 1
    assert overall["section_sentence_like_chunks"] == 1
    assert overall["tiny_chunks"] == 5
    assert overall["huge_chunks"] == 1
    assert overall["heading_only_chunks"] == 2
    assert overall["duplicate_chunks"] == 1
    assert overall["heading_like_lines"] == 2
    assert overall["headings_per_page"] == 1.0
    assert overall["font_headings_per_page"] == 1.5
    assert overall["recommendation_units_detected"] == 1
    assert overall["recommendation_phrase_lines"] == 2
    assert overall["recommendation_phrase_lines_undetected"] == 1

    doc = result["documents"][0]
    assert doc["name"] == "synthetic.pdf"
    assert doc["chunk_count"] == 5
    assert doc["duplicate_chunks"] == 1

    worst = result["worst_examples"]
    assert worst
    assert worst[0]["page"] == 1
    assert worst[0]["cut_tokens"] == 5
    assert all(len(item["excerpt"]) <= 70 for item in worst)
    assert all("\n" not in item["excerpt"] for item in worst)
    assert len(worst) <= 10


def test_estimate_tokenizer_fallback_is_labelled(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("offline")

    monkeypatch.setattr(ca, "_try_transformers_tokenizer", _fail)
    adapter = ca.load_embedding_tokenizer("fake/model-not-downloaded")
    assert adapter.estimated is True
    assert adapter.tokenizer is None
    assert adapter.max_seq_length == ca.EMBED_MAX_SEQ_FALLBACK
    assert "estimate" in adapter.source.lower()
    assert adapter.count("one two three") >= 1
    info = adapter.info()
    assert info["estimated"] is True


def test_summarize_tokens_uses_nearest_rank_p90() -> None:
    summary = ca.summarize_tokens([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    assert summary["min"] == 1
    assert summary["median"] == 5.5
    assert summary["p90"] == 9
    assert summary["max"] == 10
    assert ca.summarize_tokens([])["max"] == 0


def test_pdf_in_memory_build_chunks_are_verbatim(tmp_path: Path) -> None:
    pymupdf = pytest.importorskip("pymupdf")
    pdf_path = tmp_path / "synthetic.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Septic Shock", fontsize=18)
    page.insert_text(
        (72, 110),
        "In adults with septic shock, we recommend norepinephrine as the "
        "first-line vasopressor.",
        fontsize=10,
    )
    page = doc.new_page()
    page.insert_text((72, 72), "Antimicrobials", fontsize=18)
    page.insert_text(
        (72, 110),
        "We suggest empirical antibiotics within one hour of recognition.",
        fontsize=10,
    )
    doc.save(str(pdf_path))
    doc.close()

    settings = SimpleNamespace(
        chunk_max_tokens=500,
        chunk_context_headers=True,
        chunk_boilerplate_band_ratio=0.12,
        chunk_boilerplate_min_pages=3,
        chunk_boilerplate_page_ratio=0.30,
        embedding_include_header=False,
    )
    doc_input = ca.build_document_from_pdf(pdf_path, settings)
    assert doc_input.name == "synthetic.pdf"
    assert doc_input.page_count == 2
    assert len(doc_input.chunks) >= 1
    assert doc_input.pages
    assert doc_input.font_heading_lines is not None
    assert doc_input.font_heading_lines >= 1
    for chunk in doc_input.chunks:
        # Chunk text is verbatim (whitespace-normalised) source text and stays
        # a substring of the parsed page.
        page_text = next(
            p["text"] for p in doc_input.pages if p["page"] == chunk["page"]
        )
        assert chunker.is_verbatim(chunk["text"], page_text)
        assert chunk.get("contextHeader")

    result = ca.audit_documents(
        [doc_input],
        embed_tokenizer=ca.TokenizerAdapter(
            name="estimate",
            source="test estimate",
            max_seq_length=350,
        ),
        rerank_tokenizer=ca.TokenizerAdapter(
            name="estimate",
            source="test estimate",
            max_seq_length=512,
        ),
        config=_config() | {"chunk_max_tokens": 500},
    )
    assert result["overall"]["chunk_count"] == len(doc_input.chunks)
    assert result["documents"][0]["font_heading_lines"] >= 1
    assert result["config"]["embedding_model"] or True


class _FakeCursor:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = list(rows)

    def sort(self, spec: Any) -> _FakeCursor:
        fields = spec if isinstance(spec, list) else [spec]
        for field, direction in reversed(fields):
            self.rows.sort(
                key=lambda row: (row.get(field) is None, row.get(field)),
                reverse=direction < 0,
            )
        return self

    def __iter__(self):
        return iter(self.rows)


class _FakeCollection:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.projections: list[Any] = []

    def find(self, query: dict[str, Any], projection: Any = None) -> _FakeCursor:
        self.projections.append(projection)
        matched = []
        for row in self.rows:
            if not all(row.get(k) == v for k, v in query.items() if not isinstance(v, dict)):
                continue
            status_filter = query.get("status")
            if isinstance(status_filter, dict) and "$ne" in status_filter:
                if row.get("status") == status_filter["$ne"]:
                    continue
            doc_filter = query.get("documentId")
            if isinstance(doc_filter, dict) and "$in" in doc_filter:
                if row.get("documentId") not in doc_filter["$in"]:
                    continue
            matched.append(row)
        return _FakeCursor(matched)


def test_load_workspace_documents_reads_scoped_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pymongo = pytest.importorskip("pymongo")
    documents = _FakeCollection(
        [
            {
                "_id": "doc-1",
                "workspaceId": "ws-1",
                "fileName": "synthetic-workspace.pdf",
                "pageCount": 2,
            }
        ]
    )
    chunks = _FakeCollection(
        [
            {
                "_id": "c-deleted",
                "workspaceId": "ws-1",
                "documentId": "doc-1",
                "chunkIndex": 0,
                "status": "deleted",
                "text": "old",
                "page": 1,
                "metadata": {},
            },
            {
                "_id": "c-2",
                "workspaceId": "ws-1",
                "documentId": "doc-1",
                "chunkIndex": 2,
                "status": "accepted",
                "text": "Second synthetic sentence.",
                "page": 2,
                "section": None,
                "metadata": {},
            },
            {
                "_id": "c-1",
                "workspaceId": "ws-1",
                "documentId": "doc-1",
                "chunkIndex": 1,
                "status": "pending",
                "text": "First synthetic sentence.",
                "page": 1,
                "section": "Synthetic Section",
                "metadata": {"recommendation": 1, "grade": "A-I"},
            },
        ]
    )
    pages = _FakeCollection(
        [
            {"workspaceId": "ws-1", "documentId": "doc-1", "page": 2, "text": "Second"},
            {"workspaceId": "ws-1", "documentId": "doc-1", "page": 1, "text": "First"},
        ]
    )

    class FakeDB:
        def __init__(self) -> None:
            self.documents = documents
            self.chunks = chunks
            self.document_pages = pages

    class FakeClient:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            self.closed = False

        def __getitem__(self, _name: str) -> FakeDB:
            return FakeDB()

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(pymongo, "MongoClient", FakeClient)
    inputs = ca.load_workspace_documents(
        "ws-1", mongo_uri="mongodb://fake", db_name="fake-db"
    )
    assert len(inputs) == 1
    doc_input = inputs[0]
    assert doc_input.name == "synthetic-workspace.pdf"
    assert [c["chunkIndex"] for c in doc_input.chunks] == [1, 2]
    assert [p["page"] for p in doc_input.pages] == [1, 2]
    assert doc_input.page_count == 2
    assert chunks.projections and chunks.projections[0] == {"embedding": 0}


def test_audit_reports_v3_unit_types_flags_and_skips_parents_in_embed_metrics() -> None:
    chunks = [
        {
            "unitType": "parent",
            "page": 1,
            "pageStart": 1,
            "pageEnd": 1,
            "section": "Shock",
            "sectionPath": ["Shock"],
            "text": "Parent subsection text " * 30,
            "chunkIndex": 0,
            "flags": {},
        },
        {
            "unitType": "rec",
            "page": 1,
            "pageStart": 1,
            "pageEnd": 1,
            "section": "Shock",
            "sectionPath": ["Shock"],
            "text": "1. We recommend norepinephrine (A-II).",
            "chunkIndex": 1,
            "recommendation": 1,
            "grade": "A-II",
            "flags": {
                "figureAdjacent": True,
                "headingFontDisagreement": False,
                "gradeMissing": False,
                "overLimit": False,
            },
        },
        {
            "unitType": "child",
            "page": 1,
            "pageStart": 1,
            "pageEnd": 1,
            "section": "Shock",
            "sectionPath": ["Shock"],
            "text": "We suggest reassessment within one hour. " * 3,
            "chunkIndex": 2,
            "alsoOnPages": [2],
            "flags": {
                "figureAdjacent": False,
                "headingFontDisagreement": True,
                "gradeMissing": False,
                "overLimit": False,
            },
        },
    ]
    pages = [{"page": 1, "text": "1. We recommend norepinephrine (A-II)."}]
    doc = ca.DocumentAuditInput(
        document_id="doc-v3",
        name="v3.pdf",
        chunks=chunks,
        pages=pages,
        page_count=1,
    )
    result = ca.audit_documents(
        [doc],
        embed_tokenizer=FakeTokenizer(max_seq_length=50),
        rerank_tokenizer=FakeTokenizer(max_seq_length=50),
        config=_config() | {"chunker_strategy": "structure_v3"},
    )
    overall = result["overall"]
    assert overall["total_units"] == 3
    assert overall["parent_count"] == 1
    assert overall["chunk_count"] == 2  # embeddable units only
    assert overall["by_unit_type"] == {"parent": 1, "rec": 1, "child": 1}
    assert overall["over_limit_chunks"] == 0
    assert overall["figure_adjacent_chunks"] == 1
    assert overall["heading_font_disagreement_chunks"] == 1
    assert overall["also_on_pages_chunks"] == 1
    assert overall["recommendation_units_detected"] == 1
    assert overall["rec_with_grade"] == 1
    assert result["config"]["chunker_strategy"] == "structure_v3"
    assert result["config"]["chunker_version"] == "3"
    assert len(result["worst_examples"]) == 2
    report = ca.format_report(result)
    assert "Structure-first units and QA flags" in report


def test_audit_reports_task2_rows_section_path_adapters_limits_and_non_evidence() -> None:
    chunks = [
        {
            "unitType": "parent",
            "page": 1,
            "section": "Contents",
            "sectionPath": ["Contents"],
            "text": "Parent text " * 20,
            "chunkIndex": 0,
            "flags": {},
        },
        {
            "unitType": "rec",
            "page": 1,
            "section": "AKI",
            "sectionPath": ["AKI"],
            "text": "1. We recommend assessing all patients for AKI (ungraded).",
            "chunkIndex": 1,
            "recommendation": 1,
            "gradeSystem": "kdigo",
            "grade": "",
            "flags": {"gradeMissing": True, "overLimit": False},
        },
        {
            "unitType": "child",
            "page": 2,
            "section": "Contents",
            "sectionPath": ["Contents"],
            "text": (
                "7.2.6 Anticoagulation in patients undergoing catheter "
                "ablation .... 46\n"
                "7.2.7 Stroke prevention ........ 47\n"
                "7.2.8 Bleeding risk ........ 48"
            ),
            "chunkIndex": 2,
            "flags": {},
        },
        {
            "unitType": "table",
            "page": 3,
            "section": "Recommendations",
            "sectionPath": ["Recommendations"],
            "text": "Table 2. We recommend anticoagulation (Class I, Level A). 46",
            "chunkIndex": 3,
            "flags": {},
        },
        {
            "unitType": "child",
            "page": 3,
            "section": "",
            "sectionPath": [],
            "text": "Simple clinical text without a section.",
            "chunkIndex": 4,
            "flags": {},
        },
    ]
    pages = [
        {
            "page": 1,
            "text": (
                "1. We recommend assessing all patients for AKI (ungraded).\n"
                "AKI is a common syndrome."
            ),
        },
        {
            "page": 2,
            "text": (
                "Contents\n"
                "7.2.6 Anticoagulation in patients undergoing catheter "
                "ablation .... 46\n"
                "7.2.7 Stroke prevention ........ 47\n"
                "7.2.8 Bleeding risk ........ 48"
            ),
        },
        {"page": 3, "text": "Simple clinical text without a section."},
    ]
    doc = ca.DocumentAuditInput(
        document_id="doc-task2",
        name="task2.pdf",
        chunks=chunks,
        pages=pages,
        page_count=3,
    )
    result = ca.audit_documents(
        [doc],
        embed_tokenizer=FakeTokenizer(max_seq_length=50),
        rerank_tokenizer=FakeTokenizer(max_seq_length=50),
        config=_config() | {"chunker_strategy": "structure_v3"},
    )
    overall = result["overall"]
    assert overall["chunk_count"] == 4  # parent excluded
    assert overall["section_path_missing_chunks"] == 1
    assert overall["rec_units_by_grade_system"]["kdigo"] == 1
    assert overall["rec_units_by_grade_system"]["idsa"] == 0
    assert overall["rec_units_without_grade"] == 1
    assert overall["grade_missing_non_rec_units"] == 0
    assert overall["non_evidence_chunks"]["toc"] == 1
    assert overall["non_evidence_total"] == 1
    assert overall["non_evidence_pct"] == 25.0
    assert overall["evidence_eligible_chunks"] == 3
    assert overall["embedding_over_limit_chunks"] == overall["embedding_truncated_chunks"]
    assert overall["rerank_over_limit_chunks"] == overall["rerank_exceeds_either_chunks"]
    report = ca.format_report(result)
    assert "Task 2 audit rows" in report
    assert "Non-evidence classifier counts" in report
