"""Synthetic tests for scripts/gold_review.py (Task 8 export only)."""
from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "gold_review.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


gr = _load_module("gold_review", SCRIPT)


def _gold() -> dict:
    return {
        "questions": [
            {
                "id": "Q1",
                "topic": "sepsis",
                "question": "How much fluid?",
                "answerable": True,
                "needsTable": True,
                "numeric": True,
                "spansPages": False,
                "expected": [
                    {
                        "documentId": "doc.pdf",
                        "page": 4,
                        "textHash": "abc",
                        "text": "We suggest 30 mL/kg crystalloid in the first 3 h.",
                    }
                ],
            },
            {
                "id": "SPAN-1",
                "topic": "aki",
                "question": "Across pages?",
                "answerable": True,
                "needsTable": False,
                "numeric": False,
                "spansPages": True,
                "expected": [
                    {
                        "documentId": "doc.pdf",
                        "page": 7,
                        "textHash": "def",
                        "text": "x" * 430,
                    },
                    {
                        "documentId": "doc.pdf",
                        "page": 8,
                        "textHash": "ghi",
                        "text": "Second page snippet.",
                    },
                ],
            },
            {
                "id": "OOC-1",
                "topic": "out_of_corpus",
                "question": "Out of corpus?",
                "answerable": False,
                "needsTable": False,
                "numeric": False,
                "spansPages": False,
                "expected": [],
            },
        ]
    }


def test_review_rows_one_per_expected_unit_and_empty_reviewer_columns():
    rows = gr.review_rows(_gold())
    assert [row["id"] for row in rows] == ["Q1", "SPAN-1", "SPAN-1", "OOC-1"]
    q1 = rows[0]
    assert q1["tags"] == "table;numeric"
    assert q1["expected_unit_index"] == "1"
    assert q1["expected_snippet"] == "We suggest 30 mL/kg crystalloid in the first 3 h."
    assert q1["document"] == "doc.pdf" and q1["page"] == "4"
    for column in (
        "question_is_clinically_sensible",
        "snippet_answers_it",
        "a_better_or_conflicting_passage_exists",
        "a_better_or_conflicting_passage_where",
        "reviewer",
        "date",
        "notes",
    ):
        assert q1[column] == ""
    span_rows = [row for row in rows if row["id"] == "SPAN-1"]
    assert [row["expected_unit_index"] for row in span_rows] == ["1", "2"]
    assert [row["page"] for row in span_rows] == ["7", "8"]
    assert span_rows[0]["tags"] == "spans_pages"
    assert len(span_rows[0]["expected_snippet"]) == 300
    assert span_rows[0]["expected_snippet"] == "x" * 300
    ooc = rows[-1]
    assert ooc["expected_snippet"] == "" and ooc["document"] == "" and ooc["page"] == ""


def test_export_review_sheet_writes_csv_with_required_columns(tmp_path: Path):
    gold_path = tmp_path / "gold.json"
    import json

    gold_path.write_text(json.dumps(_gold()), encoding="utf-8")
    out_path = tmp_path / "sheet.csv"
    count = gr.export_review_sheet(gold_path, out_path)
    assert count == 4
    assert out_path.read_text(encoding="utf-8-sig").startswith("id,topic,question,tags,")
    with out_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == gr.COLUMNS
        rows = list(reader)
    assert len(rows) == 4
    assert rows[0]["question"] == "How much fluid?"
    assert rows[0]["question_is_clinically_sensible"] == ""


def test_repository_review_sheet_matches_gold_set():
    gold_path = ROOT / "docs" / "chunking" / "bakeoff_gold.json"
    sheet_path = ROOT / "docs" / "chunking" / "gold_review_sheet.csv"
    import json

    gold = json.loads(gold_path.read_text(encoding="utf-8"))
    expected_rows = gr.review_rows(gold)
    with sheet_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(expected_rows)
    assert [row["id"] for row in rows] == [row["id"] for row in expected_rows]
    assert {row["id"] for row in rows} == {q["id"] for q in gold["questions"]}
    for row in rows:
        assert len(row["expected_snippet"]) <= 300
        for column in (
            "question_is_clinically_sensible",
            "snippet_answers_it",
            "a_better_or_conflicting_passage_exists",
            "a_better_or_conflicting_passage_where",
            "reviewer",
            "date",
            "notes",
        ):
            assert row[column] == ""
