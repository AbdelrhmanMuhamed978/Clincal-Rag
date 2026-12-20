"""Export the clinician gold review sheet (Task 8, export part only).

The sheet lets a clinician review every gold question and its expected
answer-bearing snippet before the gold set is treated as clinically signed.
Export is deterministic and read-only; reviewer columns are left empty.

Usage (from the repo root):
    python scripts/gold_review.py --export docs/chunking/gold_review_sheet.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GOLD = REPO_ROOT / "docs" / "chunking" / "bakeoff_gold.json"
DEFAULT_OUT = REPO_ROOT / "docs" / "chunking" / "gold_review_sheet.csv"
SNIPPET_MAX_CHARS = 300

COLUMNS = [
    "id",
    "topic",
    "question",
    "tags",
    "expected_unit_index",
    "expected_snippet",
    "document",
    "page",
    "question_is_clinically_sensible",
    "snippet_answers_it",
    "a_better_or_conflicting_passage_exists",
    "a_better_or_conflicting_passage_where",
    "reviewer",
    "date",
    "notes",
]


def question_tags(question: dict[str, Any]) -> str:
    tags: list[str] = []
    if question.get("needsTable"):
        tags.append("table")
    if question.get("numeric"):
        tags.append("numeric")
    if question.get("spansPages"):
        tags.append("spans_pages")
    return ";".join(tags)


def review_rows(gold: dict[str, Any]) -> list[dict[str, str]]:
    """One row per expected unit; out-of-corpus questions get one empty row."""
    rows: list[dict[str, str]] = []
    for question in gold.get("questions") or []:
        qid = str(question.get("id") or "")
        expected_units = list(question.get("expected") or [])
        base = {
            "id": qid,
            "topic": str(question.get("topic") or ""),
            "question": str(question.get("question") or ""),
            "tags": question_tags(question),
            "question_is_clinically_sensible": "",
            "snippet_answers_it": "",
            "a_better_or_conflicting_passage_exists": "",
            "a_better_or_conflicting_passage_where": "",
            "reviewer": "",
            "date": "",
            "notes": "",
        }
        if not expected_units:
            rows.append(
                {
                    **base,
                    "expected_unit_index": "",
                    "expected_snippet": "",
                    "document": "",
                    "page": "",
                }
            )
            continue
        for index, expected in enumerate(expected_units, 1):
            snippet = str(expected.get("text") or "")
            rows.append(
                {
                    **base,
                    "expected_unit_index": str(index),
                    "expected_snippet": snippet[:SNIPPET_MAX_CHARS],
                    "document": str(expected.get("documentId") or ""),
                    "page": str(expected.get("page") or ""),
                }
            )
    return rows


def export_review_sheet(gold_path: Path, out_path: Path) -> int:
    gold = json.loads(Path(gold_path).read_text(encoding="utf-8"))
    rows = review_rows(gold)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export the clinician gold review sheet CSV."
    )
    parser.add_argument(
        "--gold",
        default=str(DEFAULT_GOLD),
        help="gold question JSON (default docs/chunking/bakeoff_gold.json)",
    )
    parser.add_argument(
        "--export",
        dest="export_path",
        default=str(DEFAULT_OUT),
        help="output CSV path (default docs/chunking/gold_review_sheet.csv)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    count = export_review_sheet(Path(args.gold), Path(args.export_path))
    print(f"wrote {count} rows to {args.export_path}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
