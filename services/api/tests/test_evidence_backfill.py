"""Synthetic tests for scripts/evidence_backfill.py (dry-run default, rollback)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "evidence_backfill.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("evidence_backfill", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["evidence_backfill"] = module
    spec.loader.exec_module(module)
    return module


backfill = _load_module()


class _Cursor:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def __iter__(self):
        return iter(self.rows)

    def limit(self, count: int) -> _Cursor:
        return _Cursor(self.rows[:count])


class _Collection:
    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self.docs = [dict(doc) for doc in docs]
        self.update_calls: list[tuple[dict[str, Any], dict[str, Any]]] = []

    def _match(self, doc: dict[str, Any], query: dict[str, Any]) -> bool:
        if not query:
            return True
        condition = query.get("evidenceEligible")
        if isinstance(condition, dict) and "$exists" in condition:
            exists = "evidenceEligible" in doc
            return exists is bool(condition["$exists"])
        return True

    def count_documents(self, query: dict[str, Any]) -> int:
        return sum(1 for doc in self.docs if self._match(doc, query))

    def aggregate(self, pipeline: list[dict[str, Any]]) -> list[dict[str, Any]]:
        match = pipeline[0].get("$match") or {}
        counts: dict[str, int] = {}
        for doc in self.docs:
            if not self._match(doc, match):
                continue
            status = str(doc.get("status") or "")
            counts[status] = counts.get(status, 0) + 1
        return [{"_id": key, "count": value} for key, value in counts.items()]

    def find(
        self, query: dict[str, Any], projection: dict[str, Any] | None = None
    ) -> _Cursor:
        return _Cursor([doc for doc in self.docs if self._match(doc, query)])

    def update_many(
        self, query: dict[str, Any], update: dict[str, Any]
    ) -> SimpleNamespace:
        self.update_calls.append((query, update))
        matched = 0
        modified = 0
        for doc in self.docs:
            if not self._match(doc, query):
                continue
            matched += 1
            before = dict(doc)
            doc.update(update.get("$set") or {})
            if doc != before:
                modified += 1
        return SimpleNamespace(matched_count=matched, modified_count=modified)


def _docs() -> list[dict[str, Any]]:
    return [
        {"_id": "legacy-1", "status": "accepted", "text": "Legacy recommendation."},
        {"_id": "legacy-2", "status": "pending", "text": "Legacy pending chunk."},
        {
            "_id": "toc-1",
            "status": "accepted",
            "evidenceEligible": False,
            "nonEvidenceType": "toc",
        },
        {
            "_id": "eligible-1",
            "status": "accepted",
            "evidenceEligible": True,
            "nonEvidenceType": None,
        },
    ]


def test_dry_run_reports_counts_and_never_writes() -> None:
    collection = _Collection(_docs())
    lines: list[str] = []
    summary = backfill.run_backfill(collection, apply=False, out=lines.append)
    output = "\n".join(lines)
    assert collection.update_calls == []
    assert summary["total"] == 4
    assert summary["labelled"] == 2
    assert summary["missing"] == 2
    assert summary["byStatus"] == {"accepted": 1, "pending": 1}
    assert summary["applied"] is False
    assert "DRY RUN" in output
    assert "total chunks: 4" in output
    assert "missing evidenceEligible: 2" in output
    assert "Dry run only" in output
    assert "Rollback:" in output
    # Existing labelled non-evidence row is untouched.
    toc = next(doc for doc in collection.docs if doc["_id"] == "toc-1")
    assert toc["evidenceEligible"] is False
    assert toc["nonEvidenceType"] == "toc"


def test_apply_updates_only_unlabelled_chunks_and_writes_rollback(
    tmp_path: Path,
) -> None:
    collection = _Collection(_docs())
    lines: list[str] = []
    rollback = tmp_path / "rollback.json"
    summary = backfill.run_backfill(
        collection, apply=True, rollback_file=rollback, out=lines.append
    )
    output = "\n".join(lines)
    assert len(collection.update_calls) == 1
    query, update = collection.update_calls[0]
    assert query == {"evidenceEligible": {"$exists": False}}
    assert update == {
        "$set": {"evidenceEligible": True, "nonEvidenceType": None}
    }
    assert summary["applied"] is True
    assert summary["matched"] == 2
    assert summary["modified"] == 2
    assert "APPLY" in output
    assert "Applied: matched=2 modified=2" in output
    assert "Rollback manifest written" in output
    assert "Rollback:" in output
    legacy = next(doc for doc in collection.docs if doc["_id"] == "legacy-1")
    assert legacy["evidenceEligible"] is True
    assert legacy["nonEvidenceType"] is None
    toc = next(doc for doc in collection.docs if doc["_id"] == "toc-1")
    assert toc["evidenceEligible"] is False
    assert toc["nonEvidenceType"] == "toc"
    manifest = json.loads(rollback.read_text(encoding="utf-8"))
    assert sorted(manifest["ids"]) == ["legacy-1", "legacy-2"]
    assert manifest["count"] == 2
    assert manifest["update"] == update


def test_apply_with_nothing_missing_does_not_update(tmp_path: Path) -> None:
    collection = _Collection(
        [
            {
                "_id": "eligible-1",
                "status": "accepted",
                "evidenceEligible": True,
                "nonEvidenceType": None,
            }
        ]
    )
    lines: list[str] = []
    summary = backfill.run_backfill(
        collection,
        apply=True,
        rollback_file=tmp_path / "rollback.json",
        out=lines.append,
    )
    assert collection.update_calls == []
    assert summary["missing"] == 0
    assert summary["applied"] is False
    assert "Nothing to backfill" in "\n".join(lines)
    assert not (tmp_path / "rollback.json").exists()


def test_parse_args_defaults_to_dry_run() -> None:
    args = backfill.parse_args([])
    assert args.apply is False
    assert args.dry_run is False
    assert args.collection == "chunks"
