"""Backfill evidence-eligibility labels on legacy chunks (dry-run by default).

Chunks written before Task 3 have no ``evidenceEligible`` field. Retrieval now
filters on an explicit ``evidenceEligible: true`` (it never relies on ``$ne``
matching missing fields in Atlas), so legacy chunks must be labelled before
NON_EVIDENCE_POLICY=exclude is enabled.

Usage:
    python scripts/evidence_backfill.py                 # dry run (default)
    python scripts/evidence_backfill.py --apply         # print plan, then update

Only chunks that lack the ``evidenceEligible`` field are touched. The update
sets ``evidenceEligible=true`` and ``nonEvidenceType=null``. ``--apply`` prints
the plan first, writes a rollback manifest of affected ``_id`` values, and
prints rollback instructions. No other fields are modified.
"""
from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_MONGO_URI = (
    "mongodb://root:change-me@localhost:27017/"
    "?authSource=admin&directConnection=true"
)
MISSING_FILTER: dict[str, Any] = {"evidenceEligible": {"$exists": False}}
BACKFILL_UPDATE: dict[str, Any] = {
    "$set": {"evidenceEligible": True, "nonEvidenceType": None}
}
ROLLBACK_NOTE = (
    "Rollback: --apply writes a manifest of affected _id values. To revert, run:\n"
    '  db.chunks.update_many({"_id": {"$in": <manifest ids>}},\n'
    '    {"$unset": {"evidenceEligible": "", "nonEvidenceType": ""}})'
)


def _count_by_status(collection: Any) -> dict[str, int]:
    rows = collection.aggregate(
        [
            {"$match": MISSING_FILTER},
            {"$group": {"_id": "$status", "count": {"$sum": 1}}},
            {"$sort": {"count": -1}},
        ]
    )
    return {
        str(row.get("_id")): int(row.get("count") or 0)
        for row in rows
    }


def _affected_ids(collection: Any) -> list[str]:
    return [
        str(doc["_id"])
        for doc in collection.find(MISSING_FILTER, {"_id": 1})
    ]


def run_backfill(
    collection: Any,
    *,
    apply: bool = False,
    rollback_file: Path | None = None,
    out: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Print the plan and optionally apply the backfill. Never touches other fields."""
    total = int(collection.count_documents({}))
    missing = int(collection.count_documents(MISSING_FILTER))
    labelled = total - missing
    by_status = _count_by_status(collection)
    mode = "APPLY" if apply else "DRY RUN"
    out(f"Evidence eligibility backfill plan ({mode})")
    out(f"  total chunks: {total}")
    out(f"  already labelled: {labelled}")
    out(f"  missing evidenceEligible: {missing}")
    out(f"  missing by status: {json.dumps(by_status, sort_keys=True)}")
    out(f"  filter: {json.dumps(MISSING_FILTER, sort_keys=True)}")
    out(f"  update: {json.dumps(BACKFILL_UPDATE, sort_keys=True)}")
    summary: dict[str, Any] = {
        "total": total,
        "labelled": labelled,
        "missing": missing,
        "byStatus": by_status,
        "applied": False,
        "matched": 0,
        "modified": 0,
        "rollbackFile": None,
    }
    if not apply:
        out("Dry run only: no documents were modified. Re-run with --apply to execute.")
        out(ROLLBACK_NOTE)
        return summary

    if missing == 0:
        out("Nothing to backfill: every chunk already has evidenceEligible.")
        out(ROLLBACK_NOTE)
        return summary

    affected_ids = _affected_ids(collection)
    result = collection.update_many(MISSING_FILTER, BACKFILL_UPDATE)
    matched = int(getattr(result, "matched_count", 0) or 0)
    modified = int(getattr(result, "modified_count", 0) or 0)
    out(f"Applied: matched={matched} modified={modified}")
    summary.update(
        {"applied": True, "matched": matched, "modified": modified}
    )
    if rollback_file is not None:
        manifest = {
            "generatedAt": datetime.now(UTC).isoformat(),
            "filter": MISSING_FILTER,
            "update": BACKFILL_UPDATE,
            "count": len(affected_ids),
            "ids": affected_ids,
        }
        rollback_file.parent.mkdir(parents=True, exist_ok=True)
        rollback_file.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        summary["rollbackFile"] = str(rollback_file)
        out(f"Rollback manifest written: {rollback_file} ({len(affected_ids)} ids)")
    out(ROLLBACK_NOTE)
    return summary


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Backfill evidenceEligible=true and nonEvidenceType=null on legacy "
            "chunks that lack evidenceEligible (dry-run by default)."
        )
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--apply",
        action="store_true",
        help="execute the update after printing the plan",
    )
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="report counts only (default when neither flag is given)",
    )
    parser.add_argument(
        "--uri",
        default=os.getenv("MONGODB_URI", DEFAULT_MONGO_URI),
        help="MongoDB URI (default: MONGODB_URI)",
    )
    parser.add_argument(
        "--db",
        default=os.getenv("MONGODB_DB", "clinical_rag"),
        help="database name (default: MONGODB_DB or clinical_rag)",
    )
    parser.add_argument("--collection", default="chunks")
    parser.add_argument(
        "--rollback-file",
        default="evidence_backfill_rollback.json",
        help="manifest of affected ids written by --apply",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    apply = bool(args.apply and not args.dry_run)
    from pymongo import MongoClient

    client = MongoClient(args.uri, serverSelectionTimeoutMS=5000)
    try:
        collection = client[args.db][args.collection]
        print(f"Target: db={args.db} collection={args.collection}")
        run_backfill(
            collection,
            apply=apply,
            rollback_file=Path(args.rollback_file) if apply else None,
        )
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
