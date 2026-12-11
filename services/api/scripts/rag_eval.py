"""Run retrieval evaluation against a live workspace and gold set.

Usage (inside the api container or the services/api venv):
    python scripts/rag_eval.py --workspace <id> --gold scripts/gold/intra_abdominal.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.db.mongo import get_db  # noqa: E402
from app.rag import evaluation  # noqa: E402
from app.services.analysis import AtlasRetriever  # noqa: E402
from app.services.inference import get_inference_service  # noqa: E402

DEFAULT_GOLD = os.path.join(os.path.dirname(__file__), "gold", "intra_abdominal.json")


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", default="", help="Workspace id (default: first)")
    parser.add_argument("--gold", default=DEFAULT_GOLD)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--out", default="", help="Write the full report to this JSON file")
    parser.add_argument("--json", action="store_true", help="Print JSON only")
    args = parser.parse_args()

    db = get_db()
    workspace_id = args.workspace
    if not workspace_id:
        workspace = await db.workspaces.find_one({})
        if not workspace:
            print("No workspace found", file=sys.stderr)
            return 2
        workspace_id = str(workspace["_id"])

    with open(args.gold, encoding="utf-8") as handle:
        gold = json.load(handle)
    if isinstance(gold, dict):
        cases = gold.get("cases") or []
    elif isinstance(gold, list):
        cases = gold
    else:
        cases = []
    if not cases:
        print("Gold set has no cases", file=sys.stderr)
        return 2

    retriever = AtlasRetriever(
        db=db,
        inference=get_inference_service(),
        workspace_id=workspace_id,
        include_draft=False,
        min_score=0.0,
        top_k=min(max(args.k, 1), 20),
    )
    report = await evaluation.evaluate_retrieval(retriever, cases, k=args.k)
    report["workspaceId"] = workspace_id
    report["goldSet"] = gold.get("name") if isinstance(gold, dict) else None

    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    metrics = report["metrics"]
    print(f"Workspace {workspace_id} · {report.get('goldSet') or args.gold}")
    print(
        f"cases={report['cases']} scored={report['scoredCases']} "
        f"failed={report['failedCases']} k={report['k']} latency={report['latencyMs']}ms"
    )
    print(
        "recall={recall:.3f} precision={precision:.3f} "
        "microPrecision={microPrecision:.3f} mrr={reciprocalRank:.3f} "
        "hitRate={hitRate:.3f}".format(**metrics)
    )
    print()
    print(f"{'case':<24} {'rec':>5} {'prec':>6} {'rr':>5} {'ms':>6} missing")
    for item in report["results"]:
        if item.get("error"):
            print(f"{str(item.get('id')):<24} ERROR {item['error']}")
            continue
        print(
            f"{str(item.get('id')):<24} {item['recall']:>5.2f} {item['precision']:>6.2f} "
            f"{item['reciprocalRank']:>5.2f} {item['latencyMs']:>6} "
            f"{', '.join(item.get('missingPhrases') or [])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))