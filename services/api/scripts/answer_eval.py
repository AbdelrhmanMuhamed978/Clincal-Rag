"""Run answer-level evaluation against a live workspace and gold set.

Scores claim recall, evidence coverage and citation precision, i.e. whether the
answer states the expected claims and cites chunks that actually contain the
supporting evidence.

Usage (inside the api container):
    python scripts/answer_eval.py --workspace <id> --gold scripts/gold/intra_abdominal_answers.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.config import get_settings  # noqa: E402
from app.db.mongo import get_db  # noqa: E402
from app.rag import answer_evaluation, model_registry, pipeline  # noqa: E402
from app.repositories import content  # noqa: E402
from app.services.analysis import (  # noqa: E402
    AnalysisBackend,
    AtlasRetriever,
    resolve_inference_choice,
)
from app.services.inference import get_inference_service  # noqa: E402

DEFAULT_GOLD = os.path.join(
    os.path.dirname(__file__), "gold", "intra_abdominal_answers.json"
)


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", default="", help="Workspace id (default: first)")
    parser.add_argument("--gold", default=DEFAULT_GOLD)
    parser.add_argument("--out", default="", help="Write the full report to this JSON file")
    parser.add_argument("--json", action="store_true", help="Print JSON only")
    parser.add_argument("--provider", help="Override the workspace provider")
    parser.add_argument("--model", help="Override the workspace model")
    parser.add_argument(
        "--pace",
        type=float,
        default=30.0,
        help="Seconds to wait between cases (free-tier token limits)",
    )
    parser.add_argument(
        "--retries", type=int, default=5, help="Retries when the provider is rate limited"
    )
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

    settings = get_settings()
    inference = get_inference_service()
    provider, model_id = await resolve_inference_choice(
        db, workspace_id=workspace_id, provider=args.provider, model=args.model
    )
    try:
        profile = await model_registry.get_model(settings, model_id, provider=provider)
    except ValueError:
        profile = model_registry.colab_profile(settings)
    retriever = AtlasRetriever(
        db=db,
        inference=inference,
        workspace_id=workspace_id,
        include_draft=False,
        min_score=0.0,
        top_k=10,
    )
    backend = AnalysisBackend(
        retriever=retriever,
        inference=inference,
        provider=provider,
        model=profile.id,
    )

    async def runner(case: dict) -> dict:
        for attempt in range(args.retries + 1):
            try:
                return await run_case(case)
            except Exception as exc:
                message = str(exc).lower()
                limited = "429" in message or "rate limit" in message
                if not limited or attempt == args.retries:
                    raise
                wait = args.pace * (attempt + 1)
                print(
                    f"  rate limited on {case.get('id')}; waiting {wait:.0f}s",
                    file=sys.stderr,
                    flush=True,
                )
                await asyncio.sleep(wait)
        raise RuntimeError("unreachable")

    async def run_case(case: dict) -> dict:
        question = str(case.get("question") or case.get("query") or "")
        problem = {
            "title": pipeline.short_title(question, 140),
            "query": question,
            "queries": [question],
            "facets": [],
            "max_items": 6,
        }
        retrieval = await pipeline.retrieve_problem(problem, backend, 10, 0.30)
        answer_message = await pipeline.answer_problem(
            problem,
            retrieval,
            backend,
            "No structured case snapshot in evaluation mode.",
        )
        citations = pipeline.assign_run_citations([answer_message])
        fields = await pipeline.compose_answer(
            [answer_message], None, backend, case_mode=False, patient_context=""
        )
        chunk_texts: dict[str, str] = {}
        for citation in citations:
            chunk_id = citation.get("chunkId")
            if not chunk_id:
                continue
            chunk = await content.get_chunk(db, workspace_id, str(chunk_id))
            if chunk:
                chunk_texts[str(chunk_id)] = str(chunk.get("text") or "")
        return {
            "answer": fields.get("answer") or {},
            "citations": citations,
            "chunkTexts": chunk_texts,
        }

    started = False

    async def paced(case: dict) -> dict:
        nonlocal started
        if started and args.pace:
            await asyncio.sleep(args.pace)
        started = True
        return await runner(case)

    report = await answer_evaluation.evaluate_answers(paced, cases)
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
        f"failed={report['failedCases']}"
    )
    print(
        "claimRecall={claimRecall} evidenceCoverage={evidenceCoverage} "
        "citationPrecision={citationPrecision} "
        "expectedCitationRecall={expectedCitationRecall}".format(
            **{
                key: "n/a" if value is None else f"{value:.3f}"
                for key, value in metrics.items()
            }
        )
    )
    print()
    print(f"{'case':<24} {'claim':>6} {'evid':>6} {'citP':>6} missing claims")
    for item in report["results"]:
        if item.get("error"):
            print(f"{str(item.get('id')):<24} ERROR {item['error']}")
            continue

        def fmt(value: float | None) -> str:
            return "  -  " if value is None else f"{value:>5.2f}"

        print(
            f"{str(item.get('id')):<24} {fmt(item.get('claimRecall'))} "
            f"{fmt(item.get('evidenceCoverage'))} {fmt(item.get('citationPrecision'))} "
            f"{', '.join(item.get('missingClaims') or [])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))