"""Score the live pipeline against a gold set.

Each case runs through the real API (retrieval, LLM plan, verification and
summary) and is checked for problem coverage, forbidden topics, verified
evidence and citations. Use it to compare retrieval configurations, for
example after toggling HYBRID_SEARCH_ENABLED and restarting the API.

Example:
    python scripts/evaluate.py
    python scripts/evaluate.py --gold docs/gold-set.json --tag malaria
    python scripts/evaluate.py --provider external --output eval-hybrid.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import httpx

DEFAULT_GOLD = Path(__file__).resolve().parents[1] / "docs" / "gold-set.json"


def login(client: httpx.Client, email: str, password: str) -> None:
    response = client.post("/auth/login", json={"email": email, "password": password})
    if response.status_code >= 400:
        client.post(
            "/auth/register",
            json={
                "email": email,
                "password": password,
                "name": "Evaluation",
                "workspaceName": "Evaluation",
            },
        )
        response = client.post(
            "/auth/login", json={"email": email, "password": password}
        )
    response.raise_for_status()
    client.headers["Authorization"] = f"Bearer {response.json()['accessToken']}"


def find_workspace(client: httpx.Client, name_or_id: str) -> str:
    response = client.get("/workspaces")
    response.raise_for_status()
    for workspace in response.json():
        if workspace["id"] == name_or_id or workspace["name"] == name_or_id:
            return str(workspace["id"])
    raise SystemExit(f"Workspace not found: {name_or_id}")


def wait_run(client: httpx.Client, workspace_id: str, run_id: str, timeout: float) -> dict[str, Any]:
    deadline = time.time() + timeout
    last: dict[str, Any] = {}
    while time.time() < deadline:
        response = client.get(f"/workspaces/{workspace_id}/analyze/{run_id}")
        response.raise_for_status()
        last = response.json()
        if last.get("status") in {"done", "failed"}:
            return last
        time.sleep(2)
    raise TimeoutError(f"Run {run_id} did not finish in {timeout}s (last={last.get('status')})")


def score_case(case: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
    result = run.get("result") or {}
    problems = result.get("problems") or []
    titles = [str(problem.get("title") or "") for problem in problems]
    combined = " ".join(titles).lower()
    must = [str(term).lower() for term in case.get("must_include_problems") or []]
    forbidden = [str(term).lower() for term in case.get("must_not_include_problems") or []]
    covered = [
        problem
        for problem in problems
        if problem.get("status") == "ok" and (problem.get("items") or [])
    ]
    expect_answer = bool(case.get("expect_answer", True))

    checks = {
        "run_done": run.get("status") == "done",
        "must_topics": all(term in combined for term in must),
        "forbidden_topics": not any(term in combined for term in forbidden),
        "summary": bool(result.get("summary")),
        "answer_expectation": bool(covered) if expect_answer else not covered,
        "not_covered_reported": (
            bool(result.get("not_covered")) if not expect_answer else True
        ),
        "citations": (
            all(
                item.get("citation", {}).get("id")
                for problem in covered
                for item in problem.get("items") or []
            )
            if expect_answer
            else True
        ),
    }
    return {
        "id": case.get("id"),
        "passed": all(checks.values()),
        "checks": checks,
        "titles": titles,
        "coveredProblems": len(covered),
        "notCovered": result.get("not_covered") or [],
        "summarySource": result.get("summary_source"),
        "seconds": (run.get("timings") or {}).get("seconds"),
        "error": run.get("error"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000/api/v1")
    parser.add_argument("--email", default="demo@clinicalrag.app")
    parser.add_argument("--password", default="DemoPass123!")
    parser.add_argument("--workspace", default="Live Verification Demo")
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--provider", choices=["colab", "external"], default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    gold = json.loads(args.gold.read_text(encoding="utf-8"))
    cases = gold.get("cases") if isinstance(gold, dict) else gold
    if args.tag:
        cases = [case for case in cases if args.tag in (case.get("tags") or [])]
    if not cases:
        raise SystemExit("No gold cases selected")

    with httpx.Client(base_url=args.base_url, timeout=60) as client:
        login(client, args.email, args.password)
        workspace_id = find_workspace(client, args.workspace)

        health: dict[str, Any] = {}
        try:
            response = client.get(f"/workspaces/{workspace_id}/admin/data-health")
            health = response.json()
        except Exception:
            pass

        results: list[dict[str, Any]] = []
        for case in cases:
            payload: dict[str, Any] = {"message": case["question"]}
            if args.provider:
                payload["provider"] = args.provider
            if args.model:
                payload["model"] = args.model
            response = client.post(
                f"/workspaces/{workspace_id}/analyze", json=payload
            )
            response.raise_for_status()
            run_id = response.json()["runId"]
            run = wait_run(client, workspace_id, run_id, args.timeout)
            score = score_case(case, run)
            results.append(score)
            print(
                f"{'PASS' if score['passed'] else 'FAIL'}  {score['id']:<28} "
                f"{score['coveredProblems']} covered, "
                f"summary={score['summarySource']}, {score['seconds']}s"
            )
            failed = [name for name, ok in score["checks"].items() if not ok]
            if failed:
                print(f"      failed checks: {', '.join(failed)}")
                print(f"      titles: {score['titles']}")
                if score["error"]:
                    print(f"      error: {score['error']}")

    passed = sum(1 for score in results if score["passed"])
    report = {
        "baseUrl": args.base_url,
        "workspaceId": workspace_id,
        "hybridSearch": health.get("hybridSearch"),
        "vectorIndex": health.get("vectorIndex"),
        "textIndex": health.get("textIndex"),
        "provider": args.provider,
        "model": args.model,
        "cases": results,
        "passed": passed,
        "total": len(results),
        "passRate": round(passed / len(results), 4),
    }
    print(f"\n{passed}/{len(results)} cases passed ({report['passRate'] * 100:.0f}%)")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
