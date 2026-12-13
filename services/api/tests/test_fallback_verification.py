"""Fallback admission must go through the same deterministic checks as the main path."""
from __future__ import annotations

import asyncio

from app.rag import pipeline

CHECK_NAMES = {
    "source",
    "quote",
    "numbers",
    "support",
    "strength",
    "scope",
    "topic",
    "conditional",
}

AUDIT_SOURCE = (
    "Empiric therapy is not recommended for asymptomatic bacteriuria in adults "
    "with indwelling catheters."
)
ON_TOPIC_SOURCE = (
    "Empiric therapy must be started immediately for febrile neutropenia."
)


class NotFoundBackend:
    last_generation_meta: dict = {}

    async def generate(self, prompt: str, max_new_tokens: int = 400) -> str:
        return "NOT_FOUND"


def source(text: str, strength: str = "strong") -> dict:
    return {
        "id": "S1",
        "label": "SCCM 2026",
        "section": "Empiric therapy",
        "page": "3",
        "strength": strength,
        "draft": False,
        "documentType": "guideline",
        "chunkId": "c1",
        "documentId": "d1",
        "workspaceId": "w1",
        "sourceStatus": "final",
        "indexStatus": "indexed",
        "score": 0.9,
        "text": text,
    }


def run_answer(text: str, strength: str = "strong") -> dict:
    problem = {
        "title": "Empiric therapy for febrile neutropenia",
        "queries": ["empiric therapy febrile neutropenia"],
        "facets": [],
        "max_items": 6,
    }
    retrieved = {
        "sources": {"S1": source(text, strength)},
        "queries": problem["queries"],
        "facets": [],
        "missingFacets": [],
        "errored": False,
    }

    async def run() -> dict:
        return await pipeline.answer_problem(
            problem, retrieved, NotFoundBackend(), patient=""
        )

    return asyncio.run(run())


def assert_every_item_has_checks(items: list[dict]) -> None:
    for item in items:
        checks = item.get("checks")
        assert isinstance(checks, dict) and checks, (
            f"answer item has no check results: {item.get('quote')!r}"
        )
        assert CHECK_NAMES <= checks.keys(), checks
        assert all(isinstance(value, list) for value in checks.values()), checks


def test_empiric_fallback_does_not_admit_an_off_condition_sentence():
    """Audit P0-4 repro: a negated bacteriuria sentence is not an answer."""
    problem = run_answer(AUDIT_SOURCE)

    assert problem["items"] == []
    assert problem["status"] == "unverified"
    assert problem["notCoveredReason"] == "no_verified_quote"
    assert problem["unverified"]
    assert_every_item_has_checks(problem["unverified"])


def test_fallback_that_fails_the_verifier_becomes_not_covered():
    """A source sentence that fails verification must not be admitted."""
    problem = run_answer(ON_TOPIC_SOURCE, strength="weak")

    assert problem["items"] == []
    assert problem["status"] == "unverified"
    assert problem["notCoveredReason"] == "no_verified_quote"
    assert any(
        "stronger than the source" in issue
        for item in problem["unverified"]
        for issue in item.get("issues") or []
    )
    assert_every_item_has_checks(problem["unverified"])


def test_admitted_answer_items_record_the_checks_that_passed():
    problem = run_answer(
        "In adults with febrile neutropenia, empiric therapy with piperacillin "
        "and tazobactam is recommended."
    )

    assert problem["status"] == "ok"
    assert problem["items"]
    assert_every_item_has_checks(problem["items"])
