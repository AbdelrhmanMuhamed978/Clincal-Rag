"""Query planning: the LLM decides how many queries it needs (1..user max)."""
from __future__ import annotations

import asyncio
import json

import pytest
from pydantic import ValidationError

from app.models.schemas import AnalyzeIn, ApprovedProblem
from app.rag import pipeline


class _Backend:
    def __init__(self, raw: str) -> None:
        self.raw = raw

    async def generate(self, prompt: str, max_new_tokens: int = 400) -> str:
        return self.raw


def test_question_plan_uses_only_llm_queries_when_available() -> None:
    raw = json.dumps(
        {
            "queries": [
                "septic shock first-line vasopressor",
                "norepinephrine dose septic shock",
            ],
            "facets": [
                {"name": "treatment", "query": "septic shock first-line vasopressor", "required": True},
                {"name": "dosing", "query": "norepinephrine dose septic shock", "required": False},
            ],
        }
    )
    plan, debug = asyncio.run(
        pipeline.question_plan(
            "Initial management of septic shock in adults",
            _Backend(raw),
            max_queries=6,
        )
    )
    assert len(plan) == 1
    assert len(plan[0]["queries"]) == 2, "no deterministic padding beyond the LLM choice"
    assert plan[0]["queries"] == [
        "septic shock first-line vasopressor",
        "norepinephrine dose septic shock",
    ]
    assert debug["llm_queries"] == 2
    assert debug["fallback_used"] is False


def test_question_plan_falls_back_deterministically_when_llm_empty() -> None:
    plan, debug = asyncio.run(
        pipeline.question_plan(
            "Initial management of septic shock in adults",
            _Backend(""),
            max_queries=3,
        )
    )
    assert plan and plan[0]["queries"]
    assert len(plan[0]["queries"]) <= 3
    assert debug["llm_queries"] == 0
    assert debug["fallback_used"] is True


def test_question_plan_caps_llm_queries_at_max() -> None:
    raw = json.dumps({"queries": [f"query number {i}" for i in range(1, 9)]})
    plan, _ = asyncio.run(
        pipeline.question_plan(
            "Initial management of septic shock in adults",
            _Backend(raw),
            max_queries=3,
        )
    )
    assert len(plan[0]["queries"]) == 3


def test_merge_plan_does_not_pad_llm_queries_with_rules_and_respects_max() -> None:
    llm = [
        {
            "title": "Community-acquired pneumonia",
            "queries": ["cap empiric antibiotics", "cap severity"],
            "facets": [],
        }
    ]
    rules = [
        {
            "title": "Community-acquired pneumonia",
            "queries": ["rule query one", "rule query two"],
            "facets": [],
        }
    ]
    merged = pipeline._merge_plan([], llm, rules, 8, max_queries=4)
    assert len(merged) == 1
    assert merged[0]["queries"] == ["cap empiric antibiotics", "cap severity"]

    explicit = [
        {
            "title": "Community-acquired pneumonia",
            "queries": ["explicit query 1", "explicit query 2"],
            "facets": [],
        }
    ]
    merged_capped = pipeline._merge_plan(explicit, llm, [], 8, max_queries=3)
    assert len(merged_capped) == 1
    assert len(merged_capped[0]["queries"]) <= 3


def test_analyze_request_max_queries_bounds() -> None:
    assert AnalyzeIn(message="q", maxQueries=7).maxQueries == 7
    assert AnalyzeIn(message="q").maxQueries is None
    with pytest.raises(ValidationError):
        AnalyzeIn(message="q", maxQueries=0)
    with pytest.raises(ValidationError):
        AnalyzeIn(message="q", maxQueries=21)

def test_approved_plan_schema_and_gender_identity_removed() -> None:
    body = AnalyzeIn(
        message="q",
        approvedPlan=[{"title": "Septic shock", "queries": ["query one"]}],
    )
    assert body.approvedPlan and body.approvedPlan[0].title == "Septic shock"
    assert body.approvedPlan[0].queries == ["query one"]
    with pytest.raises(ValidationError):
        ApprovedProblem(title="P", queries=[])
    from app.rag.case_snapshot import PatientSnapshot

    assert "genderIdentity" not in PatientSnapshot.model_fields
    patient = PatientSnapshot.model_validate({"label": "P", "genderIdentity": "woman"})
    assert "genderIdentity" not in patient.model_dump()

