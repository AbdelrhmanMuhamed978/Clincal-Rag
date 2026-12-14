"""Semantic-gate failures must be visible, not silently skipped (P2-3)."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from app.rag import pipeline, semantic_gate

CHUNK = (
    "In adults with septic shock, we recommend norepinephrine as the first-line agent over dopamine."
)
ANSWER = (
    "SOURCE: S1\n"
    "RECOMMENDATION: Norepinephrine is recommended as the first-line agent in adults with septic shock.\n"
    "QUOTE: we recommend norepinephrine as the first-line agent"
)
GATE_MARKER = "independent clinical entailment reviewer"


class BaseBackend:
    async def retrieve(self, query: str) -> dict[str, Any]:
        return {
            "context": CHUNK,
            "chunks": [
                {
                    "chunk_id": "c1",
                    "society": "SCCM",
                    "year": "2026",
                    "status": "final",
                    "section": "Shock",
                    "page": "3",
                    "strength": "strong",
                    "text": CHUNK,
                    "rerank_score": 0.91,
                }
            ],
        }

    async def generate(self, prompt: str, max_new_tokens: int = 400) -> str:
        if "Rewrite the clinician's message" in prompt:
            return "norepinephrine septic shock first line"
        return ANSWER


async def _run(backend: Any) -> dict[str, Any]:
    async def emit(message: str) -> None:
        return None

    return await pipeline.analyze("vasopressors in septic shock", backend, emit)


def _failing_gate_backend(error: BaseException) -> BaseBackend:
    backend = BaseBackend()

    async def generate(prompt: str, max_new_tokens: int = 400) -> str:
        if GATE_MARKER in prompt:
            raise error
        return await BaseBackend.generate(backend, prompt, max_new_tokens)

    backend.generate = generate  # type: ignore[method-assign]
    return backend


def test_gate_error_degrades_the_answer_with_the_exact_warning():
    result = asyncio.run(_run(_failing_gate_backend(RuntimeError("judge unavailable"))))

    assert result["degraded"] is True
    assert "semantic check not applied to 1 items" in result["warnings"]
    # The gate may only reject; its failure never removes verified items.
    assert len(result["problems"][0]["items"]) == 1


def test_gate_timeout_degrades_the_answer_with_the_exact_warning():
    result = asyncio.run(_run(_failing_gate_backend(TimeoutError())))

    assert result["degraded"] is True
    assert "semantic check not applied to 1 items" in result["warnings"]


def test_item_cap_is_reported_by_the_gate(monkeypatch):
    problems = [
        {
            "title": "Problem",
            "items": [
                {"recommendation": f"Use option {index}.", "quote": f"quote {index}"}
                for index in range(semantic_gate.MAX_ITEMS + 1)
            ],
            "unverified": [],
            "status": "ok",
            "missingFacets": [],
            "diagnostic": False,
        }
    ]

    class Backend:
        async def generate(self, prompt: str, max_new_tokens: int = 900) -> str:
            return '{"decisions": []}'

    monkeypatch.setattr(
        semantic_gate,
        "get_settings",
        lambda: SimpleNamespace(semantic_gate_enabled=True),
    )
    result = asyncio.run(semantic_gate.run_semantic_gate(problems, Backend()))

    assert result["total"] == semantic_gate.MAX_ITEMS + 1
    assert result["checked"] == semantic_gate.MAX_ITEMS
    assert result["skipped"] == 1
    assert (
        semantic_gate.not_applied_warning(result)
        == "semantic check not applied to 1 items"
    )


def test_item_cap_marks_the_analyzed_answer_degraded(monkeypatch):
    async def capped_gate(problems: list[dict], backend: Any) -> dict:
        return {
            "enabled": True,
            "checked": 30,
            "rejected": 0,
            "total": 31,
            "skipped": 1,
        }

    monkeypatch.setattr(pipeline.SG, "run_semantic_gate", capped_gate)
    result = asyncio.run(_run(BaseBackend()))

    assert result["degraded"] is True
    assert "semantic check not applied to 1 items" in result["warnings"]


@pytest.mark.parametrize("skipped", [0, 2])
def test_not_applied_warning_is_absent_or_counts_items(skipped):
    result = {"skipped": skipped}
    if skipped:
        assert (
            semantic_gate.not_applied_warning(result)
            == f"semantic check not applied to {skipped} items"
        )
    else:
        assert semantic_gate.not_applied_warning(result) is None
