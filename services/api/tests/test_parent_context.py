"""Synthetic Phase C3 tests: parent context for drafter/judge, verifier scope."""
from __future__ import annotations

import asyncio
import json
from typing import Any

from app.rag import pipeline, semantic_gate


def _source(
    text: str = "Use norepinephrine for septic shock.",
    *,
    parent_text: str = "",
    source_id: str = "S1",
) -> dict[str, Any]:
    return {
        "id": source_id,
        "label": "SCCM 2026 (FINAL)",
        "section": "Shock",
        "page": "3",
        "strength": "strong",
        "draft": False,
        "documentType": "guideline",
        "chunkId": "c1",
        "documentId": "d1",
        "workspaceId": "w1",
        "sourceStatus": "final",
        "indexStatus": "indexed",
        "score": 0.9,
        "text": text,
        "parentText": parent_text,
    }


class _CaptureBackend:
    last_generation_meta: dict[str, Any] = {}

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    async def generate(self, prompt: str, max_new_tokens: int = 400) -> str:
        self.prompts.append(prompt)
        return self.reply


def _problem() -> dict[str, Any]:
    return {
        "title": "septic shock",
        "queries": ["septic shock"],
        "facets": [],
        "max_items": 6,
    }


def _retrieved(
    sources: dict[str, dict[str, Any]], trace: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    return {
        "sources": sources,
        "queries": ["septic shock"],
        "facets": [],
        "missingFacets": [],
        "errored": False,
        "retrievalTrace": trace or [],
    }


def test_allocate_parent_context_respects_budget_and_switch() -> None:
    sources = {
        "S1": _source("child one", parent_text="P" * 300),
        "S2": _source("child two", parent_text="Q" * 30, source_id="S2"),
    }
    # "P"*300 estimates at 100 tokens, "Q"*30 at 10 tokens.
    allocated = pipeline.allocate_parent_context(
        sources, enabled=True, budget_tokens=50
    )
    assert "S1" not in allocated
    assert allocated["S2"] == "Q" * 30
    both = pipeline.allocate_parent_context(
        sources, enabled=True, budget_tokens=200
    )
    assert set(both) == {"S1", "S2"}
    assert pipeline.allocate_parent_context(
        sources, enabled=False, budget_tokens=1000
    ) == {}
    same = {
        "S1": _source("Same text.", parent_text="Same text."),
    }
    assert pipeline.allocate_parent_context(
        same, enabled=True, budget_tokens=1000
    ) == {}


def test_context_text_tags_parent_block_as_non_citable() -> None:
    source = _source("Use norepinephrine for septic shock.", parent_text="Parent section text.")
    plain = pipeline.context_text({"S1": _source("Child text.")})
    assert plain == "[S1] SCCM 2026 (FINAL) | Shock | p.3 | strong\nChild text.\n"
    with_parent = pipeline.context_text({"S1": source}, {"S1": "Parent section text."})
    assert with_parent.index("Use norepinephrine") < with_parent.index("CONTEXT ONLY")
    assert "[CONTEXT ONLY — S1 surrounding section, not citable evidence]" in with_parent
    assert "Parent section text." in with_parent
    no_parent = pipeline.context_text({"S1": source}, {})
    assert "CONTEXT ONLY" not in no_parent


def test_answer_prompt_documents_context_only_rule() -> None:
    assert "CONTEXT ONLY block" in pipeline.ANSWER_PROMPT
    assert "never copy a QUOTE from it" in pipeline.ANSWER_PROMPT
    assert "contextOnly" in semantic_gate.GATE_PROMPT
    assert "NOT citable evidence" in semantic_gate.GATE_PROMPT


def test_drafter_receives_parent_context_but_citation_stays_child(
    monkeypatch: Any,
) -> None:
    # C4 default is parent expansion off; this test exercises the enabled path.
    monkeypatch.setattr(pipeline, "_parent_expansion_settings", lambda: (True, 800))
    parent = "Surrounding section: vasopressors are first-line in septic shock."
    reply = (
        "SOURCE: S1\n"
        "RECOMMENDATION: Use norepinephrine for septic shock.\n"
        "QUOTE: Use norepinephrine for septic shock."
    )
    backend = _CaptureBackend(reply)
    result = asyncio.run(
        pipeline.answer_problem(
            _problem(),
            _retrieved({"S1": _source(parent_text=parent)}),
            backend,
            patient="",
        )
    )
    assert result["items"], result["unverified"]
    prompt = backend.prompts[0]
    assert "CONTEXT ONLY — S1 surrounding section, not citable evidence" in prompt
    assert parent in prompt
    item = result["items"][0]
    assert item["contextOnly"] == parent
    assert item["citation"]["chunkId"] == "c1"
    assert "parentText" not in item["citation"]
    assert "parent_text" not in item["citation"]
    assert result["sources"][0]["chunkId"] == "c1"
    assert "parentText" not in result["sources"][0]


def test_verifier_quote_check_stays_scoped_to_child_text() -> None:
    source = {
        "id": "S1",
        "text": "Child unit text only.",
        "strength": "strong",
        "parentText": "Ceftriaxone 2 g IV is recommended for severe infection.",
    }
    item = {
        "tag": "S1",
        "rec": "Ceftriaxone 2 g IV is recommended for severe infection.",
        "quote": "Ceftriaxone 2 g IV is recommended",
    }
    checks = pipeline.verify_item_checks(item, {"S1": source})
    assert checks["quote"], checks
    assert "quote not found in the cited source" in checks["quote"]
    assert pipeline.verify_item(item, {"S1": source})


def test_semantic_gate_payload_includes_context_only_when_present() -> None:
    backend = _CaptureBackend(
        json.dumps(
            {
                "decisions": [
                    {"id": "P0-I0", "entails": True, "reason": "ok"},
                    {"id": "P0-I1", "entails": True, "reason": "ok"},
                ]
            }
        )
    )
    long_parent = "x" * 2000
    problems = [
        {
            "title": "Problem",
            "items": [
                {
                    "recommendation": "Use norepinephrine.",
                    "quote": "Use norepinephrine.",
                    "contextOnly": "Parent section text.",
                },
                {
                    "recommendation": "Give fluids.",
                    "quote": "Give fluids.",
                    "contextOnly": long_parent,
                },
                {
                    "recommendation": "Monitor lactate.",
                    "quote": "Monitor lactate.",
                },
            ],
            "unverified": [],
            "status": "ok",
            "missingFacets": [],
            "diagnostic": False,
        }
    ]
    result = asyncio.run(semantic_gate.run_semantic_gate(problems, backend))
    assert result["checked"] == 3
    assert result["rejected"] == 0
    prompt = backend.prompts[0]
    assert '"contextOnly": "Parent section text."' in prompt
    assert "NOT citable evidence" in prompt
    assert prompt.count('"contextOnly"') == 2
    assert "x" * 1200 in prompt
    assert "x" * 1201 not in prompt


def test_semantic_gate_caps_total_context_only_chars() -> None:
    backend = _CaptureBackend('{"decisions":[]}')
    items = [
        {
            "recommendation": f"Item {index}.",
            "quote": f"Item {index}.",
            "contextOnly": letter * 2000,
        }
        for index, letter in enumerate("abcd")
    ]
    problems = [
        {
            "title": "Problem",
            "items": items,
            "unverified": [],
            "status": "ok",
            "missingFacets": [],
            "diagnostic": False,
        }
    ]
    asyncio.run(semantic_gate.run_semantic_gate(problems, backend))
    prompt = backend.prompts[0]
    assert prompt.count('"contextOnly"') == 3
    assert "a" * 1200 in prompt
    assert "b" * 1200 in prompt
    assert "c" * 600 in prompt
    assert "c" * 601 not in prompt
    assert "d" * 10 not in prompt


def test_retrieve_problem_and_answer_problem_propagate_retrieval_trace() -> None:
    trace = {
        "query": "septic shock",
        "stages": {
            "vector": {
                "candidates": [{"id": "c1", "score": 0.9}],
                "dropped": [],
            }
        },
    }

    class _TraceBackend:
        async def retrieve(self, query: str) -> dict[str, Any]:
            return {
                "chunks": [
                    {
                        "text": "Use norepinephrine for septic shock.",
                        "rerank_score": 0.9,
                        "section": "Shock",
                        "page": 3,
                        "chunk_id": "c1",
                    }
                ],
                "context": "",
                "trace": trace,
            }

    problem = {
        "title": "septic shock",
        "queries": ["septic shock"],
        "facets": [
            {"name": "treatment", "query": "septic shock", "required": True}
        ],
    }
    ret = asyncio.run(
        pipeline.retrieve_problem(problem, _TraceBackend(), max_chunks=8, min_score=0.0)
    )
    assert ret["retrievalTrace"]
    first = ret["retrievalTrace"][0]
    assert first["facet"] == "treatment"
    assert first["phase"] == "facet"
    assert first["stages"]["vector"]["candidates"][0]["id"] == "c1"

    class _NotFoundBackend:
        last_generation_meta: dict[str, Any] = {}

        async def generate(self, prompt: str, max_new_tokens: int = 400) -> str:
            return "NOT_FOUND"

    answer = asyncio.run(
        pipeline.answer_problem(
            problem, ret, _NotFoundBackend(), patient=""
        )
    )
    assert answer["retrievalTrace"] == ret["retrievalTrace"]
