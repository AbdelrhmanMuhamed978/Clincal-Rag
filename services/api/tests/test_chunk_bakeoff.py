"""Synthetic tests for scripts/chunk_bakeoff.py (Phase C4)."""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.rag import chunker

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "chunk_bakeoff.py"
AUDIT_SCRIPT = ROOT / "scripts" / "chunk_audit.py"
GOLD_FILE = ROOT / "docs" / "chunking" / "bakeoff_gold.json"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


bo = _load_module("chunk_bakeoff", SCRIPT)
if "chunk_audit" not in sys.modules:
    _load_module("chunk_audit", AUDIT_SCRIPT)


class FakeCounter:
    """Whitespace token counter with the attributes the bake-off uses."""

    def __init__(self, max_seq_length: int = 350) -> None:
        self.name = "fake-tokenizer"
        self.max_seq_length = max_seq_length

    def count(self, text: str) -> int:
        return len(str(text or "").split())

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "maxSeqLength": self.max_seq_length,
            "estimated": True,
        }


def _hash12(text: str) -> str:
    return chunker.content_hash(chunker.normalize(text))[:12]


def _chunk(
    text: str,
    *,
    page: int = 1,
    page_start: int | None = None,
    page_end: int | None = None,
    section: str = "Section 1",
    section_path: list[str] | None = None,
    unit_type: str = "child",
    table: bool = False,
    flags: dict[str, Any] | None = None,
    context_header: str = "",
    parent_id: str | None = None,
    parent_key: str | None = None,
    recommendation: Any = None,
    grade: str = "",
) -> dict[str, Any]:
    chunk: dict[str, Any] = {
        "text": text,
        "page": page,
        "pageStart": page_start if page_start is not None else page,
        "pageEnd": page_end if page_end is not None else page,
        "section": section,
        "sectionPath": section_path or [section],
        "unitType": unit_type,
        "table": table,
        "flags": flags or {},
        "contextHeader": context_header,
        "contentHash": chunker.content_hash(text),
        "parentId": parent_id,
        "parentKey": parent_key,
        "recommendation": recommendation,
        "grade": grade,
    }
    return chunk


def _doc(document_id: str, chunks: list[dict[str, Any]], title: str = "Doc") -> dict[str, Any]:
    return {"documentId": document_id, "title": title, "chunks": chunks}


def _gold_question(
    qid: str,
    question: str,
    *,
    expected: list[dict[str, Any]] | None = None,
    answerable: bool = True,
    needs_table: bool = False,
    numeric: bool = False,
    spans_pages: bool = False,
    split: str = "dev",
    topic: str = "test",
) -> dict[str, Any]:
    return {
        "id": qid,
        "topic": topic,
        "question": question,
        "answerable": answerable,
        "needsTable": needs_table,
        "numeric": numeric,
        "spansPages": spans_pages,
        "split": split,
        "expected": expected or [],
        "reviewer": "",
    }


def _gold(questions: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "version": 1,
        "documents": [{"documentId": "doc-a.pdf", "topic": "test", "pages": 5}],
        "questions": questions,
    }


def _expected(text: str, *, document_id: str = "doc-a.pdf", page: int = 1) -> dict[str, Any]:
    return {
        "documentId": document_id,
        "page": page,
        "textHash": _hash12(text),
        "text": chunker.normalize(text),
    }


def _metrics(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "recall_at_5_before_rerank": 0.5,
        "recall_at_10_before_rerank": 0.6,
        "recall_at_5_after_rerank": 0.6,
        "recall_at_10_after_rerank": 0.7,
        "mrr": 0.5,
        "answer_in_context_pct": 60.0,
        "avg_context_tokens_answerable": 480.0,
        "avg_context_tokens_out_of_corpus": 540.0,
        "avg_context_tokens_all": 500.0,
        "latency_ms_mean": 2.5,
        "latency_ms_p50": 2.0,
        "latency_ms_p95": 5.0,
        "truncation_rate_pct": 0.0,
        "out_of_corpus_false_retrieve_top5": 1,
        "out_of_corpus_false_retrieve_top1": 0,
        "units_embeddable": 100,
        "units_total": 120,
        "units_needing_review": 10,
        "units_needing_review_pct": 10.0,
        "merged_units": 0,
        "review_by_reason": {"table": 4, "gradeMissing": 6},
        "by_tag": {
            "table": {"n": 2, "recall_at_5_after_rerank": 0.5, "answer_in_context_pct": 50.0},
            "numeric": {"n": 2, "recall_at_5_after_rerank": 0.5, "answer_in_context_pct": 50.0},
            "spans_pages": {"n": 2, "recall_at_5_after_rerank": 0.5, "answer_in_context_pct": 50.0},
        },
        "gold_match_coverage_pct": 100.0,
        "parent_expansion": {
            "enabled": False,
            "budget_tokens": 800,
            "expanded": 0,
            "skipped_missing": 0,
            "skipped_budget": 0,
            "skipped_same_text": 0,
            "avg_parent_tokens_per_question": 0.0,
            "avg_parent_tokens_when_expanded": 0.0,
            "skipped_budget_pct_of_parent_candidates": 0.0,
        },
    }
    base.update(overrides)
    return base


def _entry(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "S0",
        "label": "synthetic",
        "chunker": "page_bounded_v2",
        "target_tokens": 220,
        "header_content": "basic",
        "include_header": False,
        "parent_expansion": False,
        "metrics": metrics,
    }


# ---------------------------------------------------------------------------
# Strategy table and gold validation
# ---------------------------------------------------------------------------


def test_strategy_definitions_match_decision_table():
    ids = [strategy.id for strategy in bo.STRATEGIES]
    assert ids == ["S0", "S1", "S2", "S3", "S4", "S5a", "S5b"]
    by_id = bo.STRATEGY_BY_ID
    assert by_id["S0"].chunker == "page_bounded_v2"
    assert by_id["S0"].include_header is False
    assert by_id["S1"].chunker == "page_bounded_v2"
    assert by_id["S1"].include_header is True
    assert by_id["S2"].chunker == "structure_v3"
    assert by_id["S2"].include_header is False
    assert by_id["S2"].header_content == "basic"
    assert by_id["S3"].header_content == "structured"
    assert by_id["S3"].include_header is True
    assert by_id["S3"].parent_expansion is False
    assert by_id["S4"].parent_expansion is True
    assert by_id["S5a"].target_tokens == 150
    assert by_id["S5b"].target_tokens == 300
    # S3/S4/S5 share the structured header; only target tokens/parent differ.
    for sid in ("S3", "S4", "S5a", "S5b"):
        assert by_id[sid].header_content == "structured"
        assert by_id[sid].include_header is True


def _valid_gold_questions() -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = []
    for index in range(60):
        text = f"Recommendation {index} alpha beta gamma threshold {index} mg."
        expected = [_expected(text, page=1)]
        if index < 10:
            continued = f"Recommendation {index} continued on page two delta epsilon."
            expected.append(_expected(continued, page=2))
        questions.append(
            _gold_question(
                f"Q{index:02d}",
                f"What is recommendation {index}?",
                expected=expected,
                needs_table=index < 15,
                numeric=index < 10,
                spans_pages=index < 10,
            )
        )
    for index in range(10):
        questions.append(
            _gold_question(f"OOC{index:02d}", f"Out of corpus {index}?", answerable=False)
        )
    return questions


def test_validate_gold_accepts_minimum_counts():
    gold = _gold(_valid_gold_questions())
    report = bo.validate_gold(gold)
    assert report["ok"] is True
    assert report["errors"] == []
    assert report["counts"]["answerable"] == 60
    assert report["counts"]["out_of_corpus"] == 10
    assert report["counts"]["needs_table"] == 15
    assert report["counts"]["numeric"] == 10
    assert report["counts"]["spans_pages"] == 10
    assert report["counts"]["reviewer_signed"] == 0


def test_validate_gold_flags_bad_hash_reviewer_and_counts():
    gold = _gold(
        [
            _gold_question(
                "Q1",
                "Question?",
                expected=[
                    {
                        "documentId": "doc-a.pdf",
                        "page": 1,
                        "textHash": "deadbeef0000",
                        "text": "Some verbatim text.",
                    }
                ],
            )
        ]
    )
    gold["questions"][0]["reviewer"] = "Dr Signed"
    report = bo.validate_gold(gold)
    assert report["ok"] is False
    joined = "\n".join(report["errors"])
    assert "textHash" in joined
    assert "reviewer must stay empty" in joined
    assert "at least 60 answerable" in joined
    assert "at least 10 out_of_corpus" in joined


def test_validate_gold_requires_spanning_questions_on_two_pages():
    text_a = "Alpha recommendation on page one."
    text_b = "Beta recommendation on page two."
    gold = _gold(
        [
            _gold_question(
                "Q1",
                "Spans?",
                expected=[_expected(text_a, page=1), _expected(text_b, page=2)],
                spans_pages=True,
            )
        ]
    )
    report = bo.validate_gold(gold)
    assert not any("spansPages" in error for error in report["errors"])
    gold["questions"][0]["expected"] = [_expected(text_a, page=1)]
    report = bo.validate_gold(gold)
    assert any("spansPages" in error for error in report["errors"])


def test_repository_gold_set_meets_requirements():
    gold = bo.load_gold(GOLD_FILE)
    report = bo.validate_gold(gold)
    assert report["ok"] is True, report["errors"]
    counts = report["counts"]
    assert counts["answerable"] >= 60
    assert counts["out_of_corpus"] >= 10
    assert counts["needs_table"] >= 15
    assert counts["numeric"] >= 10
    assert counts["spans_pages"] >= 10
    assert counts["reviewer_signed"] == 0
    topics = {str(question.get("topic")) for question in gold["questions"]}
    # Sepsis, AKI, VTE/PE, ARDS and antimicrobials must all be represented.
    for topic in ("sepsis", "aki", "vte", "ards", "antimicrobials"):
        assert topic in topics
    for question in gold["questions"]:
        assert str(question.get("question") or "").strip()
        assert question.get("reviewer") == ""
        for expected in question.get("expected") or []:
            assert len(str(expected["textHash"])) == 12
            int(expected["textHash"], 16)
            assert expected["page"] >= 1
            assert expected["text"] == chunker.normalize(expected["text"])


# ---------------------------------------------------------------------------
# Matching rule and offline backend
# ---------------------------------------------------------------------------


def test_expected_matches_unit_document_page_snippet_and_hash():
    text = "We recommend crystalloids rather than colloids (1B)."
    unit = bo._unit_from_chunk(
        "doc-a.pdf",
        "Doc",
        _chunk(text, page=4, page_start=4, page_end=5, section="3.1"),
        index=0,
        strategy=bo.STRATEGY_BY_ID["S2"],
        counter=FakeCounter(),
        max_tokens=500,
    )
    expected = _expected(text, page=5)
    assert bo.expected_matches_unit(expected, unit) is True
    # Wrong document.
    assert bo.expected_matches_unit(_expected(text, document_id="other.pdf", page=4), unit) is False
    # Page outside the unit's range.
    assert bo.expected_matches_unit(_expected(text, page=3), unit) is False
    # Same page but unrelated snippet and wrong hash.
    wrong = {"documentId": "doc-a.pdf", "page": 4, "textHash": "000000000000", "text": "absent text"}
    assert bo.expected_matches_unit(wrong, unit) is False
    # Exact normalized unit equality via hash prefix only.
    hash_only = {"documentId": "doc-a.pdf", "page": 4, "textHash": _hash12(text), "text": ""}
    assert bo.expected_matches_unit(hash_only, unit) is True


def test_offline_backend_is_deterministic_and_bounded():
    units_docs = [
        _doc(
            "doc-a.pdf",
            [
                _chunk("vancomycin dosing for MRSA pneumonia 15 mg/kg", section="Dosing"),
                _chunk("unrelated text about weather and traffic", section="Other"),
            ],
        )
    ]
    index = bo.build_strategy_index(
        units_docs, bo.STRATEGY_BY_ID["S0"], FakeCounter(), max_tokens=500
    )
    backend = bo.OfflineBackend(index.units)
    vector = backend.embed(["vancomycin dosing"])[0]
    assert len(vector) == bo.EMBED_DIM
    assert bo.cosine(vector, vector) == pytest.approx(1.0)
    assert backend.embed(["vancomycin dosing"])[0] == vector
    ranking = backend.text_search("vancomycin MRSA pneumonia", 10)
    assert ranking[0] == 0
    scores = backend.rerank(
        "vancomycin dosing",
        [unit.rerank_input for unit in index.units],
    )
    assert all(0.0 <= score <= 1.0 for score in scores)
    assert scores[0] > scores[1]


# ---------------------------------------------------------------------------
# Retrieval mirror and metrics
# ---------------------------------------------------------------------------


def test_retrieve_query_context_layout_threshold_and_caps():
    chunks = [
        _chunk(
            "We recommend norepinephrine as the first-line vasopressor in septic shock.",
            section="Vasopressors",
            context_header="Guideline · Vasopressors · p.1",
        ),
        _chunk(
            "We recommend norepinephrine first-line vasopressor and add vasopressin when needed.",
            section="Vasopressors",
        ),
        _chunk(
            "Norepinephrine vasopressor dosing should be titrated to mean arterial pressure.",
            section="Vasopressors",
        ),
        _chunk(
            "Unrelated recommendation about antibiotic duration in cellulitis.",
            section="Other",
        ),
    ]
    index = bo.build_strategy_index(
        [_doc("doc-a.pdf", chunks)],
        bo.STRATEGY_BY_ID["S3"],
        FakeCounter(),
        max_tokens=500,
    )
    backend = bo.OfflineBackend(index.units)
    config = bo.BakeoffConfig(
        min_rerank=0.30,
        top_k=3,
        section_cap=1,
        mmr_enabled=False,
        candidate_limit=10,
    )
    result = bo.retrieve_query(
        index,
        backend,
        "norepinephrine first-line vasopressor septic shock",
        config,
        FakeCounter(),
    )
    assert result["before_rerank"]
    assert result["after_rerank"]
    scores = [item["score"] for item in result["after_rerank"]]
    assert scores == sorted(scores, reverse=True)
    # section_cap=1 keeps at most one unit from the Vasopressors section.
    sections = [
        index.by_id[uid].section for uid in result["final_ids"]
    ]
    assert sections.count("Vasopressors") <= 1
    assert result["final_ids"][0] == "doc-a.pdf#0"
    assert result["context"].startswith(
        "[S1] Guideline (FINAL) | Vasopressors | p.1\n"
        "We recommend norepinephrine as the first-line vasopressor in septic shock.\n"
    )
    assert "CONTEXT ONLY" not in result["context"]
    assert result["context_tokens"] > 0
    assert result["latency_ms"] >= 0
    assert result["parent_stats"]["enabled"] is False


def test_retrieve_query_drops_units_below_min_rerank():
    index = bo.build_strategy_index(
        [_doc("doc-a.pdf", [_chunk("alpha beta gamma delta epsilon")])],
        bo.STRATEGY_BY_ID["S0"],
        FakeCounter(),
        max_tokens=500,
    )
    backend = bo.OfflineBackend(index.units)
    config = bo.BakeoffConfig(min_rerank=0.99, top_k=5, mmr_enabled=False)
    result = bo.retrieve_query(index, backend, "zeta eta", config, FakeCounter())
    assert result["final_ids"] == []
    assert result["context"] == ""
    assert result["after_rerank"]


def test_evaluate_strategy_metrics_and_answer_in_context():
    target_text = "For adults with septic shock we suggest at least 30 mL/kg crystalloid in the first 3 h."
    missed_text = "We recommend a threshold of 65 mm Hg mean arterial pressure."
    chunks = [
        _chunk(target_text, section="Fluids"),
        _chunk("Unrelated text about discharge planning and follow-up clinics.", section="Other"),
    ]
    index = bo.build_strategy_index(
        [_doc("doc-a.pdf", chunks)],
        bo.STRATEGY_BY_ID["S0"],
        FakeCounter(),
        max_tokens=500,
    )
    backend = bo.OfflineBackend(index.units)
    gold = _gold(
        [
            _gold_question(
                "Q1",
                "How much crystalloid for septic shock in the first 3 hours?",
                expected=[_expected(target_text)],
                numeric=True,
            ),
            _gold_question(
                "Q2",
                "What mean arterial pressure threshold is recommended?",
                expected=[_expected(missed_text)],
                numeric=True,
            ),
            _gold_question("OOC1", "What is the target HbA1c for type 2 diabetes?", answerable=False),
        ]
    )
    metrics = bo.evaluate_strategy(
        index, gold, backend, bo.BakeoffConfig(), FakeCounter()
    )
    assert metrics["questions_total"] == 3
    assert metrics["questions_answerable"] == 2
    assert metrics["questions_out_of_corpus"] == 1
    assert metrics["recall_at_5_after_rerank"] == pytest.approx(0.5)
    assert metrics["mrr"] == pytest.approx(0.5)
    assert metrics["answer_in_context_pct"] == pytest.approx(50.0)
    assert metrics["gold_match_coverage_pct"] == pytest.approx(50.0)
    rows = {row["id"]: row for row in metrics["questions"]}
    assert rows["Q1"]["recall_at_5_after_rerank"] is True
    assert rows["Q1"]["first_hit_rank"] == 1
    assert rows["Q1"]["answer_in_context"] is True
    assert rows["Q2"]["recall_at_5_after_rerank"] is False
    assert rows["Q2"]["mrr"] == 0.0
    assert rows["Q2"]["gold_in_index"] is False
    assert rows["OOC1"]["answerable"] is False
    assert metrics["by_tag"]["numeric"]["n"] == 2
    assert metrics["units_embeddable"] == 2
    assert metrics["units_total"] == 2
    assert metrics["avg_context_tokens_all"] > 0


def test_evaluate_strategy_counts_out_of_corpus_false_retrieves():
    chunks = [
        _chunk("Insulin infusion protocol for diabetic ketoacidosis with potassium replacement."),
        _chunk("Crystalloid fluid resuscitation for septic shock."),
    ]
    index = bo.build_strategy_index(
        [_doc("doc-a.pdf", chunks)],
        bo.STRATEGY_BY_ID["S0"],
        FakeCounter(),
        max_tokens=500,
    )
    backend = bo.OfflineBackend(index.units)
    gold = _gold(
        [
            _gold_question(
                "OOC-match",
                "insulin infusion diabetic ketoacidosis potassium",
                answerable=False,
            ),
            _gold_question(
                "OOC-miss",
                "hyperbaric oxygen for decompression sickness",
                answerable=False,
            ),
        ]
    )
    metrics = bo.evaluate_strategy(
        index, gold, backend, bo.BakeoffConfig(), FakeCounter()
    )
    assert metrics["out_of_corpus_false_retrieve_top5"] == 1
    assert metrics["out_of_corpus_false_retrieve_top1"] == 1
    assert metrics["out_of_corpus_false_retrieve_top5_pct"] == pytest.approx(50.0)
    rows = {row["id"]: row for row in metrics["questions"]}
    assert rows["OOC-match"]["false_retrieve_top5"] is True
    assert rows["OOC-miss"]["false_retrieve_top5"] is False


def test_truncation_and_review_flags_from_units():
    long_text = "word " * 30
    chunks = [
        _chunk(
            "Table (page 1)\nDrug | Dose\nVancomycin | 15 mg/kg",
            table=True,
            unit_type="table",
            flags={"figureAdjacent": True},
        ),
        _chunk("3.1 Fluid Management", flags={"headingUncertain": True, "gradeMissing": True}),
        _chunk(long_text),
        _chunk("normal short passage"),
    ]
    counter = FakeCounter(max_seq_length=20)
    index = bo.build_strategy_index(
        [_doc("doc-a.pdf", chunks)],
        bo.STRATEGY_BY_ID["S3"],
        counter,
        max_tokens=10,
    )
    metrics = bo.index_metrics(index, counter, max_tokens=10)
    assert metrics["units_embeddable"] == 4
    assert metrics["embedding_truncated_units"] == 1
    assert metrics["truncation_rate_pct"] == pytest.approx(25.0)
    assert metrics["units_needing_review"] == 3
    assert metrics["review_by_reason"]["table"] == 1
    assert metrics["review_by_reason"]["figureAdjacent"] == 1
    assert metrics["review_by_reason"]["headingUncertain"] == 1
    assert metrics["review_by_reason"]["gradeMissing"] == 1
    assert metrics["review_by_reason"]["overLimit"] >= 1
    assert metrics["review_by_reason"]["headingOnly"] == 1
    assert metrics["merged_units"] == 0


def test_parent_expansion_budget_and_context_only_block():
    parent_text = " ".join(f"parentword{index}" for index in range(60))
    child_text = "We recommend a short child recommendation about fluids."
    chunks = [
        _chunk(parent_text, unit_type="parent", parent_key="p0", parent_id=None, section="Big section"),
        _chunk(child_text, parent_id="p0", parent_key="p0", section="Big section"),
    ]
    s3 = bo.STRATEGY_BY_ID["S3"]
    s4 = bo.STRATEGY_BY_ID["S4"]
    counter = FakeCounter()

    index_off = bo.build_strategy_index([_doc("doc-a.pdf", chunks)], s3, counter)
    backend_off = bo.OfflineBackend(index_off.units)
    result_off = bo.retrieve_query(
        index_off, backend_off, "child recommendation fluids", bo.BakeoffConfig(), counter
    )
    assert "CONTEXT ONLY" not in result_off["context"]
    assert result_off["parent_stats"]["enabled"] is False

    index_on = bo.build_strategy_index([_doc("doc-a.pdf", chunks)], s4, counter)
    backend_on = bo.OfflineBackend(index_on.units)
    # Enough budget: parent is included as non-citable context.
    big_budget = bo.BakeoffConfig(parent_budget_tokens=800)
    result_on = bo.retrieve_query(
        index_on, backend_on, "child recommendation fluids", big_budget, counter
    )
    assert result_on["parent_stats"]["enabled"] is True
    assert result_on["parent_stats"]["expanded"] == 1
    assert result_on["parent_stats"]["skipped_budget"] == 0
    assert "[CONTEXT ONLY — S1 surrounding section, not citable evidence]" in result_on["context"]
    assert parent_text in result_on["context"]
    assert result_on["context_tokens"] > result_off["context_tokens"]
    # Tiny budget: parent does not fit, counted as a budget skip.
    small_budget = bo.BakeoffConfig(parent_budget_tokens=5)
    result_small = bo.retrieve_query(
        index_on, backend_on, "child recommendation fluids", small_budget, counter
    )
    assert result_small["parent_stats"]["expanded"] == 0
    assert result_small["parent_stats"]["skipped_budget"] == 1
    assert "CONTEXT ONLY" not in result_small["context"]


def test_parent_expansion_counts_missing_parent():
    chunks = [
        _chunk(
            "We recommend a child recommendation whose parent is absent.",
            parent_id="p9",
            parent_key="p9",
        )
    ]
    index = bo.build_strategy_index(
        [_doc("doc-a.pdf", chunks)], bo.STRATEGY_BY_ID["S4"], FakeCounter()
    )
    backend = bo.OfflineBackend(index.units)
    result = bo.retrieve_query(
        index, backend, "child recommendation parent absent", bo.BakeoffConfig(), FakeCounter()
    )
    assert result["parent_stats"]["skipped_missing"] == 1
    assert result["parent_stats"]["expanded"] == 0


# ---------------------------------------------------------------------------
# Decision rule and compare mode
# ---------------------------------------------------------------------------


def test_select_winner_requires_all_three_criteria():
    strategies = {
        "S0": _entry(_metrics(recall_at_5_after_rerank=0.60, avg_context_tokens_all=600.0)),
        "S1": _entry(_metrics(recall_at_5_after_rerank=0.60, avg_context_tokens_all=550.0)),
        "S2": _entry(_metrics(recall_at_5_after_rerank=0.65, avg_context_tokens_all=600.0)),
        "S3": _entry(
            _metrics(
                recall_at_5_after_rerank=0.70,
                avg_context_tokens_all=500.0,
                truncation_rate_pct=1.5,
            )
        ),
        "S4": _entry(_metrics(recall_at_5_after_rerank=0.72, avg_context_tokens_all=520.0)),
    }
    decision = bo.select_winner(strategies)
    assert decision["winner"] == "S4"
    assert decision["eligible"] == ["S4", "S1"]
    assert decision["eligibility"]["S2"]["qualifies"] is False
    assert any("context tokens" in reason for reason in decision["eligibility"]["S2"]["reasons"])
    assert any("truncation" in reason for reason in decision["eligibility"]["S3"]["reasons"])
    assert decision["eligibility"]["S0"]["qualifies"] is False


def test_select_winner_keeps_s0_when_none_qualify():
    strategies = {
        "S0": _entry(_metrics(recall_at_5_after_rerank=0.60, avg_context_tokens_all=600.0)),
        "S3": _entry(_metrics(recall_at_5_after_rerank=0.55, avg_context_tokens_all=500.0)),
        "S4": _entry(_metrics(recall_at_5_after_rerank=0.65, avg_context_tokens_all=700.0)),
    }
    decision = bo.select_winner(strategies)
    assert decision["winner"] == "S0"
    assert decision["eligible"] == []
    assert "keep S0" in decision["rule"]


def test_select_winner_tie_breaks_on_lower_context_tokens():
    strategies = {
        "S0": _entry(_metrics(recall_at_5_after_rerank=0.60, avg_context_tokens_all=600.0)),
        "S3": _entry(_metrics(recall_at_5_after_rerank=0.70, avg_context_tokens_all=500.0)),
        "S5a": _entry(_metrics(recall_at_5_after_rerank=0.70, avg_context_tokens_all=400.0)),
    }
    decision = bo.select_winner(strategies)
    assert decision["eligible"] == ["S5a", "S3"]
    assert decision["winner"] == "S5a"


def test_baseline_and_previous_regression_flags():
    baseline = _metrics(
        recall_at_5_after_rerank=0.60,
        avg_context_tokens_all=600.0,
        truncation_rate_pct=0.0,
        out_of_corpus_false_retrieve_top5=1,
    )
    worse = _metrics(
        recall_at_5_after_rerank=0.55,
        avg_context_tokens_all=650.0,
        truncation_rate_pct=2.0,
        out_of_corpus_false_retrieve_top5=3,
    )
    flags = bo.baseline_regressions(worse, baseline)
    assert set(flags) == {
        "recall_at_5_after_rerank_lower_than_S0",
        "embedding_truncation_above_0",
        "avg_context_tokens_higher_than_S0",
        "out_of_corpus_false_retrieves_higher_than_S0",
    }
    better = _metrics(
        recall_at_5_after_rerank=0.70,
        avg_context_tokens_all=500.0,
        truncation_rate_pct=0.0,
        out_of_corpus_false_retrieve_top5=0,
    )
    assert bo.baseline_regressions(better, baseline) == []

    prev_flags = bo.previous_regressions(
        _metrics(
            recall_at_5_after_rerank=0.5,
            recall_at_10_after_rerank=0.6,
            mrr=0.4,
            answer_in_context_pct=50.0,
            truncation_rate_pct=1.0,
            avg_context_tokens_all=700.0,
            out_of_corpus_false_retrieve_top5=4,
            units_needing_review=20,
        ),
        _metrics(
            recall_at_5_after_rerank=0.6,
            recall_at_10_after_rerank=0.7,
            mrr=0.5,
            answer_in_context_pct=60.0,
            truncation_rate_pct=0.0,
            avg_context_tokens_all=600.0,
            out_of_corpus_false_retrieve_top5=1,
            units_needing_review=10,
        ),
    )
    assert "recall_at_5_after_rerank_lower" in prev_flags
    assert "avg_context_tokens_higher" in prev_flags
    assert "units_needing_review_higher" in prev_flags


def test_compare_runs_flags_regressions_and_winner_change():
    previous = {
        "generated_at": "2026-12-19T00:00:00+00:00",
        "decision": {"winner": "S4"},
        "strategies": {
            "S0": _entry(_metrics(recall_at_5_after_rerank=0.60, avg_context_tokens_all=600.0)),
            "S4": _entry(_metrics(recall_at_5_after_rerank=0.75, avg_context_tokens_all=500.0)),
        },
    }
    current = {
        "generated_at": "2026-12-20T00:00:00+00:00",
        "decision": {"winner": "S3"},
        "strategies": {
            "S0": _entry(_metrics(recall_at_5_after_rerank=0.60, avg_context_tokens_all=600.0)),
            "S3": _entry(_metrics(recall_at_5_after_rerank=0.62, avg_context_tokens_all=580.0)),
            "S4": _entry(
                _metrics(
                    recall_at_5_after_rerank=0.70,
                    avg_context_tokens_all=650.0,
                    truncation_rate_pct=1.0,
                )
            ),
        },
    }
    comparison = bo.compare_runs(previous, current)
    assert comparison["winner_changed"] is True
    assert comparison["previous_winner"] == "S4"
    assert comparison["current_winner"] == "S3"
    assert comparison["strategies"]["S4"]["status"] == "regression"
    assert "avg_context_tokens_higher_than_S0" in comparison["strategies"]["S4"]["regressions_vs_s0"]
    assert "recall_at_5_after_rerank_lower" in comparison["strategies"]["S4"]["regressions_vs_previous"]
    assert comparison["strategies"]["S3"]["status"] == "ok"
    assert comparison["regression_count"] == 1


# ---------------------------------------------------------------------------
# End-to-end run with synthetic parsed documents, CLI and markdown
# ---------------------------------------------------------------------------


def _fake_run_setup(monkeypatch: pytest.MonkeyPatch):
    """Monkeypatch chunk_audit parsing/chunking with synthetic documents."""
    import chunk_audit

    v2_chunks = [
        _chunk(
            "We suggest at least 30 mL/kg crystalloid for septic shock within 3 hours.",
            page=2,
            section="Fluids",
            context_header="Doc · Fluids · p.2",
        ),
        _chunk("Unrelated page text about follow-up clinics.", page=3, section="Follow-up"),
    ]
    v3_chunks = [
        _chunk(
            "We suggest at least 30 mL/kg crystalloid for septic shock within 3 hours.",
            page=2,
            section="Fluids",
            section_path=["Sepsis", "Fluids"],
            unit_type="rec",
            context_header="Doc · Sepsis > Fluids · Rec 1 · p.2",
            parent_id="p0",
            parent_key="p0",
            recommendation="1",
            grade="conditional",
        ),
        _chunk(
            "Surrounding parent section about fluid resuscitation in septic shock.",
            page=2,
            section="Fluids",
            unit_type="parent",
            parent_key="p0",
            parent_id=None,
        ),
        _chunk("Unrelated page text about follow-up clinics.", page=3, section="Follow-up", unit_type="child"),
    ]

    def fake_parse(path: Path):
        return SimpleNamespace(name="doc-a.pdf", title="Doc", pages=[], page_count=3)

    def fake_build(parsed, settings, *, plan=None, token_counter=None):
        strategy = str((plan or {}).get("chunkerStrategy") or "page_bounded_v2")
        chunks = v3_chunks if strategy == "structure_v3" else v2_chunks
        return SimpleNamespace(
            document_id="doc-a.pdf", name="doc-a.pdf", chunks=chunks, page_count=3
        )

    monkeypatch.setattr(chunk_audit, "parse_pdf_pages", fake_parse)
    monkeypatch.setattr(chunk_audit, "build_document_from_pages", fake_build)


def test_run_bakeoff_end_to_end_synthetic(monkeypatch: pytest.MonkeyPatch):
    _fake_run_setup(monkeypatch)
    gold = _gold(
        [
            _gold_question(
                "Q1",
                "How much crystalloid for septic shock within 3 hours?",
                expected=[
                    _expected(
                        "We suggest at least 30 mL/kg crystalloid for septic shock within 3 hours.",
                        page=2,
                    )
                ],
                numeric=True,
            ),
            _gold_question("OOC1", "hyperbaric oxygen decompression sickness", answerable=False),
        ]
    )
    validation = bo.validate_gold(gold)
    settings = SimpleNamespace(
        embedding_model="fake-model",
        rrf_k=60,
        vector_candidate_limit=80,
        min_rerank=0.30,
        top_k=12,
        section_cap=3,
        mmr_enabled=True,
        mmr_lambda=0.7,
        rerank_max_chars=4000,
        parent_expansion_budget_tokens=800,
        chunk_max_tokens=500,
    )
    result = bo.run_bakeoff(
        [Path("doc-a.pdf")],
        gold,
        validation,
        strategies=["S0", "S3", "S4"],
        settings=settings,
        counter=FakeCounter(),
    )
    assert set(result["strategies"]) == {"S0", "S3", "S4"}
    assert result["decision"]["winner"] in {"S0", "S3", "S4"}
    assert result["corpus"]["total_pages"] == 3
    s0 = result["strategies"]["S0"]["metrics"]
    s3 = result["strategies"]["S3"]["metrics"]
    s4 = result["strategies"]["S4"]["metrics"]
    assert s0["recall_at_5_after_rerank"] == pytest.approx(1.0)
    assert s3["units_embeddable"] == 2
    assert s3["units_parents"] == 1
    assert s4["parent_expansion"]["enabled"] is True
    assert s4["parent_expansion"]["expanded"] >= 1
    assert s4["avg_context_tokens_all"] > s3["avg_context_tokens_all"]
    assert result["notes"]
    markdown = bo.render_markdown(result)
    assert "# Chunking bake-off results" in markdown
    assert "## Main metrics" in markdown
    assert "| S0 |" in markdown
    assert "## Parent expansion (S4)" in markdown
    assert "Winner:" in markdown
    assert "## Compare vs previous run" not in markdown

    # Compare the run against itself: no changes vs the previous run, while
    # rule flags vs S0 (S4 parent context raises tokens) remain visible.
    comparison = bo.compare_runs(result, result)
    assert comparison["winner_changed"] is False
    for row in comparison["strategies"].values():
        assert row["regressions_vs_previous"] == []
    assert "avg_context_tokens_higher_than_S0" in comparison["strategies"]["S4"]["regressions_vs_s0"]
    result["compare"] = comparison
    markdown_with_compare = bo.render_markdown(result)
    assert "## Compare vs previous run" in markdown_with_compare
    assert "| S4 |" in markdown_with_compare


def test_live_backend_batches_embeddings_and_reranks(monkeypatch: pytest.MonkeyPatch):
    calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def fake_request(self, method, path, payload=None):
        calls.append((method, path, payload))
        if path == "/health":
            return {
                "ok": True,
                "embedding_model": "embed-test",
                "reranker_model": "rerank-test",
            }
        if path == "/embed":
            texts = payload["texts"]
            return {
                "vectors": [
                    [1.0, 0.0, float(len(text) % 7), 0.5] for text in texts
                ]
            }
        if path == "/rerank":
            return {"scores": [float(len(doc)) for doc in payload["documents"]]}
        raise AssertionError(f"unexpected path {path}")

    monkeypatch.setattr(bo.LiveBackend, "_request", fake_request)
    chunks = [_chunk(f"unit text {index}", page=1) for index in range(5)]
    index = bo.build_strategy_index(
        [_doc("doc.pdf", chunks)], bo.STRATEGY_BY_ID["S0"], FakeCounter()
    )
    backend = bo.LiveBackend(
        index.units,
        base_url="https://inference.test/",
        token="tok",
        batch_size=2,
        rerank_max_chars=4,
    )
    try:
        assert len([c for c in calls if c[1] == "/health"]) == 1
        embed_calls = [c for c in calls if c[1] == "/embed"]
        assert [len(c[2]["texts"]) for c in embed_calls] == [2, 2, 1]
        assert len(backend.embeddings) == 5
        assert backend.dim == 4
        assert "embed-test" in backend.description
        assert "rerank-test" in backend.description

        calls.clear()
        vectors = backend.embed(["alpha", "alpha", "beta"])
        assert len(vectors) == 3
        assert vectors[0] == vectors[1]
        assert [len(c[2]["texts"]) for c in calls if c[1] == "/embed"] == [2]
        calls.clear()
        backend.embed(["alpha", "beta"])
        assert calls == []

        calls.clear()
        scores = backend.rerank("query", ["a", "bb", "ccc"])
        rerank_calls = [c for c in calls if c[1] == "/rerank"]
        assert [len(c[2]["documents"]) for c in rerank_calls] == [2, 1]
        assert all(
            len(doc) <= 4
            for call in rerank_calls
            for doc in call[2]["documents"]
        )
        assert scores == pytest.approx(
            [
                1.0 / (1.0 + math.exp(-1.0)),
                1.0 / (1.0 + math.exp(-2.0)),
                1.0 / (1.0 + math.exp(-3.0)),
            ]
        )
        calls.clear()
        assert backend.rerank("query", ["a", "bb", "ccc"]) == pytest.approx(scores)
        assert calls == []
    finally:
        backend.close()


def test_live_backend_rejects_mismatched_counts(monkeypatch: pytest.MonkeyPatch):
    def fake_request(self, method, path, payload=None):
        if path == "/health":
            return {"embedding_model": "m", "reranker_model": "r"}
        if path == "/embed":
            return {"vectors": [[1.0, 0.0]]}
        return {"scores": [0.5]}

    monkeypatch.setattr(bo.LiveBackend, "_request", fake_request)
    chunks = [_chunk("unit one", page=1), _chunk("unit two", page=2)]
    index = bo.build_strategy_index(
        [_doc("doc.pdf", chunks)], bo.STRATEGY_BY_ID["S0"], FakeCounter()
    )
    with pytest.raises(RuntimeError, match="does not match input count"):
        bo.LiveBackend(
            index.units,
            base_url="https://inference.test",
            token="tok",
            batch_size=2,
        )
    with pytest.raises(ValueError, match="requires a Colab base URL"):
        bo.LiveBackend(index.units, base_url="", token="")


def test_run_bakeoff_live_backend_records_backend(monkeypatch: pytest.MonkeyPatch):
    _fake_run_setup(monkeypatch)

    def fake_request(self, method, path, payload=None):
        if path == "/health":
            return {
                "ok": True,
                "embedding_model": "live-embed",
                "reranker_model": "live-rerank",
            }
        if path == "/embed":
            return {
                "vectors": [
                    [1.0, 0.0, 0.0, 0.0] for _ in payload["texts"]
                ]
            }
        if path == "/rerank":
            return {"scores": [0.9 for _ in payload["documents"]]}
        raise AssertionError(path)

    monkeypatch.setattr(bo.LiveBackend, "_request", fake_request)
    gold = _gold(
        [
            _gold_question(
                "Q1",
                "How much crystalloid for septic shock within 3 hours?",
                expected=[
                    _expected(
                        "We suggest at least 30 mL/kg crystalloid for septic shock within 3 hours.",
                        page=2,
                    )
                ],
            )
        ]
    )
    validation = bo.validate_gold(gold)
    settings = SimpleNamespace(
        embedding_model="fake-model",
        rrf_k=60,
        vector_candidate_limit=80,
        min_rerank=0.30,
        top_k=12,
        section_cap=3,
        mmr_enabled=True,
        mmr_lambda=0.7,
        rerank_max_chars=4000,
        parent_expansion_budget_tokens=800,
        chunk_max_tokens=500,
    )
    result = bo.run_bakeoff(
        [Path("doc-a.pdf")],
        gold,
        validation,
        strategies=["S0", "S3"],
        settings=settings,
        counter=FakeCounter(),
        backend_kind="live",
        live_config={"base_url": "https://inference.test", "token": "tok"},
    )
    assert result["backend"]["kind"] == "live"
    assert result["backend"]["name"] == "colab-live"
    assert result["backend"]["health"]["embedding_model"] == "live-embed"
    assert "live-embed" in result["backend"]["description"]
    assert any("Live Colab inference backend" in note for note in result["notes"])
    assert "Backend: colab-live" in bo.render_markdown(result)

    with pytest.raises(SystemExit):
        bo.run_bakeoff(
            [Path("doc-a.pdf")],
            gold,
            validation,
            strategies=["S0"],
            settings=settings,
            counter=FakeCounter(),
            backend_kind="live",
            live_config={"base_url": "", "token": ""},
        )


def test_rerank_candidate_limit_caps_only_rerank_input():
    chunks = [
        _chunk(f"septic shock fluid resuscitation {index}", page=1)
        for index in range(4)
    ]
    index = bo.build_strategy_index(
        [_doc("doc.pdf", chunks)], bo.STRATEGY_BY_ID["S0"], FakeCounter()
    )
    backend = bo.OfflineBackend(index.units)
    config = bo.BakeoffConfig(rerank_candidate_limit=2)
    result = bo.retrieve_query(
        index, backend, "septic shock fluid resuscitation", config, FakeCounter()
    )
    assert len(result["before_rerank"]) > 2
    assert len(result["after_rerank"]) == 2
    assert result["final_ids"] == [
        item["id"] for item in result["after_rerank"]
    ][: len(result["final_ids"])]


def test_run_bakeoff_chunk_cache_skips_rebuild(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _fake_run_setup(monkeypatch)
    import chunk_audit

    calls: list[str] = []
    original = chunk_audit.build_document_from_pages

    def counting_build(parsed, settings, *, plan=None, token_counter=None):
        calls.append(str((plan or {}).get("chunkerStrategy")))
        return original(
            parsed, settings, plan=plan, token_counter=token_counter
        )

    monkeypatch.setattr(chunk_audit, "build_document_from_pages", counting_build)
    gold = _gold(
        [
            _gold_question(
                "Q1",
                "How much crystalloid for septic shock within 3 hours?",
                expected=[
                    _expected(
                        "We suggest at least 30 mL/kg crystalloid for septic shock within 3 hours.",
                        page=2,
                    )
                ],
            )
        ]
    )
    validation = bo.validate_gold(gold)
    settings = SimpleNamespace(
        embedding_model="fake-model",
        rrf_k=60,
        vector_candidate_limit=80,
        min_rerank=0.30,
        top_k=12,
        section_cap=3,
        mmr_enabled=True,
        mmr_lambda=0.7,
        rerank_max_chars=4000,
        parent_expansion_budget_tokens=800,
        chunk_max_tokens=500,
    )
    cache_path = tmp_path / "chunks.json"
    first = bo.run_bakeoff(
        [Path("doc-a.pdf")],
        gold,
        validation,
        strategies=["S0", "S3"],
        settings=settings,
        counter=FakeCounter(),
        chunk_cache_path=cache_path,
    )
    assert calls == ["page_bounded_v2", "structure_v3"]
    assert cache_path.exists()
    calls.clear()
    second = bo.run_bakeoff(
        [Path("doc-a.pdf")],
        gold,
        validation,
        strategies=["S0", "S3"],
        settings=settings,
        counter=FakeCounter(),
        chunk_cache_path=cache_path,
    )
    assert calls == []
    assert (
        second["strategies"]["S3"]["metrics"]["recall_at_5_after_rerank"]
        == first["strategies"]["S3"]["metrics"]["recall_at_5_after_rerank"]
    )


def test_gold_coverage_report_lists_unmatched_questions():
    chunks = [_chunk("Only this text exists on page one.", page=1)]
    index = bo.build_strategy_index(
        [_doc("doc-a.pdf", chunks)], bo.STRATEGY_BY_ID["S0"], FakeCounter()
    )
    gold = _gold(
        [
            _gold_question("Q1", "Present?", expected=[_expected("Only this text exists on page one.")]),
            _gold_question("Q2", "Missing?", expected=[_expected("This text is not in any unit.")]),
        ]
    )
    report = bo.gold_coverage_report({"S0": index}, gold)
    assert report["S0"]["covered"] == 1
    assert report["S0"]["unmatched_questions"] == ["Q2"]
    assert report["S0"]["coverage_pct"] == pytest.approx(50.0)


def test_cli_validate_gold_schema_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    gold = _gold(_valid_gold_questions())
    good = tmp_path / "gold.json"
    good.write_text(json.dumps(gold), encoding="utf-8")
    assert bo.main(["--gold", str(good), "--validate-gold"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["gold"]["ok"] is True

    gold["questions"][0]["reviewer"] = "Signed"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(gold), encoding="utf-8")
    assert bo.main(["--gold", str(bad), "--validate-gold"]) == 1


def test_cli_compare_existing_results(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    gold = _gold(_valid_gold_questions())
    gold_path = tmp_path / "gold.json"
    gold_path.write_text(json.dumps(gold), encoding="utf-8")
    previous = {
        "generated_at": "2026-12-19T00:00:00+00:00",
        "decision": {"winner": "S4"},
        "strategies": {
            "S0": _entry(_metrics()),
            "S4": _entry(_metrics(recall_at_5_after_rerank=0.8, avg_context_tokens_all=400.0)),
        },
    }
    current = {
        "generated_at": "2026-12-20T00:00:00+00:00",
        "decision": {"winner": "S4"},
        "strategies": {
            "S0": _entry(_metrics()),
            "S4": _entry(_metrics(recall_at_5_after_rerank=0.7, avg_context_tokens_all=450.0)),
        },
    }
    prev_path = tmp_path / "prev.json"
    cur_path = tmp_path / "cur.json"
    prev_path.write_text(json.dumps(previous), encoding="utf-8")
    cur_path.write_text(json.dumps(current), encoding="utf-8")
    out_path = tmp_path / "out.json"
    md_path = tmp_path / "out.md"
    code = bo.main(
        [
            "--gold",
            str(gold_path),
            "--current",
            str(cur_path),
            "--compare",
            str(prev_path),
            "--out",
            str(out_path),
            "--md",
            str(md_path),
        ]
    )
    assert code == 0
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert written["compare"]["regression_count"] == 1
    assert written["compare"]["strategies"]["S4"]["status"] == "regression"
    assert "## Compare vs previous run" in md_path.read_text(encoding="utf-8")
    assert "## Compare vs previous run" in capsys.readouterr().out


def test_live_disk_cache_round_trip_and_persistence(tmp_path: Path):
    cache_path = tmp_path / "cache.sqlite"
    cache = bo.LiveDiskCache(cache_path)
    try:
        assert cache.get_embedding("missing") is None
        assert cache.get_rerank(b"\x00" * 16) is None
        cache.put_embeddings([])
        cache.put_rerank([])
        cache.put_embeddings([("k1", [0.5, -1.25, 3.0])])
        cache.put_rerank([(b"a" * 16, 0.875)])
        assert cache.get_embedding("k1") == pytest.approx([0.5, -1.25, 3.0])
        assert cache.get_rerank(b"a" * 16) == pytest.approx(0.875)
    finally:
        cache.close()
    reopened = bo.LiveDiskCache(cache_path)
    try:
        assert reopened.get_embedding("k1") == pytest.approx([0.5, -1.25, 3.0])
        assert reopened.get_rerank(b"a" * 16) == pytest.approx(0.875)
        reopened.put_embeddings([("k1", [9.0, 0.0, 0.0])])
        assert reopened.get_embedding("k1") == pytest.approx([9.0, 0.0, 0.0])
    finally:
        reopened.close()


def test_live_backend_resumes_from_disk_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    calls: list[tuple[str, str]] = []
    state = {"embedding_model": "embed-a", "reranker_model": "rerank-a"}

    def fake_request(self, method, path, payload=None):
        calls.append((method, path))
        if path == "/health":
            return {
                "ok": True,
                "embedding_model": state["embedding_model"],
                "reranker_model": state["reranker_model"],
            }
        if path == "/embed":
            return {
                "vectors": [
                    [1.0, 0.0, float(len(text) % 5), 0.25]
                    for text in payload["texts"]
                ]
            }
        if path == "/rerank":
            return {"scores": [0.75 for _ in payload["documents"]]}
        raise AssertionError(path)

    monkeypatch.setattr(bo.LiveBackend, "_request", fake_request)
    chunks = [_chunk(f"unit text {index}", page=1) for index in range(3)]
    index = bo.build_strategy_index(
        [_doc("doc.pdf", chunks)], bo.STRATEGY_BY_ID["S0"], FakeCounter()
    )
    cache_path = tmp_path / "live.sqlite"

    first_cache = bo.LiveDiskCache(cache_path)
    first = bo.LiveBackend(
        index.units,
        base_url="https://inference.test",
        token="tok",
        disk_cache=first_cache,
    )
    try:
        first.rerank("query", ["doc one", "doc two"])
    finally:
        first.close()
        first_cache.close()
    assert [path for _, path in calls] == ["/health", "/embed", "/rerank"]

    # New process: fresh memory caches, same disk cache, same models.
    calls.clear()
    second_cache = bo.LiveDiskCache(cache_path)
    second = bo.LiveBackend(
        index.units,
        base_url="https://inference.test",
        token="tok",
        disk_cache=second_cache,
    )
    try:
        assert second.rerank("query", ["doc one", "doc two"]) == pytest.approx(
            [0.75, 0.75]
        )
    finally:
        second.close()
        second_cache.close()
    assert [path for _, path in calls] == ["/health"]

    # Different reranker model invalidates cached rerank scores only.
    calls.clear()
    state["reranker_model"] = "rerank-b"
    third_cache = bo.LiveDiskCache(cache_path)
    third = bo.LiveBackend(
        index.units,
        base_url="https://inference.test",
        token="tok",
        disk_cache=third_cache,
    )
    try:
        assert third.rerank("query", ["doc one"]) == pytest.approx([0.75])
    finally:
        third.close()
        third_cache.close()
    assert [path for _, path in calls] == ["/health", "/rerank"]

    # Different embedding model invalidates cached unit embeddings only.
    calls.clear()
    state["embedding_model"] = "embed-b"
    fourth_cache = bo.LiveDiskCache(cache_path)
    fourth = bo.LiveBackend(
        index.units,
        base_url="https://inference.test",
        token="tok",
        disk_cache=fourth_cache,
    )
    try:
        assert len(fourth.embeddings) == len(index.units)
    finally:
        fourth.close()
        fourth_cache.close()
    assert [path for _, path in calls] == ["/health", "/embed"]


class _FakeHTTPResponse:
    def __init__(
        self,
        status_code: int,
        payload: dict[str, Any] | None = None,
        text: str = "",
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self) -> dict[str, Any]:
        if self._payload is None:
            raise ValueError("response has no JSON body")
        return self._payload


class _FakeHTTPClient:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[tuple[str, str, dict[str, str] | None, Any]] = []

    def request(self, method, url, headers=None, json=None):
        self.calls.append((method, url, headers, json))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def close(self) -> None:
        pass


def _retry_test_index():
    chunks = [_chunk("unit text one", page=1)]
    return bo.build_strategy_index(
        [_doc("doc.pdf", chunks)], bo.STRATEGY_BY_ID["S0"], FakeCounter()
    )


def test_live_backend_retries_5xx_and_transport_errors(monkeypatch: pytest.MonkeyPatch):
    sleeps: list[float] = []
    monkeypatch.setattr(bo.time, "sleep", sleeps.append)
    health = {
        "ok": True,
        "embedding_model": "embed-x",
        "reranker_model": "rerank-x",
    }
    embed = {"vectors": [[1.0, 0.0, 0.0, 0.0]]}
    index = _retry_test_index()

    # HTTP 530 (Cloudflare tunnel error) then recovery.
    client = _FakeHTTPClient(
        [
            _FakeHTTPResponse(530, text="Cloudflare Tunnel error"),
            _FakeHTTPResponse(200, health),
            _FakeHTTPResponse(200, embed),
        ]
    )
    monkeypatch.setattr(bo.httpx, "Client", lambda **kwargs: client)
    backend = bo.LiveBackend(
        index.units,
        base_url="https://inference.test",
        token="tok",
        max_retries=2,
        retry_delay=3.0,
    )
    try:
        assert len(backend.embeddings) == 1
    finally:
        backend.close()
    assert sleeps == [3.0]
    assert [call[1].split("/")[-1] for call in client.calls] == [
        "health",
        "health",
        "embed",
    ]
    assert client.calls[0][2] == {
        "X-Inference-Token": "tok",
        "Content-Type": "application/json",
    }

    # Transport error, then recovery.
    sleeps.clear()
    client = _FakeHTTPClient(
        [
            bo.httpx.ConnectError("tunnel down"),
            _FakeHTTPResponse(200, health),
            _FakeHTTPResponse(200, embed),
        ]
    )
    monkeypatch.setattr(bo.httpx, "Client", lambda **kwargs: client)
    backend = bo.LiveBackend(
        index.units,
        base_url="https://inference.test",
        token="tok",
        max_retries=2,
        retry_delay=2.0,
    )
    backend.close()
    assert sleeps == [2.0]

    # Exhausted retries raise the last error with exponential backoff.
    sleeps.clear()
    client = _FakeHTTPClient(
        [
            bo.httpx.ConnectError("down-1"),
            bo.httpx.ConnectError("down-2"),
            bo.httpx.ConnectError("down-3"),
        ]
    )
    monkeypatch.setattr(bo.httpx, "Client", lambda **kwargs: client)
    with pytest.raises(RuntimeError, match="request failed: ConnectError: down-3"):
        bo.LiveBackend(
            index.units,
            base_url="https://inference.test",
            token="tok",
            max_retries=2,
            retry_delay=1.0,
        )
    assert sleeps == [1.0, 2.0]
    assert len(client.calls) == 3


def test_live_backend_does_not_retry_client_errors(monkeypatch: pytest.MonkeyPatch):
    sleeps: list[float] = []
    monkeypatch.setattr(bo.time, "sleep", sleeps.append)
    client = _FakeHTTPClient([_FakeHTTPResponse(401, text="Invalid inference token")])
    monkeypatch.setattr(bo.httpx, "Client", lambda **kwargs: client)
    with pytest.raises(RuntimeError, match="HTTP 401: Invalid inference token"):
        bo.LiveBackend(
            _retry_test_index().units,
            base_url="https://inference.test",
            token="bad",
            max_retries=3,
            retry_delay=1.0,
        )
    assert len(client.calls) == 1
    assert sleeps == []


# ---------------------------------------------------------------------------
# Task 1: dev/test split, confidence intervals, paired comparison
# ---------------------------------------------------------------------------


def test_split_assignment_is_deterministic_and_matches_committed_gold():
    gold = bo.load_gold(GOLD_FILE)
    stored = {q["id"]: q["split"] for q in gold["questions"]}
    assert set(stored.values()) == {"dev", "test"}
    dev = sum(1 for value in stored.values() if value == "dev")
    ratio = dev / len(stored)
    assert 0.65 <= ratio <= 0.75
    # Recomputing from a shuffled copy gives the same assignment.
    shuffled = {
        **gold,
        "questions": list(reversed([dict(q) for q in gold["questions"]])),
    }
    counts = bo.assign_splits(shuffled)
    assert {q["id"]: q["split"] for q in shuffled["questions"]} == stored
    assert counts["dev"] == dev
    assert counts["unassigned"] == 0
    # Stratification: every topic and every tag group appears in both splits.
    for topic in {q["topic"] for q in gold["questions"]}:
        splits = {q["split"] for q in gold["questions"] if q["topic"] == topic}
        assert splits == {"dev", "test"}, topic
    for flag in ("needsTable", "numeric", "spansPages"):
        splits = {
            q["split"]
            for q in gold["questions"]
            if q.get("answerable") and q.get(flag)
        }
        assert splits == {"dev", "test"}, flag
    # A singleton stratum follows the seeded hash threshold deterministically.
    tiny = _gold([_gold_question("ONLY", "Single?", expected=[_expected("x")], topic="solo")])
    tiny["questions"][0].pop("split")
    bo.assign_splits(tiny)
    expected = "dev" if bo.split_hash("ONLY") < bo.SPLIT_DEV_RATIO else "test"
    assert tiny["questions"][0]["split"] == expected


def test_validate_gold_requires_valid_split():
    gold = _gold(_valid_gold_questions())
    gold["questions"][0]["split"] = "prod"
    report = bo.validate_gold(gold)
    assert report["ok"] is False
    assert any("split must be 'dev' or 'test'" in error for error in report["errors"])
    gold["questions"][0].pop("split")
    report = bo.validate_gold(gold)
    assert any("split must be 'dev' or 'test'" in error for error in report["errors"])
    assert report["counts"]["unassigned"] == 1


def test_filter_gold_by_split():
    gold = _gold(
        [
            _gold_question("D1", "Dev one?", expected=[_expected("a")], split="dev"),
            _gold_question("T1", "Test one?", expected=[_expected("b")], split="test"),
            _gold_question("D2", "Dev two?", answerable=False, split="dev"),
        ]
    )
    dev = bo.filter_gold_by_split(gold, "dev")
    test = bo.filter_gold_by_split(gold, "test")
    all_q = bo.filter_gold_by_split(gold, "all")
    assert [q["id"] for q in dev["questions"]] == ["D1", "D2"]
    assert [q["id"] for q in test["questions"]] == ["T1"]
    assert len(all_q["questions"]) == 3
    assert len(gold["questions"]) == 3  # original untouched
    with pytest.raises(ValueError):
        bo.filter_gold_by_split(gold, "validation")


def test_wilson_interval_and_ci_fields():
    assert bo.wilson_interval(0, 0) == (0.0, 0.0)
    low, high = bo.wilson_interval(50, 100)
    assert low == pytest.approx(0.4038, abs=0.001)
    assert high == pytest.approx(0.5962, abs=0.001)
    low_small, high_small = bo.wilson_interval(5, 10)
    assert low_small <= 0.5 <= high_small
    assert (high_small - low_small) > (high - low)  # smaller n -> wider interval
    zero_low, zero_high = bo.wilson_interval(0, 10)
    assert zero_low == 0.0 and 0.0 < zero_high < 0.35

    target_text = "We suggest at least 30 mL/kg crystalloid for septic shock in the first 3 h."
    chunks = [_chunk(target_text, section="Fluids")]
    index = bo.build_strategy_index(
        [_doc("doc-a.pdf", chunks)], bo.STRATEGY_BY_ID["S0"], FakeCounter(), max_tokens=500
    )
    backend = bo.OfflineBackend(index.units)
    gold = _gold(
        [
            _gold_question(
                "Q1",
                "How much crystalloid for septic shock in the first 3 hours?",
                expected=[_expected(target_text)],
                numeric=True,
            ),
            _gold_question(
                "Q2",
                "What mean arterial pressure threshold is recommended?",
                expected=[_expected("Not present anywhere.")],
                numeric=True,
            ),
        ]
    )
    metrics = bo.evaluate_strategy(index, gold, backend, bo.BakeoffConfig(), FakeCounter())
    for key in (
        "recall_at_5_before_rerank_ci95",
        "recall_at_5_after_rerank_ci95",
        "recall_at_10_after_rerank_ci95",
        "answer_in_context_ci95",
    ):
        ci = metrics[key]
        assert ci["n"] == 2
        assert ci["low"] <= ci["high"]
        assert 0.0 <= ci["low"] and ci["high"] <= 1.0
    assert metrics["recall_at_5_after_rerank_ci95"]["hits"] == 1
    assert metrics["recall_at_5_after_rerank_ci95"]["low"] < 0.5 < metrics["recall_at_5_after_rerank_ci95"]["high"]
    tag_ci = metrics["by_tag"]["numeric"]["recall_at_5_after_rerank_ci95"]
    assert tag_ci["hits"] == 1 and tag_ci["n"] == 2
    rows = {row["id"]: row for row in metrics["questions"]}
    assert rows["Q1"]["topic"] == "test"
    assert rows["Q1"]["first_hit_rank_before_rerank"] == 1


def test_mcnemar_and_paired_comparison_counts_and_noise():
    assert bo.mcnemar_exact_p(0, 0) == 1.0
    assert bo.mcnemar_exact_p(1, 1) == pytest.approx(1.0)
    assert bo.mcnemar_exact_p(0, 6) == pytest.approx(0.03125)
    assert bo.mcnemar_exact_p(0, 5) == pytest.approx(0.0625)

    def row(qid: str, *, hit: bool, rank: int | None, aic: bool = True) -> dict[str, Any]:
        return {
            "id": qid,
            "topic": "test",
            "answerable": True,
            "tags": [],
            "recall_at_5_after_rerank": hit,
            "recall_at_10_after_rerank": hit,
            "answer_in_context": aic,
            "first_hit_rank": rank,
        }

    baseline_rows = [
        row("Q1", hit=True, rank=1),
        row("Q2", hit=True, rank=2),
        row("Q3", hit=True, rank=3),
    ]
    current_rows = [
        row("Q1", hit=False, rank=None, aic=False),
        row("Q2", hit=True, rank=1),
        row("Q3", hit=True, rank=2),
        row("Q4", hit=True, rank=4),
        row("Q5", hit=True, rank=5),
    ]
    strategies = {
        "S0": {"metrics": {"questions": baseline_rows}},
        "S2": {"metrics": {"questions": current_rows}},
    }
    paired = bo.paired_comparison(strategies, "S0")
    assert paired["available"] is True
    item = paired["strategies"]["S2"]["metrics"]["recall_at_5_after_rerank"]
    assert item["gained_ids"] == ["Q4", "Q5"]
    assert item["lost_ids"] == ["Q1"]
    assert item["net"] == 1
    assert item["mcnemar_p"] == pytest.approx(1.0)
    assert item["distinguishable"] is False
    assert "not distinguishable from noise" in item["noise_statement"]
    changed = paired["strategies"]["S2"]["changed_questions"]
    assert [(c["id"], c["direction"]) for c in changed] == [
        ("Q1", "lost"),
        ("Q4", "gained"),
        ("Q5", "gained"),
    ]
    assert changed[0]["baseline_rank"] == 1 and changed[0]["current_rank"] is None

    # Six gained and zero lost is distinguishable from noise at p < 0.05.
    strong_rows = [row(f"N{i}", hit=False, rank=None) for i in range(6)]
    strong_current = [row(f"N{i}", hit=True, rank=1) for i in range(6)]
    strong = bo.paired_comparison(
        {
            "S0": {"metrics": {"questions": strong_rows}},
            "S2": {"metrics": {"questions": strong_current}},
        },
        "S0",
    )
    strong_item = strong["strategies"]["S2"]["metrics"]["recall_at_5_after_rerank"]
    assert strong_item["gained"] == 6 and strong_item["lost"] == 0
    assert strong_item["distinguishable"] is True
    assert "distinguishable from noise" in strong_item["noise_statement"]
    missing = bo.paired_comparison({"S2": {"metrics": {"questions": []}}}, "S0")
    assert missing["available"] is False


def test_run_bakeoff_split_filtering_and_final_flag(monkeypatch: pytest.MonkeyPatch):
    _fake_run_setup(monkeypatch)
    dev_text = "We suggest at least 30 mL/kg crystalloid for septic shock within 3 hours."
    test_text = "Unrelated page text about follow-up clinics."
    gold = _gold(
        [
            _gold_question(
                "Q1",
                "How much crystalloid for septic shock within 3 hours?",
                expected=[_expected(dev_text, page=2)],
                split="dev",
            ),
            _gold_question(
                "Q2",
                "What follow-up clinics are mentioned?",
                expected=[_expected(test_text, page=3)],
                split="test",
                numeric=True,
            ),
            _gold_question("OOC1", "hyperbaric oxygen decompression sickness", answerable=False, split="dev"),
        ]
    )
    validation = bo.validate_gold(gold)
    settings = SimpleNamespace(
        embedding_model="fake-model",
        rrf_k=60,
        vector_candidate_limit=80,
        min_rerank=0.30,
        top_k=12,
        section_cap=3,
        mmr_enabled=True,
        mmr_lambda=0.7,
        rerank_max_chars=4000,
        parent_expansion_budget_tokens=800,
        chunk_max_tokens=500,
    )
    with pytest.raises(SystemExit, match="--final"):
        bo.run_bakeoff(
            [Path("doc-a.pdf")],
            gold,
            validation,
            strategies=["S0"],
            settings=settings,
            counter=FakeCounter(),
            split="test",
        )
    dev_result = bo.run_bakeoff(
        [Path("doc-a.pdf")],
        gold,
        validation,
        strategies=["S0"],
        settings=settings,
        counter=FakeCounter(),
    )
    assert dev_result["split"]["name"] == "dev"
    assert dev_result["split"]["final"] is False
    assert dev_result["strategies"]["S0"]["metrics"]["questions_total"] == 2
    ids = {row["id"] for row in dev_result["strategies"]["S0"]["metrics"]["questions"]}
    assert ids == {"Q1", "OOC1"}
    test_result = bo.run_bakeoff(
        [Path("doc-a.pdf")],
        gold,
        validation,
        strategies=["S0"],
        settings=settings,
        counter=FakeCounter(),
        split="test",
        final=True,
    )
    assert test_result["split"]["name"] == "test"
    assert test_result["split"]["final"] is True
    assert test_result["strategies"]["S0"]["metrics"]["questions_total"] == 1
    assert test_result["strategies"]["S0"]["metrics"]["questions"][0]["id"] == "Q2"
    all_result = bo.run_bakeoff(
        [Path("doc-a.pdf")],
        gold,
        validation,
        strategies=["S0"],
        settings=settings,
        counter=FakeCounter(),
        split="all",
        final=True,
    )
    assert all_result["strategies"]["S0"]["metrics"]["questions_total"] == 3
    markdown = bo.render_markdown(test_result)
    assert "Split: test (FINAL" in markdown
    assert "not final" not in markdown


def test_cli_rejects_test_split_without_final(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    gold = _gold(_valid_gold_questions())
    path = tmp_path / "gold.json"
    path.write_text(json.dumps(gold), encoding="utf-8")
    assert bo.main(["--gold", str(path), "--validate-gold", "--split", "test"]) == 2
    assert "--final" in capsys.readouterr().err
    assert bo.main(["--gold", str(path), "--validate-gold", "--split", "test", "--final"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["split"]["name"] == "test"
    assert output["split"]["final"] is True


def test_render_markdown_includes_ci_paired_and_loss_gain():
    base_rows = [
        {
            "id": "Q1",
            "topic": "sepsis",
            "answerable": True,
            "tags": ["numeric"],
            "recall_at_5_after_rerank": True,
            "recall_at_10_after_rerank": True,
            "answer_in_context": True,
            "first_hit_rank": 1,
        },
        {
            "id": "Q2",
            "topic": "vte",
            "answerable": True,
            "tags": ["table"],
            "recall_at_5_after_rerank": False,
            "recall_at_10_after_rerank": False,
            "answer_in_context": False,
            "first_hit_rank": None,
        },
    ]
    current_rows = [
        {**base_rows[0], "recall_at_5_after_rerank": False, "first_hit_rank": None, "answer_in_context": False},
        {**base_rows[1], "recall_at_5_after_rerank": True, "recall_at_10_after_rerank": True, "first_hit_rank": 3, "answer_in_context": True},
    ]
    strategies = {
        "S0": _entry(_metrics(questions=base_rows)),
        "S2": _entry(
            _metrics(
                recall_at_5_after_rerank=0.5,
                recall_at_5_after_rerank_ci95={"hits": 1, "n": 2, "low": 0.0945, "high": 0.9055},
                questions=current_rows,
            )
        ),
    }
    result = {
        "generated_at": "2026-12-20T00:00:00+00:00",
        "backend": {"name": "offline-proxy", "description": "test"},
        "gold": {"counts": {"answerable": 2, "out_of_corpus": 0, "needs_table": 1, "numeric": 1, "spans_pages": 0}},
        "split": {"name": "dev", "final": False, "baseline": "S0"},
        "strategies": strategies,
        "decision": {"winner": "S2", "rule": "test rule", "eligibility": {}},
        "paired_vs_baseline": bo.paired_comparison(strategies, "S0"),
    }
    markdown = bo.render_markdown(result)
    assert "Split: dev (not final); baseline for paired comparison: S0" in markdown
    assert "Recall@5 post [95% CI]" in markdown
    assert "[9.4-90.5]" in markdown
    assert "## Paired comparison vs baseline S0" in markdown
    assert "not distinguishable from noise" in markdown
    assert "## Per-question loss/gain vs baseline S0 (Recall@5 after rerank)" in markdown
    assert "| S2 | Q1 | sepsis | numeric | lost | 1 | - | yes -> no |" in markdown
    assert "| S2 | Q2 | vte | table | gained | - | 3 | no -> yes |" in markdown


def test_non_evidence_policy_filters_index_and_reports_units() -> None:
    clinical = _chunk("We recommend norepinephrine as first-line vasopressor.", page=1, unit_type="rec")
    clinical["evidenceEligible"] = True
    clinical["nonEvidenceType"] = None
    toc = _chunk(
        "7.2.6 Anticoagulation in patients undergoing catheter ablation .... 46",
        page=2,
        unit_type="child",
    )
    toc["evidenceEligible"] = False
    toc["nonEvidenceType"] = "toc"
    doc = _doc("doc-a.pdf", [clinical, toc])
    counter = FakeCounter()
    strategy = bo.STRATEGY_BY_ID["S2"]
    included = bo.build_strategy_index([doc], strategy, counter)
    assert len(included.units) == 2
    assert included.non_evidence_units == 0
    excluded = bo.build_strategy_index(
        [doc], strategy, counter, non_evidence_policy="exclude"
    )
    assert len(excluded.units) == 1
    assert excluded.units[0].evidence_eligible is True
    assert excluded.non_evidence_units == 1
    assert excluded.non_evidence_by_type == {"toc": 1}
    metrics = bo.index_metrics(excluded, counter, max_tokens=500)
    assert metrics["non_evidence_policy"] == "exclude"
    assert metrics["non_evidence_units_filtered"] == 1
    assert metrics["non_evidence_by_type"] == {"toc": 1}
    assert metrics["units_embeddable"] == 1
    assert metrics["units_embeddable_before_filter"] == 2
