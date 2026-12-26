"""Synthetic tests for scripts/embedder_bakeoff.py (PROMPT_A3 E2)."""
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
SCRIPT = ROOT / "scripts" / "embedder_bakeoff.py"
BAKEOFF_SCRIPT = ROOT / "scripts" / "chunk_bakeoff.py"
AUDIT_SCRIPT = ROOT / "scripts" / "chunk_audit.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


if "chunk_bakeoff" not in sys.modules:
    _load_module("chunk_bakeoff", BAKEOFF_SCRIPT)
if "chunk_audit" not in sys.modules:
    _load_module("chunk_audit", AUDIT_SCRIPT)

eb = _load_module("embedder_bakeoff", SCRIPT)
bo = sys.modules["chunk_bakeoff"]


class FakeCounter:
    def __init__(self, max_seq_length: int = 350) -> None:
        self.name = "fake-tokenizer"
        self.max_seq_length = max_seq_length

    def count(self, text: str) -> int:
        return len(str(text or "").split())

    def info(self) -> dict[str, Any]:
        return {"name": self.name, "maxSeqLength": self.max_seq_length, "estimated": True}


def _hash12(text: str) -> str:
    return chunker.content_hash(chunker.normalize(text))[:12]


def _chunk(
    text: str,
    *,
    page: int = 1,
    section: str = "Section 1",
    section_path: list[str] | None = None,
    unit_type: str = "child",
    table: bool = False,
    context_header: str = "",
    parent_key: str | None = None,
    recommendation: Any = None,
    grade: str = "",
) -> dict[str, Any]:
    return {
        "text": text,
        "page": page,
        "pageStart": page,
        "pageEnd": page,
        "section": section,
        "sectionPath": section_path or [section],
        "unitType": unit_type,
        "table": table,
        "flags": {},
        "contextHeader": context_header,
        "contentHash": chunker.content_hash(text),
        "parentKey": parent_key,
        "recommendation": recommendation,
        "grade": grade,
        "boilerplateKeys": [],
    }


def _expected(text: str, *, document_id: str = "doc-a.pdf", page: int = 1) -> dict[str, Any]:
    return {
        "documentId": document_id,
        "page": page,
        "textHash": _hash12(text),
        "text": chunker.normalize(text),
    }


def _question(
    qid: str,
    question: str,
    *,
    expected: list[dict[str, Any]] | None = None,
    answerable: bool = True,
    needs_table: bool = False,
    numeric: bool = False,
    spans_pages: bool = False,
    split: str = "dev",
) -> dict[str, Any]:
    return {
        "id": qid,
        "topic": "test",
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


def _synthetic_corpus(tmp_path: Path, *, n_filler: int = 0) -> tuple[list[dict[str, Any]], Path, Path]:
    parent = _chunk(
        "We recommend administering 30 mL/kg crystalloid for septic shock within 3 hours. "
        "Needle target evidence about fluid resuscitation.",
        page=1,
        section="Resuscitation",
        section_path=["Sepsis", "Resuscitation"],
        unit_type="parent",
        parent_key="p0",
        context_header="Test Guideline · Resuscitation · p.1",
    )
    target = _chunk(
        "Needle target evidence about fluid resuscitation in septic shock.",
        page=1,
        section="Resuscitation",
        section_path=["Sepsis", "Resuscitation"],
        unit_type="rec",
        recommendation="1",
        grade="Strong",
        context_header="Test Guideline · Resuscitation · p.1",
    )
    table_chunk = _chunk(
        "Table 1. Needle numeric dosing for septic shock vasopressor infusion.",
        page=2,
        section="Dosing",
        section_path=["Sepsis", "Dosing"],
        table=True,
        context_header="Test Guideline · Dosing · p.2",
    )
    other = _chunk(
        "General supportive care for critically ill patients in the intensive care unit.",
        page=3,
        section="Supportive care",
        section_path=["General", "Supportive care"],
        context_header="Test Guideline · Supportive care · p.3",
    )
    chunks = [parent, target, table_chunk, other]
    for index in range(n_filler):
        chunks.append(
            _chunk(
                f"Filler clinical statement number {index} about routine monitoring.",
                page=4,
                section="Monitoring",
                section_path=["General", "Monitoring"],
                context_header="Test Guideline · Monitoring · p.4",
            )
        )
    cache = {"doc-a.pdf": {eb.DEFAULT_VARIANT_KEY: chunks}}
    pages = [
        {
            "documentId": "doc-a.pdf",
            "pageCount": 4,
            "pages": [
                {
                    "page": page,
                    "text": f"Clinical guidance text for page {page} with recommendations.",
                }
                for page in range(1, 5)
            ],
        }
    ]
    chunk_cache_path = tmp_path / "chunks.json"
    pages_path = tmp_path / "pages.json"
    chunk_cache_path.write_text(json.dumps(cache), encoding="utf-8")
    pages_path.write_text(json.dumps(pages), encoding="utf-8")
    documents = eb.load_corpus(chunk_cache_path, pages_path)
    return documents, chunk_cache_path, pages_path


def _config(**overrides: Any) -> Any:
    base: dict[str, Any] = {
        "rrf_k": 60,
        "candidate_limit": 80,
        "min_rerank": 0.30,
        "top_k": 12,
        "section_cap": 3,
        "mmr_enabled": False,
        "mmr_lambda": 0.7,
        "rerank_max_chars": 2000,
        "dedupe_per_page": 3,
        "parent_budget_tokens": 800,
        "embedder_limit": 350,
        "chunk_max_tokens": 500,
        "rerank_candidate_limit": 0,
        "non_evidence_policy": "exclude",
    }
    base.update(overrides)
    return bo.BakeoffConfig(**base)


def _settings(**overrides: Any) -> SimpleNamespace:
    base: dict[str, Any] = {
        "embedding_model": "fake-model",
        "rrf_k": 60,
        "vector_candidate_limit": 80,
        "min_rerank": 0.30,
        "top_k": 12,
        "section_cap": 3,
        "mmr_enabled": False,
        "mmr_lambda": 0.7,
        "rerank_max_chars": 2000,
        "parent_expansion_budget_tokens": 800,
        "chunk_max_tokens": 500,
        "non_evidence_policy": "exclude",
        "colab_base_url": "https://inference.test",
        "colab_token": "tok",
        "colab_timeout_seconds": 60.0,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def _fake_request_factory(
    *,
    embed_vector_fn: Any | None = None,
    rerank_score_fn: Any | None = None,
    peak_embed: float = 900.0,
    peak_rerank: float = 1200.0,
):
    calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def default_vector(text: str, embedder_id: str | None) -> list[float]:
        lowered = text.lower()
        if "needle" in lowered:
            return [1.0, 0.0, 0.0, 0.0]
        return [0.0, 1.0, 0.0, 0.0]

    def default_score(query: str, doc: str, reranker_id: str | None) -> float:
        return 0.9 if "needle" in doc.lower() else 0.1

    def fake_request(self, method, path, payload=None):
        calls.append((method, path, payload))
        if path == "/health":
            return {
                "ok": True,
                "embedding_model": "embed-test",
                "reranker_model": "rerank-test",
                "peak_vram_mb": 500.0,
            }
        if path == "/embed":
            texts = payload["texts"]
            vectors = [
                (embed_vector_fn or default_vector)(text, payload.get("embedder_id"))
                for text in texts
            ]
            return {
                "vectors": vectors,
                "embedder_id": payload.get("embedder_id"),
                "mode": payload.get("mode"),
                "dim": len(vectors[0]) if vectors else 0,
                "peak_vram_mb": peak_embed,
            }
        if path == "/rerank":
            docs = payload["documents"]
            return {
                "scores": [
                    (rerank_score_fn or default_score)(payload["query"], doc, payload.get("reranker_id"))
                    for doc in docs
                ],
                "score_activation": "sigmoid",
                "reranker_id": payload.get("reranker_id"),
                "peak_vram_mb": peak_rerank,
            }
        raise AssertionError(f"unexpected path {path}")

    return fake_request, calls


# ---------------------------------------------------------------------------
# Corpus loading and header modes
# ---------------------------------------------------------------------------


def test_load_corpus_derives_title_signals_and_units(tmp_path: Path):
    documents, _, _ = _synthetic_corpus(tmp_path)
    assert len(documents) == 1
    doc = documents[0]
    assert doc["documentId"] == "doc-a.pdf"
    assert doc["title"] == "Test Guideline"
    assert doc["page_count"] == 4
    assert set(doc["page_signals"]) == {1, 2, 3, 4}
    index = eb.build_base_index(documents, FakeCounter())
    assert len(index.units) == 3
    assert index.non_evidence_policy == "exclude"


def test_header_mode_changes_only_embedding_input(tmp_path: Path):
    documents, _, _ = _synthetic_corpus(tmp_path)
    counter = FakeCounter()
    base = eb.build_base_index(documents, counter)
    structured = eb.apply_header_mode(base, documents, "structured")
    assert [u.id for u in base.units] == [u.id for u in structured.units]
    assert [u.text for u in base.units] == [u.text for u in structured.units]
    assert [u.rerank_input for u in base.units] == [u.rerank_input for u in structured.units]
    for plain, with_header in zip(base.units, structured.units, strict=True):
        assert plain.embedding_input != with_header.embedding_input
        assert with_header.embedding_input.startswith("Test Guideline · ")
        assert " > " in with_header.embedding_input.split("\n", 1)[0]
        assert plain.embedding_input == with_header.embedding_input.split("\n", 1)[1]
    assert any("Rec 1" in u.embedding_input for u in structured.units)
    assert eb.apply_header_mode(base, documents, "none") is base
    with pytest.raises(SystemExit):
        eb.apply_header_mode(base, documents, "bogus")


# ---------------------------------------------------------------------------
# First stage (no reranker)
# ---------------------------------------------------------------------------


def test_retrieve_no_rerank_skips_rerank_and_builds_context(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    documents, _, _ = _synthetic_corpus(tmp_path)
    index = eb.build_base_index(documents, FakeCounter())
    fake_request, calls = _fake_request_factory()
    monkeypatch.setattr(bo.LiveBackend, "_request", fake_request)
    backend = bo.LiveBackend(
        index.units,
        base_url="https://inference.test",
        token="tok",
        embedder_id="pubmedbert_msmarco",
        reranker_id="bge_reranker_large",
    )
    try:
        config = _config(top_k=2)
        result = eb.retrieve_no_rerank(index, backend, "needle fluid", config, FakeCounter())
        assert not any(path == "/rerank" for _, path, _ in calls)
        assert result["before_rerank"]
        assert result["final_ids"] == result["before_rerank"][:2]
        assert result["context_tokens"] > 0
        assert "Needle target" in result["context"]
        assert result["latency_ms"] >= 0.0
        assert 0.0 <= result["top1_cosine"] <= 1.0
        assert len(result["before_rerank"]) <= config.candidate_limit * 4
    finally:
        backend.close()


def test_metrics_include_recall_at_20_and_50_before_rerank(tmp_path: Path):
    # 25 units: target unit is ranked below 10 but inside 50 by dense order.
    chunks = [
        _chunk(
            "Needle top unit about fluid resuscitation.",
            page=1,
            section="A",
            section_path=["A"],
            context_header="Guideline · A · p.1",
        )
    ]
    for index in range(1, 25):
        text = f"Clinical statement number {index} about routine care."
        if index == 12:
            text = "Target expected statement about fluid balance in septic shock."
        chunks.append(
            _chunk(
                text,
                page=1,
                section="A",
                section_path=["A"],
                context_header="Guideline · A · p.1",
            )
        )
    documents = [
        {
            "documentId": "doc-a.pdf",
            "title": "Guideline",
            "chunks": chunks,
            "pageCount": 1,
            "page_signals": {1: None},
            "page_count": 1,
        }
    ]
    index = eb.build_base_index(documents, FakeCounter(), non_evidence_policy="include")
    counter = FakeCounter()
    config = _config(top_k=50, mmr_enabled=False)
    gold = _gold(
        [
            _question(
                "Q1",
                "zzzznomatch",
                expected=[_expected(chunks[12]["text"])],
                needs_table=False,
            )
        ]
    )

    class StubBackend(bo._BackendBase):
        def embed(
            self, texts: list[str], mode: str = "document", embedder_id: str | None = None
        ) -> list[list[float]]:
            # Query embedding [1, 0]; unit vectors ordered by chunk length so
            # the expected unit lands in the 11..20 window.
            vectors = []
            for text in texts:
                vectors.append([float(len(text)), 1.0])
            return vectors

        def rerank(
            self, query: str, pairs: list[str], reranker_id: str | None = None
        ) -> list[float]:
            raise AssertionError("rerank must not be called")

    vectors = [[float(len(chunk["text"])), 1.0] for chunk in chunks]
    backend = StubBackend(index.units, vectors, dim=2)
    # Query embedding is len(query)=11 -> tiny similarity; override embed.
    backend.embed = lambda texts, mode="document", embedder_id=None: [[1.0, 0.0] for _ in texts]  # type: ignore[method-assign]
    metrics = eb.evaluate_config(
        index, gold, backend, config, counter, use_reranker=False, resamples=200, seed=7
    )
    row = metrics["questions"][0]
    assert "recall_at_5_before_rerank" in row
    assert "recall_at_10_before_rerank" in row
    assert "recall_at_20_before_rerank" in row
    assert "recall_at_50_before_rerank" in row
    assert "mrr_before_rerank" in row
    assert "recall_at_5_after_rerank" not in row
    assert metrics["reranked"] is False
    assert metrics["ooc_exposure_by_construction"] is True
    assert metrics["recall_at_50_before_rerank"] >= metrics["recall_at_20_before_rerank"]
    assert metrics["recall_at_20_before_rerank"] >= metrics["recall_at_10_before_rerank"]
    assert "recall_at_10_before_rerank_ci95" in metrics
    assert "mrr_before_rerank_ci95" in metrics
    assert "answer_in_context_ci95" in metrics
    assert set(metrics["by_tag"]) == {"table", "numeric", "spans_pages"}


# ---------------------------------------------------------------------------
# With reranker and OOC threshold
# ---------------------------------------------------------------------------


def test_evaluate_config_reranker_threshold_and_ooc(tmp_path: Path):
    documents, _, _ = _synthetic_corpus(tmp_path)
    index = eb.build_base_index(documents, FakeCounter())
    counter = FakeCounter()
    config = _config(min_rerank=0.30, top_k=12)
    gold = _gold(
        [
            _question(
                "Q1",
                "needle fluid",
                expected=[_expected("Needle target evidence about fluid resuscitation in septic shock.", page=1)],
                needs_table=False,
            ),
            _question("OOC1", "needle unrelated", answerable=False),
        ]
    )

    def score(query: str, doc: str, reranker_id: str | None) -> float:
        return 0.9 if "needle target" in doc.lower() else 0.2

    class StubBackend(bo._BackendBase):
        def __init__(self) -> None:
            vectors = []
            for unit in index.units:
                if "needle" in unit.embedding_input.lower():
                    vectors.append([1.0, 0.0])
                else:
                    vectors.append([0.0, 1.0])
            super().__init__(index.units, vectors, dim=2)
            self.rerank_calls = 0

        def embed(
            self, texts: list[str], mode: str = "document", embedder_id: str | None = None
        ) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

        def rerank(
            self, query: str, pairs: list[str], reranker_id: str | None = None
        ) -> list[float]:
            self.rerank_calls += 1
            if query != "needle fluid":
                return [0.2 for _ in pairs]
            return [0.9 if "needle target" in pair.lower() else 0.2 for pair in pairs]

    backend = StubBackend()
    metrics = eb.evaluate_config(
        index, gold, backend, config, counter, use_reranker=True, resamples=100, seed=3
    )
    assert backend.rerank_calls >= 1
    assert metrics["reranked"] is True
    assert metrics["min_rerank"] == 0.30
    rows = {row["id"]: row for row in metrics["questions"]}
    assert rows["Q1"]["recall_at_5_after_rerank"] is True
    assert rows["Q1"]["mrr"] == 1.0
    assert rows["Q1"]["answer_in_context"] is True
    # Every OOC top-5 score is 0.2 < 0.30 -> no false retrieve.
    assert rows["OOC1"]["false_retrieve_top5"] is False
    assert metrics["out_of_corpus_false_retrieve_top5"] == 0
    assert metrics["recall_at_10_after_rerank"] == 1.0
    assert "recall_at_10_after_rerank_ci95" in metrics

    # Raising scores above threshold turns the OOC false retrieve on.
    config_high = _config(min_rerank=0.10)
    backend2 = StubBackend()
    metrics2 = eb.evaluate_config(
        index, gold, backend2, config_high, counter, use_reranker=True, resamples=100, seed=3
    )
    assert metrics2["out_of_corpus_false_retrieve_top5"] == 1
    assert metrics2["out_of_corpus_false_retrieve_top1"] == 1


# ---------------------------------------------------------------------------
# Bootstrap CI and paired comparison
# ---------------------------------------------------------------------------


def test_bootstrap_ci_is_deterministic_and_bounded():
    values = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]
    first = eb.bootstrap_ci(values, resamples=500, seed=11)
    second = eb.bootstrap_ci(values, resamples=500, seed=11)
    assert first == second
    assert first["point"] == pytest.approx(sum(values) / len(values), abs=1e-4)
    assert first["low"] <= first["point"] <= first["high"]
    assert first["half_width"] == pytest.approx((first["high"] - first["low"]) / 2.0, abs=1e-4)
    assert first["resamples"] == 500
    all_ones = eb.bootstrap_ci([1.0, 1.0, 1.0], resamples=100, seed=1)
    assert all_ones["low"] == all_ones["high"] == all_ones["point"] == 1.0
    empty = eb.bootstrap_ci([], resamples=100, seed=1)
    assert empty["point"] == 0.0


def _metrics_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [row for row in rows if row.get("answerable")]
    n = len(answerable)
    out: dict[str, Any] = {"questions": rows}
    for key in (
        "recall_at_5_before_rerank",
        "recall_at_10_before_rerank",
        "recall_at_20_before_rerank",
        "recall_at_50_before_rerank",
        "recall_at_5_after_rerank",
        "recall_at_10_after_rerank",
        "answer_in_context",
    ):
        if answerable and all(key in row for row in answerable):
            out[key] = sum(1 for row in answerable if row.get(key)) / n
    if answerable and all("mrr" in row for row in answerable):
        out["mrr"] = sum(float(row["mrr"]) for row in answerable) / n
    if answerable and all("mrr_before_rerank" in row for row in answerable):
        out["mrr_before_rerank"] = (
            sum(float(row["mrr_before_rerank"]) for row in answerable) / n
        )
    return out


def test_paired_vs_baseline_gained_lost_and_ci():
    base_rows = [
        {"id": "Q1", "answerable": True, "recall_at_10_before_rerank": True, "mrr": 0.5},
        {"id": "Q2", "answerable": True, "recall_at_10_before_rerank": False, "mrr": 0.0},
        {"id": "Q3", "answerable": True, "recall_at_10_before_rerank": True, "mrr": 1.0},
        {"id": "Q4", "answerable": False},
    ]
    cur_rows = [
        {"id": "Q1", "answerable": True, "recall_at_10_before_rerank": True, "mrr": 0.5},
        {"id": "Q2", "answerable": True, "recall_at_10_before_rerank": True, "mrr": 0.5},
        {"id": "Q3", "answerable": True, "recall_at_10_before_rerank": False, "mrr": 0.0},
        {"id": "Q4", "answerable": False},
    ]
    paired = eb.paired_vs_baseline(
        _metrics_rows(cur_rows), _metrics_rows(base_rows), resamples=200, seed=5
    )
    assert paired["n"] == 3
    metric = paired["metrics"]["recall_at_10_before_rerank"]
    assert metric["gained_ids"] == ["Q2"]
    assert metric["lost_ids"] == ["Q3"]
    assert metric["net"] == 0
    assert metric["baseline_hits"] == 2
    assert metric["current_hits"] == 2
    assert metric["mcnemar_p"] == 1.0
    assert metric["diff_ci95"]["point"] == 0.0
    mrr = paired["metrics"]["mrr"]
    assert "gained_ids" not in mrr
    assert mrr["diff_ci95"]["point"] == pytest.approx((0.5 + 0.5 + 0.0 - (0.5 + 0.0 + 1.0)) / 3, abs=1e-3)

    # All gained: diff CI low must be positive.
    all_gained = eb.paired_vs_baseline(
        _metrics_rows(
            [
                {"id": "Q1", "answerable": True, "recall_at_10_before_rerank": True},
                {"id": "Q2", "answerable": True, "recall_at_10_before_rerank": True},
            ]
        ),
        _metrics_rows(
            [
                {"id": "Q1", "answerable": True, "recall_at_10_before_rerank": False},
                {"id": "Q2", "answerable": True, "recall_at_10_before_rerank": False},
            ]
        ),
        resamples=100,
        seed=5,
    )
    entry = all_gained["metrics"]["recall_at_10_before_rerank"]
    assert entry["gained_ids"] == ["Q1", "Q2"]
    assert entry["diff_ci95"]["low"] > 0.0


# ---------------------------------------------------------------------------
# Decision rule
# ---------------------------------------------------------------------------


def test_evaluate_decision_checks_and_e5_flag():
    def entry(
        *,
        r10_pre: float,
        r10_after: float,
        table_pre: float,
        table_after: float,
        ooc: int,
        peak: float,
        p95: float,
        diff_low: float,
        half: float,
    ) -> dict[str, Any]:
        return {
            "embedding": {"peak_vram_mb": peak},
            "metrics": {
                "reranked": True,
                "recall_at_10_before_rerank": r10_pre,
                "recall_at_10_after_rerank": r10_after,
                "latency_ms_p95": p95,
                "out_of_corpus_false_retrieve_top5": ooc,
                "by_tag": {
                    "table": {
                        "recall_at_10_before_rerank": table_pre,
                        "recall_at_10_after_rerank": table_after,
                    }
                },
            },
            "paired_vs_baseline": {
                "metrics": {
                    "recall_at_10_before_rerank": {
                        "diff_ci95": {"point": r10_pre - 0.80, "low": diff_low, "high": diff_low + 2 * half, "half_width": half}
                    }
                }
            },
        }

    baseline = entry(
        r10_pre=0.80, r10_after=0.85, table_pre=0.70, table_after=0.75, ooc=0, peak=1000.0, p95=5000.0, diff_low=0.0, half=0.05
    )
    winner = entry(
        r10_pre=0.85, r10_after=0.88, table_pre=0.72, table_after=0.76, ooc=0, peak=4000.0, p95=6000.0, diff_low=0.01, half=0.04
    )
    decision = eb.evaluate_decision(winner, baseline)
    assert decision["eligible"] is True
    assert decision["recall_at_10_gain_pp"] == 5.0
    assert decision["needs_e5_screening"] is False
    assert all(decision["checks"][name] is True for name in (
        "recall_gain_at_least_3pp",
        "paired_ci_positive",
        "no_table_tag_loss",
        "ooc_false_top5_zero",
        "within_vram_budget",
        "within_latency_budget",
    ))

    failing = entry(
        r10_pre=0.81, r10_after=0.80, table_pre=0.60, table_after=0.76, ooc=1, peak=20000.0, p95=20000.0, diff_low=-0.02, half=0.07
    )
    decision_fail = eb.evaluate_decision(failing, baseline)
    assert decision_fail["eligible"] is False
    assert decision_fail["checks"]["recall_gain_at_least_3pp"] is False
    assert decision_fail["checks"]["paired_ci_positive"] is False
    assert decision_fail["checks"]["no_table_tag_loss"] is False
    assert decision_fail["checks"]["ooc_false_top5_zero"] is False
    assert decision_fail["checks"]["within_vram_budget"] is False
    assert decision_fail["checks"]["within_latency_budget"] is False
    assert decision_fail["needs_e5_screening"] is True
    assert any("ci_half_width" in reason for reason in decision_fail["reasons"])

    no_rerank = entry(
        r10_pre=0.85, r10_after=0.88, table_pre=0.72, table_after=0.76, ooc=0, peak=4000.0, p95=6000.0, diff_low=0.01, half=0.04
    )
    no_rerank["metrics"]["reranked"] = False
    decision_no_rerank = eb.evaluate_decision(no_rerank, baseline)
    assert decision_no_rerank["checks"]["ooc_false_top5_zero"] is None
    assert decision_no_rerank["eligible"] is False


# ---------------------------------------------------------------------------
# Live backend profile payloads and stats
# ---------------------------------------------------------------------------


def test_live_backend_sends_profile_ids_and_records_stats(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    documents, _, _ = _synthetic_corpus(tmp_path)
    index = eb.build_base_index(documents, FakeCounter())
    fake_request, calls = _fake_request_factory(peak_embed=900.0, peak_rerank=1200.0)
    monkeypatch.setattr(bo.LiveBackend, "_request", fake_request)
    backend = bo.LiveBackend(
        index.units,
        base_url="https://inference.test",
        token="tok",
        embedder_id="medcpt",
        reranker_id="bge_reranker_large",
        batch_size=2,
    )
    try:
        embed_calls = [payload for _, path, payload in calls if path == "/embed"]
        assert embed_calls
        assert all(payload["embedder_id"] == "medcpt" for payload in embed_calls)
        assert all(payload["mode"] == "document" for payload in embed_calls)
        assert backend.embed_stats["texts"] == len(index.units)
        assert backend.embed_stats["requests"] == math.ceil(len(index.units) / 2)
        assert backend.embed_stats["wall_ms"] >= 0.0
        assert backend.peak_vram_mb == 900.0
        backend.rerank("needle fluid", ["needle doc", "other doc"])
        rerank_calls = [payload for _, path, payload in calls if path == "/rerank"]
        assert rerank_calls[-1]["reranker_id"] == "bge_reranker_large"
        assert backend.rerank_stats["pairs"] == 2
        assert backend.rerank_stats["requests"] == 1
        assert backend.peak_vram_mb == 1200.0
    finally:
        backend.close()


def test_cache_key_changes_with_embedder_profile(tmp_path: Path):
    from app.rag.embedder_profiles import embedding_cache_key, get_embedder_profile

    a = get_embedder_profile("pubmedbert_msmarco")
    b = get_embedder_profile("bge_large_en_v1_5")
    assert embedding_cache_key(a, "document", "same text") != embedding_cache_key(
        b, "document", "same text"
    )


# ---------------------------------------------------------------------------
# End-to-end orchestration
# ---------------------------------------------------------------------------


def test_run_embedder_bakeoff_matrix_and_artifacts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    documents, _, _ = _synthetic_corpus(tmp_path)
    gold = _gold(
        [
            _question(
                "Q1",
                "needle fluid",
                expected=[_expected("Needle target evidence about fluid resuscitation in septic shock.", page=1)],
                needs_table=True,
            ),
            _question(
                "Q2",
                "vasopressor dosing",
                expected=[_expected("Table 1. Needle numeric dosing for septic shock vasopressor infusion.", page=2)],
                numeric=True,
            ),
            _question("Q3", "unrelated out of corpus question", answerable=False),
            _question(
                "T1",
                "test split question",
                expected=[_expected("General supportive care for critically ill patients in the intensive care unit.", page=3)],
                split="test",
            ),
        ]
    )
    fake_request, calls = _fake_request_factory()
    monkeypatch.setattr(bo.LiveBackend, "_request", fake_request)
    http_calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def fake_http_json(method, base_url, token, path, payload=None, timeout=60.0):
        http_calls.append((method, path, payload))
        if path == "/health":
            return {"ok": True, "peak_vram_mb": 700.0}
        if path == "/unload":
            return {"unloaded": [], "loaded": {}}
        if path == "/embed":
            return {"vectors": [[0.0, 1.0, 0.0, 0.0]], "peak_vram_mb": 800.0}
        raise AssertionError(path)

    monkeypatch.setattr(eb, "_http_json", fake_http_json)
    cache_dir = tmp_path / "cache"
    result = eb.run_embedder_bakeoff(
        documents,
        gold,
        embedder_ids=["pubmedbert_msmarco", "bge_large_en_v1_5"],
        header_modes=["structured", "none"],
        reranker_id="bge_reranker_large",
        include_no_rerank=True,
        settings=_settings(),
        counter=FakeCounter(),
        config=_config(),
        live_config={"base_url": "https://inference.test", "token": "tok", "timeout": 30.0},
        disk_cache_dir=cache_dir,
        split="dev",
        final=False,
        resamples=100,
        seed=9,
        unload_between=True,
        warmup=True,
    )
    assert result["phase"] == "E2"
    assert result["split"]["name"] == "dev"
    assert result["split"]["counts"]["total"] == 3
    assert result["split"]["counts"]["answerable"] == 2
    assert result["split"]["counts"]["out_of_corpus"] == 1
    expected_keys = {
        f"{embedder}|header={header}|rerank={rerank}"
        for embedder in ("pubmedbert_msmarco", "bge_large_en_v1_5")
        for header in ("structured", "none")
        for rerank in ("bge_reranker_large", "none")
    }
    assert set(result["results"]) == expected_keys
    baseline_key = "pubmedbert_msmarco|header=none|rerank=bge_reranker_large"
    baseline = result["results"][baseline_key]
    assert baseline["is_baseline"] is True
    assert baseline["paired_vs_baseline"] is None
    assert baseline["decision"] is None
    candidate_key = "bge_large_en_v1_5|header=none|rerank=bge_reranker_large"
    candidate = result["results"][candidate_key]
    assert candidate["is_baseline"] is False
    assert candidate["paired_vs_baseline"]["n"] == 2
    assert candidate["decision"]["checks"]["ooc_false_top5_zero"] is not None
    assert candidate["embedding"]["dim"] == 4
    assert candidate["embedding"]["vector_bytes_f32"] == 16
    assert candidate["embedding"]["embed_texts"] == 3
    assert candidate["embedding"]["embed_requests"] == 1
    assert candidate["embedding"]["embed_ms_per_1000_units"] is not None
    assert candidate["embedding"]["peak_vram_mb"] >= 900.0
    assert candidate["profile"]["id"] == "bge_large_en_v1_5"
    # No-rerank config never calls /rerank and marks OOC exposure as by construction.
    no_rerank_key = "bge_large_en_v1_5|header=none|rerank=none"
    no_rerank = result["results"][no_rerank_key]
    assert no_rerank["metrics"]["reranked"] is False
    assert no_rerank["metrics"]["ooc_exposure_by_construction"] is True
    assert no_rerank["decision"]["checks"]["ooc_false_top5_zero"] is None
    # Payloads carry profile ids and the selected reranker id.
    assert any(
        payload.get("embedder_id") == "bge_large_en_v1_5"
        for _, path, payload in calls
        if path == "/embed" and payload
    )
    rerank_payloads = [payload for _, path, payload in calls if path == "/rerank" and payload]
    assert rerank_payloads
    assert all(payload["reranker_id"] == "bge_reranker_large" for payload in rerank_payloads)
    # Warmup once per embedder, unload once per embedder, health per config.
    warmups = [p for m, path, p in http_calls if path == "/embed"]
    assert len(warmups) == 2
    assert {p["embedder_id"] for p in warmups} == {"pubmedbert_msmarco", "bge_large_en_v1_5"}
    unloads = [p for m, path, p in http_calls if path == "/unload"]
    assert len(unloads) == 2
    assert all(p["kind"] == "embedder" for p in unloads)
    assert {p["id"] for p in unloads} == {"pubmedbert_msmarco", "bge_large_en_v1_5"}
    # Per-(embedder, header) disk cache files were created and used; setting
    # (b) reuses the unit embeddings cached by setting (a).
    files = sorted(path.name for path in cache_dir.glob("*.sqlite"))
    assert len(files) == 4
    assert candidate["embedding"]["embed_timing_carried_from"] == no_rerank_key
    assert no_rerank["embedding"]["embed_texts"] == 3
    assert "embed_timing_carried_from" not in no_rerank["embedding"]
    # Ranking and shortlist are populated.
    assert result["ranking"]
    assert result["shortlist"]
    # Markdown renders the key tables.
    markdown = eb.render_markdown(result)
    assert "Embedder bake-off" in markdown
    assert "R@10 pre" in markdown
    assert "bge_large_en_v1_5" in markdown
    assert "Shortlist" in markdown
    assert "dev split" in markdown.lower()
    # JSON-serialisable.
    json.dumps(result)


def test_run_embedder_bakeoff_split_guard_and_missing_baseline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    documents, _, _ = _synthetic_corpus(tmp_path)
    gold = _gold([_question("Q1", "needle fluid", expected=[_expected("Needle target evidence about fluid resuscitation in septic shock.", page=1)])])
    fake_request, _ = _fake_request_factory()
    monkeypatch.setattr(bo.LiveBackend, "_request", fake_request)
    monkeypatch.setattr(
        eb,
        "_http_json",
        lambda method, base_url, token, path, payload=None, timeout=60.0: {"ok": True}
        if path == "/health"
        else {"unloaded": [], "loaded": {}},
    )
    with pytest.raises(SystemExit):
        eb.run_embedder_bakeoff(
            documents,
            gold,
            embedder_ids=["bge_large_en_v1_5"],
            header_modes=["none"],
            reranker_id="bge_reranker_large",
            include_no_rerank=False,
            settings=_settings(),
            counter=FakeCounter(),
            config=_config(),
            live_config={"base_url": "https://inference.test", "token": "tok"},
            split="test",
            final=False,
        )
    # Candidate only (no baseline in run): paired comparison stays empty.
    result = eb.run_embedder_bakeoff(
        documents,
        gold,
        embedder_ids=["bge_large_en_v1_5"],
        header_modes=["none"],
        reranker_id="bge_reranker_large",
        include_no_rerank=False,
        settings=_settings(),
        counter=FakeCounter(),
        config=_config(),
        live_config={"base_url": "https://inference.test", "token": "tok"},
        split="dev",
        final=False,
        resamples=50,
        seed=3,
        warmup=False,
        unload_between=False,
    )
    entry = result["results"]["bge_large_en_v1_5|header=none|rerank=bge_reranker_large"]
    assert entry["paired_vs_baseline"] is None
    assert entry["decision"] is None
    assert result["shortlist"]


def test_reranker_without_calibrated_threshold_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    documents, _, _ = _synthetic_corpus(tmp_path)
    gold = _gold([_question("Q1", "needle fluid", expected=[_expected("Needle target evidence about fluid resuscitation in septic shock.", page=1)])])
    fake_request, _ = _fake_request_factory()
    monkeypatch.setattr(bo.LiveBackend, "_request", fake_request)
    monkeypatch.setattr(
        eb,
        "_http_json",
        lambda method, base_url, token, path, payload=None, timeout=60.0: {"ok": True}
        if path == "/health"
        else {"unloaded": [], "loaded": {}},
    )
    with pytest.raises(SystemExit, match="calibrated"):
        eb.run_embedder_bakeoff(
            documents,
            gold,
            embedder_ids=["pubmedbert_msmarco"],
            header_modes=["none"],
            reranker_id="medcpt_cross_encoder",
            include_no_rerank=False,
            settings=_settings(),
            counter=FakeCounter(),
            config=_config(),
            live_config={"base_url": "https://inference.test", "token": "tok"},
            split="dev",
            final=False,
            warmup=False,
        )


def test_cli_rejects_test_split_without_final(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    code = eb.main(
        [
            "--chunk-cache",
            str(tmp_path / "missing.json"),
            "--pages-json",
            str(tmp_path / "missing-pages.json"),
            "--split",
            "test",
        ]
    )
    assert code == 2
    assert "--final" in capsys.readouterr().err


def test_post_unload_and_warmup_use_http_json(monkeypatch: pytest.MonkeyPatch):
    recorded: list[tuple[str, str, str, dict[str, Any] | None]] = []

    def fake_http_json(method, base_url, token, path, payload=None, timeout=60.0):
        recorded.append((method, base_url, path, payload))
        return {"ok": True, "unloaded": []}

    monkeypatch.setattr(eb, "_http_json", fake_http_json)
    eb.post_unload("https://inference.test/", "tok", kind="embedder", profile_id="medcpt")
    eb.warmup_embedder("https://inference.test", "tok", "medcpt", timeout=10.0)
    assert recorded[0] == (
        "POST",
        "https://inference.test/",
        "/unload",
        {"kind": "embedder", "id": "medcpt"},
    )
    assert recorded[1][0] == "POST"
    assert recorded[1][2] == "/embed"
    assert recorded[1][3] == {"texts": ["warmup"], "mode": "document", "embedder_id": "medcpt"}


def test_merge_result_files_recomputes_paired_stats(tmp_path: Path):
    base_metrics = _metrics_rows(
        [
            {
                "id": "Q1",
                "answerable": True,
                "recall_at_10_before_rerank": True,
                "recall_at_10_after_rerank": True,
                "answer_in_context": True,
            },
            {
                "id": "Q2",
                "answerable": True,
                "recall_at_10_before_rerank": False,
                "recall_at_10_after_rerank": False,
                "answer_in_context": False,
            },
        ]
    )
    cur_metrics = _metrics_rows(
        [
            {
                "id": "Q1",
                "answerable": True,
                "recall_at_10_before_rerank": True,
                "recall_at_10_after_rerank": True,
                "answer_in_context": True,
            },
            {
                "id": "Q2",
                "answerable": True,
                "recall_at_10_before_rerank": True,
                "recall_at_10_after_rerank": True,
                "answer_in_context": True,
            },
        ]
    )
    for metrics, r10 in ((base_metrics, 0.5), (cur_metrics, 1.0)):
        metrics.update(
            {
                "reranked": True,
                "recall_at_10_before_rerank": r10,
                "recall_at_10_after_rerank": r10,
                "latency_ms_p95": 1000.0,
                "out_of_corpus_false_retrieve_top5": 0,
                "by_tag": {
                    "table": {
                        "n": 1,
                        "recall_at_10_before_rerank": r10,
                        "recall_at_10_after_rerank": r10,
                    }
                },
            }
        )

    def entry(embedder_id: str, key: str, metrics: dict[str, Any], baseline: bool):
        return {
            "id": key,
            "embedder_id": embedder_id,
            "header_mode": "none",
            "reranker_id": "bge_reranker_large",
            "is_baseline": baseline,
            "metrics": metrics,
            "embedding": {"peak_vram_mb": 1000.0},
            "paired_vs_baseline": {"stale": True},
            "decision": {"stale": True},
        }

    base_key = "pubmedbert_msmarco|header=none|rerank=bge_reranker_large"
    cand_key = "bge_large_en_v1_5|header=none|rerank=bge_reranker_large"
    common = {
        "phase": "E2",
        "split": {
            "name": "dev",
            "final": False,
            "baseline_embedder": "pubmedbert_msmarco",
        },
        "notes": [],
    }
    first = tmp_path / "baseline.json"
    second = tmp_path / "candidate.json"
    first.write_text(
        json.dumps(
            {
                **common,
                "generated_at": "2026-12-21T00:00:00+00:00",
                "results": {
                    base_key: entry(
                        "pubmedbert_msmarco", base_key, base_metrics, True
                    )
                },
            }
        ),
        encoding="utf-8",
    )
    second.write_text(
        json.dumps(
            {
                **common,
                "generated_at": "2026-12-21T01:00:00+00:00",
                "results": {
                    cand_key: entry(
                        "bge_large_en_v1_5", cand_key, cur_metrics, False
                    )
                },
            }
        ),
        encoding="utf-8",
    )
    merged = eb.merge_result_files([first, second], resamples=100, seed=7)
    assert set(merged["results"]) == {base_key, cand_key}
    assert all(
        "_generated_at" not in item for item in merged["results"].values()
    )
    candidate = merged["results"][cand_key]
    paired = candidate["paired_vs_baseline"]["metrics"]["recall_at_10_before_rerank"]
    assert paired["gained_ids"] == ["Q2"]
    assert paired["lost_ids"] == []
    # One gained question out of two leaves the paired CI lower bound at 0,
    # so the pre-registered "CI positive" check fails on this tiny sample.
    assert candidate["decision"]["checks"]["paired_ci_positive"] is False
    assert candidate["decision"]["eligible"] is False
    assert merged["ranking"][0] == cand_key
    assert merged["shortlist"][0]["embedder_id"] == "pubmedbert_msmarco"
    assert any("Combined from separate" in note for note in merged["notes"])
    assert "E2 Embedder bake-off" in eb.render_markdown(merged)

    with pytest.raises(SystemExit):
        eb.merge_result_files([])
