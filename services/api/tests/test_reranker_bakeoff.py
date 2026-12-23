"""Synthetic tests for scripts/reranker_bakeoff.py (PROMPT_A3 E3)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.rag import chunker

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "reranker_bakeoff.py"
BAKEOFF_SCRIPT = ROOT / "scripts" / "chunk_bakeoff.py"
AUDIT_SCRIPT = ROOT / "scripts" / "chunk_audit.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


for _name, _path in (
    ("chunk_bakeoff", BAKEOFF_SCRIPT),
    ("chunk_audit", AUDIT_SCRIPT),
    ("embedder_bakeoff", ROOT / "scripts" / "embedder_bakeoff.py"),
):
    if _name not in sys.modules:
        _load_module(_name, _path)

rb = _load_module("reranker_bakeoff", SCRIPT)
bo = sys.modules["chunk_bakeoff"]
eb = sys.modules["embedder_bakeoff"]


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


def _chunk(text: str, *, page: int = 1, section: str = "S1", table: bool = False) -> dict[str, Any]:
    return {
        "text": text,
        "page": page,
        "pageStart": page,
        "pageEnd": page,
        "section": section,
        "sectionPath": [section],
        "unitType": "table" if table else "rec",
        "table": table,
        "flags": {},
        "contextHeader": f"Guide · {section} · p.{page}",
        "contentHash": chunker.content_hash(text),
        "parentKey": None,
        "recommendation": None,
        "grade": "",
        "boilerplateKeys": [],
    }


def _expected(text: str, *, page: int = 1) -> dict[str, Any]:
    return {
        "documentId": "doc-a.pdf",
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


def _index(monkeypatch: pytest.MonkeyPatch, *, scores: dict[str, float] | None = None):
    """Build a small structured-header index and a fake live backend."""
    target = "Needle target evidence about fluid resuscitation in septic shock."
    other = "General supportive care for critically ill patients."
    chunks = [
        _chunk(target, page=1, section="Resuscitation"),
        _chunk(other, page=2, section="Support"),
        _chunk("Another clinical statement about monitoring.", page=3, section="Monitoring"),
    ]
    documents = [
        {
            "documentId": "doc-a.pdf",
            "title": "Guide",
            "chunks": chunks,
            "pageCount": 3,
            "page_signals": {1: None, 2: None, 3: None},
            "page_count": 3,
        }
    ]
    counter = FakeCounter()
    index = eb.build_base_index(documents, counter, non_evidence_policy="include")
    index = eb.apply_header_mode(index, documents, "structured")
    score_map = scores or {"needle": 0.9, "another": 0.5, "general": 0.1}

    def fake_request(self, method, path, payload=None):
        if path == "/health":
            return {"ok": True, "embedding_model": "embed-test", "reranker_model": "rerank-test", "peak_vram_mb": 500.0}
        if path == "/embed":
            texts = payload["texts"]
            vectors = []
            for text in texts:
                low = text.lower()
                if "needle" in low:
                    vectors.append([1.0, 0.0, 0.0, 0.0])
                elif "another" in low:
                    vectors.append([0.6, 0.8, 0.0, 0.0])
                else:
                    vectors.append([0.0, 1.0, 0.0, 0.0])
            return {"vectors": vectors, "peak_vram_mb": 900.0}
        if path == "/rerank":
            docs = payload["documents"]
            query = str(payload.get("query") or "").lower()
            vals = []
            for doc in docs:
                low = doc.lower()
                # Out-of-corpus queries score low on every document.
                if "unrelated" in query or "out of corpus" in query:
                    score = score_map.get("another", 0.5)
                else:
                    score = 0.1
                    for key, value in score_map.items():
                        if key in low:
                            score = value
                            break
                vals.append(score)
            return {"scores": vals, "score_activation": "sigmoid", "peak_vram_mb": 1200.0}
        raise AssertionError(path)

    monkeypatch.setattr(bo.LiveBackend, "_request", fake_request)
    backend = bo.LiveBackend(
        index.units,
        base_url="https://inference.test",
        token="tok",
        embedder_id="pubmedbert_msmarco",
        reranker_id="bge_reranker_large",
    )
    return index, backend, counter, target, documents


def _config(**overrides: Any) -> Any:
    base: dict[str, Any] = {
        "rrf_k": 60,
        "candidate_limit": 80,
        "min_rerank": 0.0,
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
        "non_evidence_policy": "include",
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
        "non_evidence_policy": "include",
        "colab_base_url": "https://inference.test",
        "colab_token": "tok",
        "colab_timeout_seconds": 60.0,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def _gold(questions: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "version": 1,
        "documents": [{"documentId": "doc-a.pdf", "topic": "test", "pages": 3}],
        "questions": questions,
    }


# ---------------------------------------------------------------------------
# Constants and credentials
# ---------------------------------------------------------------------------


def test_k_values_and_candidate_lists():
    assert rb.K_VALUES == (20, 30, 50, 80, 160)
    assert rb.CALIBRATION_K in rb.K_VALUES
    assert rb.EMBEDDER_PAIRING == (
        "pubmedbert_msmarco",
        "qwen3_embedding_0_6b",
        "bge_large_en_v1_5",
    )
    assert set(rb.RERANKER_CANDIDATES) == {
        "bge_reranker_large",
        "medcpt_cross_encoder",
        "bge_reranker_v2_m3",
        "none",
    }
    assert rb.THRESHOLD_GRID[0] == 0.0
    assert rb.THRESHOLD_GRID[-1] < 1.0
    assert all(0.0 <= t < 1.0 for t in rb.THRESHOLD_GRID)


# ---------------------------------------------------------------------------
# Row collection and post-processing
# ---------------------------------------------------------------------------


def test_collect_rows_respects_k_and_sends_profile_ids(monkeypatch: pytest.MonkeyPatch):
    index, backend, counter, target, _ = _index(monkeypatch)
    gold = _gold(
        [
            _question("Q1", "needle fluid", expected=[_expected(target)], needs_table=True),
            _question("OOC1", "unrelated out of corpus", answerable=False),
        ]
    )
    config = _config(min_rerank=0.0, rerank_candidate_limit=20)
    rows = rb.collect_rows(index, gold, backend, config, counter)
    assert len(rows) == 2
    assert rows[0]["id"] == "Q1"
    assert rows[0]["answerable"] is True
    assert 0 < len(rows[0]["after_rerank"]) <= 20
    assert [item["score"] for item in rows[0]["after_rerank"]] == sorted(
        [item["score"] for item in rows[0]["after_rerank"]], reverse=True
    )
    assert rows[0]["after_rerank"][0]["score"] == pytest.approx(0.9)
    assert rows[1]["answerable"] is False
    assert backend.rerank_stats["requests"] >= 1
    assert backend.rerank_stats["pairs"] > 0
    backend.close()


def test_postprocess_threshold_filters_and_context(monkeypatch: pytest.MonkeyPatch):
    index, backend, counter, target, _ = _index(monkeypatch)
    gold = _gold([_question("Q1", "needle fluid", expected=[_expected(target)])])
    config = _config(min_rerank=0.0, rerank_candidate_limit=20)
    rows = rb.collect_rows(index, gold, backend, config, counter)
    row = rows[0]
    low = rb.postprocess_row(row, index, backend, config, 0.0)
    high = rb.postprocess_row(row, index, backend, config, 0.85)
    assert len(low["final_ids"]) >= len(high["final_ids"])
    assert low["answer_in_context"] is True
    assert high["final_ids"] == [row["after_rerank"][0]["id"]]
    assert high["answer_in_context"] is True
    assert high["final_recall_at_10"] == 1.0
    backend.close()


# ---------------------------------------------------------------------------
# Calibration sweep
# ---------------------------------------------------------------------------


def test_calibrate_finds_smallest_threshold_with_zero_ooc_false_top5(monkeypatch: pytest.MonkeyPatch):
    index, backend, counter, target, _ = _index(
        monkeypatch,
        scores={"needle": 0.9, "another": 0.5, "general": 0.1},
    )
    gold = _gold(
        [
            _question("Q1", "needle fluid", expected=[_expected(target)]),
            _question("OOC1", "unrelated out of corpus", answerable=False),
        ]
    )
    config = _config(min_rerank=0.0, rerank_candidate_limit=20)
    rows = rb.collect_rows(index, gold, backend, config, counter)
    cal = rb.calibrate(rows, index, backend, config, counter, grid=(0.0, 0.2, 0.4, 0.6, 0.8, 0.95))
    assert len(cal["sweep"]) == 6
    assert cal["ooc_false_top5"] == 0
    # OOC top-5 max score is 0.5 ("another"), so the smallest grid threshold
    # with zero false top-5 is 0.6. The best-recall plateau is [0.6, 0.8]
    # (0.95 filters the 0.9 needle), so the midpoint 0.7 is chosen with a
    # safety margin and zero loss of answerable recall (never 0.30).
    assert cal["first_safe_threshold"] == pytest.approx(0.6)
    assert cal["calibrated_min_score"] == pytest.approx(0.7)
    sweep = {entry["threshold"]: entry for entry in cal["sweep"]}
    assert sweep[0.2]["ooc_false_top5"] == 1
    assert sweep[0.6]["ooc_false_top5"] == 0
    assert sweep[0.6]["answer_in_context_pct"] >= 0.0
    assert cal["answer_in_context_pct"] == pytest.approx(100.0)
    backend.close()


def test_calibrate_reports_when_no_threshold_eliminates_ooc(monkeypatch: pytest.MonkeyPatch):
    index, backend, counter, target, _ = _index(
        monkeypatch,
        scores={"needle": 0.95, "another": 0.99, "general": 0.1},
    )
    gold = _gold(
        [
            _question("Q1", "needle fluid", expected=[_expected(target)]),
            _question("OOC1", "unrelated out of corpus", answerable=False),
        ]
    )
    config = _config(min_rerank=0.0, rerank_candidate_limit=20)
    rows = rb.collect_rows(index, gold, backend, config, counter)
    cal = rb.calibrate(rows, index, backend, config, counter, grid=(0.0, 0.5, 0.99))
    assert cal["ooc_false_top5"] > 0
    assert cal["calibrated_min_score"] is None
    assert cal["feasible"] is False
    backend.close()


def test_summarize_reports_metrics_and_timing(monkeypatch: pytest.MonkeyPatch):
    index, backend, counter, target, _ = _index(monkeypatch)
    gold = _gold(
        [
            _question("Q1", "needle fluid", expected=[_expected(target)], needs_table=True),
            _question("OOC1", "unrelated out of corpus", answerable=False),
        ]
    )
    config = _config(min_rerank=0.0, rerank_candidate_limit=20)
    rows = rb.collect_rows(index, gold, backend, config, counter)
    summary = rb.summarize(
        rows, index, backend, config, counter, threshold=0.0, resamples=50, seed=7
    )
    assert summary["recall_at_5_after_rerank"] == 1.0
    assert summary["recall_at_10_after_rerank"] == 1.0
    assert summary["mrr"] == 1.0
    assert summary["answer_in_context_pct"] == 100.0
    assert summary["by_tag"]["table"]["n"] == 1
    assert "recall_at_10_after_rerank_ci95" in summary
    assert summary["rerank_pairs"] == backend.rerank_stats["pairs"]
    assert summary["rerank_ms_per_100_pairs"] >= 0.0
    assert summary["peak_vram_mb"] >= 900.0
    assert summary["ooc_false_top5_at_threshold"] == 1
    summary_hi = rb.summarize(
        rows, index, backend, config, counter, threshold=0.95, resamples=50, seed=7
    )
    assert summary_hi["ooc_false_top5_at_threshold"] == 0
    assert summary_hi["recall_at_10_after_rerank"] == 1.0  # rank-based, threshold-free
    backend.close()


# ---------------------------------------------------------------------------
# "No reranker" (RRF order) mode
# ---------------------------------------------------------------------------


def test_no_reranker_mode_skips_rerank_and_marks_ooc_exposure(monkeypatch: pytest.MonkeyPatch):
    index, backend, counter, target, _ = _index(monkeypatch)
    gold = _gold(
        [
            _question("Q1", "needle fluid", expected=[_expected(target)]),
            _question("OOC1", "unrelated out of corpus", answerable=False),
        ]
    )
    config = _config(min_rerank=0.0, rerank_candidate_limit=20)
    rows = rb.collect_rows(index, gold, backend, config, counter, use_reranker=False)
    assert backend.rerank_stats["requests"] == 0
    assert rows[0]["after_rerank"] == rows[0]["before_rerank"][:20] or all(
        item["score"] == 0.0 for item in rows[0]["after_rerank"]
    )
    summary = rb.summarize(
        rows, index, backend, config, counter, threshold=0.0, resamples=50, seed=7,
        use_reranker=False,
    )
    assert summary["reranked"] is False
    assert summary["ooc_exposure_by_construction"] is True
    assert summary["calibrated_min_score"] is None
    backend.close()


# ---------------------------------------------------------------------------
# E4 decision rule
# ---------------------------------------------------------------------------


def test_evaluate_reranker_decision_rule():
    def entry(r10: float, mrr: float, p95: float, ooc: int, cal: float | None):
        return {
            "metrics": {
                "recall_at_10_after_rerank": r10,
                "mrr": mrr,
                "latency_ms_p95": p95,
            },
            "calibration": {"calibrated_min_score": cal, "ooc_false_top5": ooc},
        }

    no_rerank = entry(0.85, 0.70, 1000.0, 7, None)
    baseline = entry(0.89, 0.7267, 4000.0, 0, 0.30)
    # higher recall + better MRR + calibration OOC 0 -> adopt
    better = rb.evaluate_reranker_decision(baseline, no_rerank, baseline_reranker=no_rerank)
    assert better["adopt"] is True
    # plain drop versus no reranker -> reject and say so plainly
    worse = entry(0.80, 0.65, 900.0, 0, 0.55)
    verdict = rb.evaluate_reranker_decision(worse, baseline, baseline_reranker=no_rerank)
    assert verdict["adopt"] is False
    assert any("recall" in reason.lower() for reason in verdict["reasons"])
    # uncalibrated (OOC > 0) -> reject
    uncal = entry(0.92, 0.74, 4000.0, 2, None)
    verdict_uncal = rb.evaluate_reranker_decision(uncal, baseline, baseline_reranker=no_rerank)
    assert verdict_uncal["adopt"] is False
    assert any("ooc" in reason.lower() for reason in verdict_uncal["reasons"])
    # equal recall + >=30% faster -> adopt
    faster = entry(0.89, 0.7267, 2600.0, 0, 0.42)
    verdict_fast = rb.evaluate_reranker_decision(faster, baseline, baseline_reranker=no_rerank)
    assert verdict_fast["adopt"] is True
    assert any("latency" in reason.lower() for reason in verdict_fast["reasons"])


# ---------------------------------------------------------------------------
# Orchestration and CLI
# ---------------------------------------------------------------------------


def test_run_pair_all_k_and_calibration(monkeypatch: pytest.MonkeyPatch):
    index, backend, counter, target, documents = _index(monkeypatch)
    monkeypatch.setattr(
        rb,
        "_http_json",
        lambda method, base_url, token, path, payload=None, timeout=60.0: {"ok": True}
        if path == "/health"
        else {"unloaded": [], "loaded": {}},
    )
    gold = _gold(
        [
            _question("Q1", "needle fluid", expected=[_expected(target)], needs_table=True),
            _question("OOC1", "unrelated out of corpus", answerable=False),
        ]
    )
    result = rb.run_pair(
        documents,
        gold,
        embedder_id="pubmedbert_msmarco",
        reranker_id="bge_reranker_large",
        settings=_settings(),
        counter=counter,
        config=_config(),
        live_config={"base_url": "https://inference.test", "token": "tok"},
        k_values=(20, 50, 160),
        calibration_k=160,
        resamples=50,
        seed=7,
        warmup=False,
    )
    assert result["phase"] == "E3"
    assert set(result["k_results"]) == {"20", "50", "160"}
    assert result["calibration"]["ooc_false_top5"] == 0
    assert result["calibration"]["calibrated_min_score"] is not None
    assert result["reranker_profile"]["id"] == "bge_reranker_large"
    assert result["embedder_id"] == "pubmedbert_msmarco"
    assert "E3" in rb.render_markdown(result)

    with pytest.raises(SystemExit):
        rb.run_pair(
            documents,
            gold,
            embedder_id="pubmedbert_msmarco",
            reranker_id="bge_reranker_large",
            settings=_settings(),
            counter=counter,
            config=_config(),
            live_config={"base_url": "https://inference.test", "token": "tok"},
            k_values=(20,),
            calibration_k=20,
            split="test",
            final=False,
            warmup=False,
        )


def test_merge_pair_results_combines_and_decides():
    def pair(embedder: str, reranker: str | None, r10: float, mrr: float, cal: float | None, ooc: int):
        return {
            "phase": "E3",
            "generated_at": "2026-12-23T00:00:00+00:00",
            "embedder_id": embedder,
            "reranker_id": reranker,
            "header_mode": "structured",
            "split": {"name": "dev", "final": False},
            "calibration": {"calibrated_min_score": cal, "ooc_false_top5": ooc},
            "k_results": {
                "160": {
                    "K": 160,
                    "recall_at_5_after_rerank": r10,
                    "recall_at_10_after_rerank": r10,
                    "mrr": mrr,
                    "latency_ms_p95": 4000.0,
                    "answer_in_context_pct": 89.0,
                    "ooc_false_top5_at_threshold": ooc,
                }
            },
            "decision": {"adopt": False, "reasons": ["stale"]},
            "notes": [],
        }

    no_bge = pair("bge_large_en_v1_5", None, 0.90, 0.72, None, 7)
    base_bge = pair("bge_large_en_v1_5", "bge_reranker_large", 0.9178, 0.7267, 0.30, 0)
    med_bge = pair("bge_large_en_v1_5", "bge_reranker_v2_m3", 0.93, 0.74, 0.45, 0)
    calls = [
        ("bge_large_en_v1_5__none", no_bge),
        ("bge_large_en_v1_5__bge_reranker_large", base_bge),
        ("bge_large_en_v1_5__bge_reranker_v2_m3", med_bge),
    ]
    # Use a temp dir for merge
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        paths = []
        for name, data in calls:
            p = Path(td) / f"{name}.json"
            p.write_text(json.dumps(data), encoding="utf-8")
            paths.append(p)
        merged = rb.merge_pair_results(paths)
        assert set(merged["pairs"]) == {
            f"{d['embedder_id']}|{d['reranker_id'] or 'none'}" for _, d in calls
        }
        key = "bge_large_en_v1_5|bge_reranker_v2_m3"
        assert merged["pairs"][key]["decision"]["adopt"] is True
        assert all("stale" not in str(entry.get("decision")) for entry in merged["pairs"].values())
        assert "E3" in rb.render_markdown(merged)
        assert "reranker" in rb.render_markdown(merged).lower()


def test_cli_rejects_test_split_without_final(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    code = rb.main(["--split", "test", "--out", str(tmp_path / "o.json")])
    assert code == 2
    assert "--final" in capsys.readouterr().err
