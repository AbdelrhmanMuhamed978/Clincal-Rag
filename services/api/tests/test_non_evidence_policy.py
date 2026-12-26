"""Synthetic tests for Task 3: evidence labels, policy and excludePages guard."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from app.rag import chunker, embed_tokens, evidence_eligibility
from app.repositories import content
from app.services import analysis, chunking, indexing
from app.services.analysis import (
    AtlasRetriever,
    build_retrieval_filter,
    retrievable,
)

IDSA_TEXT = (
    "Diagnostic Evaluation\n"
    "1.\n"
    "Routine history, physical examination, and laboratory studies will "
    "identify most patients with suspected infection (A-II).\n"
    "2.\n"
    "In adult patients not undergoing immediate laparotomy, computed "
    "tomography is the imaging modality of choice (B-II).\n"
    "3. Blood cultures should be obtained before antibiotics are started (C-III).\n"
)

TOC_TEXT = (
    "Contents\n"
    "1. Introduction ........ 3\n"
    "2. Methods ........ 5\n"
    "3. Recommendations ........ 9\n"
    "4. References ........ 21\n"
)

REFERENCES_TEXT = (
    "References\n"
    "1. Ware LB, Matthay MA. The acute respiratory distress syndrome. "
    "N Engl J Med 2000; 342: 1334-1349. doi:10.1056/NEJM200005043421801\n"
    "2. Matthay MA, Zemans RL. The acute respiratory distress syndrome: "
    "pathogenesis and treatment. Annu Rev Pathol 2011; 6: 147-163.\n"
    "3. Bellani G, Laffey JG, Pham T, et al. Epidemiology, patterns of care, "
    "and mortality for patients with ARDS. JAMA 2016; 315: 788-800. "
    "PMID: 26903338\n"
)

ACK_TEXT = (
    "Acknowledgements\n"
    "The authors thank Dr. Jane Smith for her assistance with data collection.\n"
    "Author Disclosures: J.D. received research support from Acme Pharma. "
    "M.S. served as a consultant for Beta Inc.\n"
    "All other authors report no potential conflicts.\n"
)

ABBREV_TEXT = (
    "Abbreviations\n"
    "AKI Acute kidney injury\n"
    "ARDS Acute respiratory distress syndrome\n"
    "CI Confidence interval\n"
    "CRRT Continuous renal replacement therapy\n"
    "ICU Intensive care unit\n"
    "RCT Randomized controlled trial\n"
)

COVER_TEXT = (
    "Clinical Practice Guidelines for the Management of Sepsis and "
    "Septic Shock\n"
    "© 2026 Society of Critical Care Medicine\n"
    "All rights reserved.\n"
    "Correspondence: John Doe, Department of Medicine, Example Hospital\n"
)

INDEX_TEXT = (
    "Index\n"
    "Sepsis, 12\n"
    "Shock, 33\n"
    "Ventilation, 78\n"
    "Antibiotics, 41\n"
    "Fluids, 55\n"
)

TABLE_WITH_PAGES = (
    "Table 5. Recommendations for anticoagulation in venous thromboembolism\n"
    "We recommend anticoagulation for 3 months (Class I, Level A). Page 46\n"
    "We suggest a direct oral anticoagulant over vitamin K antagonist "
    "(Class IIa, Level B). 47\n"
)


def _words(text: str) -> int:
    return max(1, len(text.split()))


class _FakeCounter:
    def __init__(self, max_seq_length: int = 350) -> None:
        self.name = "fake-embedder"
        self.count = _words
        self.max_seq_length = max_seq_length


def _settings(**overrides: Any) -> SimpleNamespace:
    values: dict[str, Any] = {
        "chunk_boilerplate_band_ratio": 0.12,
        "chunk_boilerplate_min_pages": 3,
        "chunk_boilerplate_page_ratio": 0.30,
        "chunk_structure_enabled": False,
        "chunker_strategy": "page_bounded_v2",
        "chunk_target_tokens": 220,
        "chunk_max_tokens": 500,
        "chunk_context_headers": True,
        "chunk_semantic_enabled": False,
        "chunk_semantic_max_chunks": 0,
        "chunker_llm_enabled": False,
        "embedding_model": "fake-embedder",
        "embedding_include_header": True,
        "auto_create_vector_index": False,
        "non_evidence_policy": "exclude",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


# ---------------------------------------------------------------------------
# Labelling at chunk time
# ---------------------------------------------------------------------------


def _labels_for_page(text: str, page: int = 1, page_count: int = 20) -> list[dict[str, Any]]:
    pages = [{"page": page, "text": text}]
    chunks = chunker.chunk_pages(pages, max_tokens=400)
    assert chunks
    # chunk_document labels legacy v2 chunks after chunk_pages.
    evidence_eligibility.annotate_units(chunks, pages)
    return chunks


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (TOC_TEXT, "toc"),
        (REFERENCES_TEXT, "references"),
        (ACK_TEXT, "acknowledgements"),
        (ABBREV_TEXT, "abbreviations"),
        (COVER_TEXT, "cover"),
        (INDEX_TEXT, "index"),
    ],
)
def test_synthetic_non_evidence_pages_are_labelled(
    text: str, expected: str
) -> None:
    chunks = _labels_for_page(text, page=1 if expected == "cover" else 10)
    assert any(chunk["nonEvidenceType"] == expected for chunk in chunks), chunks
    for chunk in chunks:
        assert chunk["evidenceEligible"] is (chunk["nonEvidenceType"] is None)


def test_clinical_recommendation_page_is_eligible() -> None:
    chunks = _labels_for_page(IDSA_TEXT, page=4, page_count=20)
    assert chunks
    assert all(chunk["evidenceEligible"] is True for chunk in chunks)
    assert all(chunk["nonEvidenceType"] is None for chunk in chunks)


def test_recommendation_table_with_page_numbers_stays_eligible() -> None:
    chunks = _labels_for_page(TABLE_WITH_PAGES, page=46, page_count=54)
    assert chunks
    assert all(chunk["evidenceEligible"] is True for chunk in chunks)
    assert all(chunk["nonEvidenceType"] is None for chunk in chunks)


def test_v3_units_are_labelled_too() -> None:
    pages = [
        {"page": 1, "text": TOC_TEXT},
        {"page": 2, "text": IDSA_TEXT},
    ]
    units = chunker.chunk_pages(
        pages,
        max_tokens=400,
        plan={"chunkerStrategy": "structure_v3"},
        count_tokens=_words,
        embedder_limit=350,
    )
    non_parent = [unit for unit in units if unit.get("unitType") != "parent"]
    toc_units = [unit for unit in non_parent if unit.get("page") == 1]
    clinical = [unit for unit in non_parent if unit.get("page") == 2]
    assert toc_units and all(unit["nonEvidenceType"] == "toc" for unit in toc_units)
    assert clinical and all(unit["evidenceEligible"] is True for unit in clinical)


# ---------------------------------------------------------------------------
# Indexing policy
# ---------------------------------------------------------------------------


class _FakeInference:
    def __init__(self) -> None:
        self.embedding_model = "fake-embedder"
        self.embedded_texts: list[str] = []

    async def embed(
        self, texts: list[str], mode: str = "document", embedder_id: str | None = None
    ) -> list[list[float]]:
        self.embedded_texts.extend(texts)
        return [[0.1, 0.2] for _ in texts]


def _run_index(
    monkeypatch: Any, policy: str, accepted: list[dict[str, Any]]
) -> tuple[int, list[tuple[str, dict[str, Any]]], _FakeInference]:
    updated: list[tuple[str, dict[str, Any]]] = []

    async def fake_document(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {
            "_id": "doc-1",
            "workspaceId": "ws-1",
            "title": "Synthetic",
            "superseded": False,
        }

    async def fake_accepted(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return accepted

    async def fake_update(
        _db: Any, *, workspace_id: str, chunk_id: str, fields: dict[str, Any]
    ) -> None:
        updated.append((str(chunk_id), fields))

    async def fake_noop(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(
        indexing, "get_settings", lambda: _settings(non_evidence_policy=policy)
    )
    monkeypatch.setattr(
        embed_tokens, "get_token_counter", lambda _model: _FakeCounter()
    )
    monkeypatch.setattr(content, "get_document", fake_document)
    monkeypatch.setattr(content, "accepted_chunks", fake_accepted)
    monkeypatch.setattr(content, "update_chunk_index", fake_update)
    monkeypatch.setattr(content, "clear_index_failure", fake_noop)
    monkeypatch.setattr(content, "mark_index_failure", fake_noop)
    inference = _FakeInference()
    indexed = asyncio.run(
        indexing.index_document(
            None,
            document={"workspaceId": "ws-1", "_id": "doc-1"},
            inference=inference,
        )
    )
    return indexed, updated, inference


def _rec_chunk(chunk_id: str = "c1", **extra: Any) -> dict[str, Any]:
    chunk = {
        "_id": chunk_id,
        "unitType": "rec",
        "text": "We recommend norepinephrine.",
        "contextHeader": "Guideline · p.1",
        "indexStatus": "not_indexed",
        "status": "accepted",
        "chunkerVersion": "3",
        "evidenceEligible": True,
        "nonEvidenceType": None,
    }
    chunk.update(extra)
    return chunk


def _toc_chunk(**extra: Any) -> dict[str, Any]:
    chunk = {
        "_id": "toc-1",
        "unitType": "child",
        "text": "7.2.6 Anticoagulation in patients undergoing catheter ablation .... 46",
        "contextHeader": "Guideline · p.2",
        "indexStatus": "not_indexed",
        "status": "accepted",
        "chunkerVersion": "3",
        "evidenceEligible": False,
        "nonEvidenceType": "toc",
    }
    chunk.update(extra)
    return chunk


def test_index_exclude_skips_non_evidence_units(monkeypatch: Any) -> None:
    indexed, updated, inference = _run_index(
        monkeypatch, "exclude", [_rec_chunk(), _toc_chunk()]
    )
    assert indexed == 1
    assert [chunk_id for chunk_id, _ in updated] == ["c1"]
    assert len(inference.embedded_texts) == 1
    assert "Anticoagulation" not in inference.embedded_texts[0]


def test_index_exclude_clears_stale_index_on_non_evidence(monkeypatch: Any) -> None:
    stale = _toc_chunk(indexStatus="indexed")
    indexed, updated, _ = _run_index(monkeypatch, "exclude", [_rec_chunk(), stale])
    assert indexed == 1
    by_id = dict(updated)
    assert by_id["toc-1"]["indexStatus"] == "not_indexed"
    assert by_id["toc-1"]["embedding"] is None
    assert by_id["c1"]["indexStatus"] == "indexed"


def test_index_index_but_filter_embeds_non_evidence(monkeypatch: Any) -> None:
    indexed, updated, inference = _run_index(
        monkeypatch, "index_but_filter", [_rec_chunk(), _toc_chunk()]
    )
    assert indexed == 2
    assert {chunk_id for chunk_id, _ in updated} == {"c1", "toc-1"}
    assert len(inference.embedded_texts) == 2


def test_index_include_embeds_non_evidence(monkeypatch: Any) -> None:
    indexed, updated, _ = _run_index(
        monkeypatch, "include", [_rec_chunk(), _toc_chunk()]
    )
    assert indexed == 2
    assert {chunk_id for chunk_id, _ in updated} == {"c1", "toc-1"}


def test_index_exclude_requires_an_eligible_chunk(monkeypatch: Any) -> None:
    with pytest.raises(Exception, match="evidence-eligible"):
        _run_index(monkeypatch, "exclude", [_toc_chunk()])


# ---------------------------------------------------------------------------
# Retrieval policy
# ---------------------------------------------------------------------------


def test_retrievable_and_filter_respect_non_evidence_policy() -> None:
    toc = {
        "indexStatus": "indexed",
        "chunkerVersion": "3",
        "unitType": "child",
        "evidenceEligible": False,
        "nonEvidenceType": "toc",
    }
    eligible = {
        "indexStatus": "indexed",
        "chunkerVersion": "3",
        "unitType": "rec",
        "evidenceEligible": True,
    }
    assert retrievable(toc, "3", non_evidence_policy="exclude") is False
    assert retrievable(toc, "3", non_evidence_policy="index_but_filter") is False
    assert retrievable(toc, "3", non_evidence_policy="include") is True
    assert retrievable(eligible, "3") is True
    assert retrievable({"indexStatus": "indexed"}, "2") is True  # legacy unlabelled
    assert "evidenceEligible" not in build_retrieval_filter(
        "ws-1", False, non_evidence_policy="include"
    )
    for policy in ("exclude", "index_but_filter"):
        assert build_retrieval_filter(
            "ws-1", False, non_evidence_policy=policy
        )["evidenceEligible"] is True


class _FakeCursor:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def sort(self, *_args: Any, **_kwargs: Any) -> _FakeCursor:
        return self

    def skip(self, count: int) -> _FakeCursor:
        return self

    def limit(self, count: int) -> _FakeCursor:
        return self

    async def to_list(self, length: int | None = None) -> list[dict[str, Any]]:
        return list(self.rows)


class _FakeCollection:
    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self.rows = rows or []
        self.aggregate_calls: list[Any] = []

    def find(
        self, query: dict[str, Any], projection: dict[str, Any] | None = None
    ) -> _FakeCursor:
        if query.get("unitType") == "parent":
            return _FakeCursor([])
        return _FakeCursor(self.rows)

    async def aggregate(self, pipeline: list[dict[str, Any]]) -> _FakeCursor:
        self.aggregate_calls.append(pipeline)
        return _FakeCursor(self.rows)


class _FakeDb:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.chunks = _FakeCollection(rows)
        self.documents = _FakeCollection(
            [{"_id": "doc-1", "activeChunkerVersion": "3"}]
        )


class _RetrievalInference:
    async def embed(
        self, texts: list[str], mode: str = "document", embedder_id: str | None = None
    ) -> list[list[float]]:
        return [[0.1, 0.2] for _ in texts]

    async def rerank(
        self, query: str, pairs: list[str], reranker_id: str | None = None
    ) -> list[float]:
        return [0.9 for _ in pairs]


def _retrieval_settings(**overrides: Any) -> SimpleNamespace:
    values: dict[str, Any] = {
        "vector_index_name": "idx",
        "text_index_name": "text-idx",
        "vector_num_candidates": 10,
        "vector_candidate_limit": 10,
        "hybrid_search_enabled": False,
        "rrf_k": 60,
        "rerank_max_chars": 2000,
        "section_cap": 0,
        "mmr_enabled": False,
        "mmr_lambda": 0.5,
        "parent_expansion": False,
        "non_evidence_policy": "exclude",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _retrieval_rows() -> list[dict[str, Any]]:
    base = {
        "documentId": "doc-1",
        "workspaceId": "ws-1",
        "guidelineStatus": "final",
        "indexStatus": "indexed",
        "chunkerVersion": "3",
        "embedding": [0.1, 0.2],
        "metadata": {},
    }
    return [
        {
            **base,
            "_id": "rec-1",
            "page": 3,
            "section": "Hemodynamics",
            "text": "We recommend norepinephrine as the first-line vasopressor.",
            "unitType": "rec",
            "evidenceEligible": True,
            "nonEvidenceType": None,
        },
        {
            **base,
            "_id": "toc-1",
            "page": 2,
            "section": "Contents",
            "text": (
                "7.2.6 Anticoagulation in patients undergoing catheter ablation "
                ".... 46"
            ),
            "unitType": "child",
            "evidenceEligible": False,
            "nonEvidenceType": "toc",
        },
    ]


def _retrieve(monkeypatch: Any, policy: str) -> tuple[dict[str, Any], _FakeDb]:
    db = _FakeDb(_retrieval_rows())
    monkeypatch.setattr(
        analysis,
        "get_settings",
        lambda: _retrieval_settings(non_evidence_policy=policy),
    )
    retriever = AtlasRetriever(
        db=db,
        inference=_RetrievalInference(),
        workspace_id="ws-1",
        include_draft=False,
        min_score=0.0,
        top_k=5,
    )
    result = asyncio.run(retriever.retrieve("anticoagulation catheter ablation"))
    return result, db


def test_toc_unit_cannot_be_returned_as_evidence(monkeypatch: Any) -> None:
    result, db = _retrieve(monkeypatch, "exclude")
    assert [item["chunk_id"] for item in result["chunks"]] == ["rec-1"]
    assert result["chunks"][0]["evidence_eligible"] is True
    dropped = result["trace"]["stages"]["vector"]["dropped"]
    assert {"id": "toc-1", "reason": "non_evidence"} in dropped
    assert result["trace"]["config"]["non_evidence_policy"] == "exclude"
    stage = db.chunks.aggregate_calls[0][0]["$vectorSearch"]
    assert stage["filter"]["evidenceEligible"] is True
    projected = db.chunks.aggregate_calls[0][1]["$project"]
    assert projected["evidenceEligible"] == 1
    assert projected["nonEvidenceType"] == 1


def test_index_but_filter_also_blocks_non_evidence_at_retrieval(
    monkeypatch: Any,
) -> None:
    result, _ = _retrieve(monkeypatch, "index_but_filter")
    assert [item["chunk_id"] for item in result["chunks"]] == ["rec-1"]
    assert result["trace"]["config"]["non_evidence_policy"] == "index_but_filter"
    dropped = result["trace"]["stages"]["vector"]["dropped"]
    assert {"id": "toc-1", "reason": "non_evidence"} in dropped


def test_include_policy_returns_non_evidence_units(monkeypatch: Any) -> None:
    result, db = _retrieve(monkeypatch, "include")
    ids = {item["chunk_id"] for item in result["chunks"]}
    assert ids == {"rec-1", "toc-1"}
    stage = db.chunks.aggregate_calls[0][0]["$vectorSearch"]
    assert "evidenceEligible" not in stage["filter"]


def test_text_search_requires_evidence_eligible_filter(monkeypatch: Any) -> None:
    db = _FakeDb(_retrieval_rows())
    monkeypatch.setattr(
        analysis,
        "get_settings",
        lambda: _retrieval_settings(
            hybrid_search_enabled=True, non_evidence_policy="exclude"
        ),
    )
    retriever = AtlasRetriever(
        db=db,
        inference=_RetrievalInference(),
        workspace_id="ws-1",
        include_draft=False,
        min_score=0.0,
        top_k=5,
    )
    asyncio.run(retriever._text_search("anticoagulation"))
    compound = db.chunks.aggregate_calls[-1][0]["$search"]["compound"]
    assert {"equals": {"path": "evidenceEligible", "value": True}} in compound[
        "filter"
    ]
    assert "mustNot" not in compound
    monkeypatch.setattr(
        analysis,
        "get_settings",
        lambda: _retrieval_settings(
            hybrid_search_enabled=True, non_evidence_policy="include"
        ),
    )
    asyncio.run(retriever._text_search("anticoagulation"))
    compound = db.chunks.aggregate_calls[-1][0]["$search"]["compound"]
    assert not any(
        clause.get("equals", {}).get("path") == "evidenceEligible"
        for clause in compound["filter"]
    )


# ---------------------------------------------------------------------------
# excludePages guard and stored labels
# ---------------------------------------------------------------------------


def test_guard_exclude_pages_keeps_pages_with_recommendation_matches() -> None:
    pages = [
        {"page": 1, "text": IDSA_TEXT},
        {"page": 2, "text": REFERENCES_TEXT},
    ]
    kept, rejected = chunking.guard_exclude_pages(pages, [1, 2])
    assert kept == [2]
    assert len(rejected) == 1
    assert rejected[0]["page"] == 1
    assert rejected[0]["matches"] >= 2
    # A human decision may exclude any page.
    human_kept, human_rejected = chunking.guard_exclude_pages(
        pages, [1, 2], human_decision=True
    )
    assert human_kept == [1, 2]
    assert human_rejected == []


def test_chunk_document_stores_labels_and_applies_exclude_pages_guard(
    monkeypatch: Any,
) -> None:
    inserted: list[dict[str, Any]] = []

    async def fake_all(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return []

    async def fake_delete(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def fake_insert(_db: Any, docs: list[dict[str, Any]]) -> int:
        inserted.extend(docs)
        return len(docs)

    async def fake_active(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def fake_glossary(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(chunking, "get_settings", lambda: _settings())
    monkeypatch.setattr(
        embed_tokens, "get_token_counter", lambda _model: _FakeCounter()
    )
    monkeypatch.setattr(content, "all_chunks_for_document", fake_all)
    monkeypatch.setattr(content, "delete_chunks_for_document", fake_delete)
    monkeypatch.setattr(content, "insert_chunks", fake_insert)
    monkeypatch.setattr(content, "set_active_chunker_version", fake_active)
    monkeypatch.setattr(
        chunking.guidelines_service, "rebuild_document_glossary", fake_glossary
    )
    document = {
        "_id": "doc-1",
        "workspaceId": "ws-1",
        "title": "Synthetic",
        "planSource": "llm",
    }
    pages = [
        {"page": 1, "text": IDSA_TEXT},
        {"page": 2, "text": TOC_TEXT},
        {"page": 3, "text": REFERENCES_TEXT},
    ]
    # The LLM suggested excluding every page; the guard keeps the
    # recommendation page 1 and the references page 3 is excluded.
    plan = {
        "chunkerStrategy": "structure_v3",
        "excludePages": [1, 3],
    }
    asyncio.run(
        chunking.chunk_document(
            None, document=document, pages=pages, plan=plan
        )
    )
    assert inserted
    pages_stored = {int(doc["page"]) for doc in inserted}
    assert 1 in pages_stored
    assert 3 not in pages_stored  # references page excluded by plan
    rec_units = [doc for doc in inserted if doc.get("unitType") == "rec"]
    assert rec_units and all(doc["evidenceEligible"] is True for doc in rec_units)
    assert all(doc["nonEvidenceType"] is None for doc in rec_units)
    # The non-evidence page 2 stays stored with its label.
    assert any(
        doc.get("nonEvidenceType") == "toc" and doc["evidenceEligible"] is False
        for doc in inserted
    )


def test_chunk_document_labels_stored_toc_units(monkeypatch: Any) -> None:
    inserted: list[dict[str, Any]] = []

    async def fake_all(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return []

    async def fake_delete(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def fake_insert(_db: Any, docs: list[dict[str, Any]]) -> int:
        inserted.extend(docs)
        return len(docs)

    async def fake_active(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def fake_glossary(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(chunking, "get_settings", lambda: _settings())
    monkeypatch.setattr(
        embed_tokens, "get_token_counter", lambda _model: _FakeCounter()
    )
    monkeypatch.setattr(content, "all_chunks_for_document", fake_all)
    monkeypatch.setattr(content, "delete_chunks_for_document", fake_delete)
    monkeypatch.setattr(content, "insert_chunks", fake_insert)
    monkeypatch.setattr(content, "set_active_chunker_version", fake_active)
    monkeypatch.setattr(
        chunking.guidelines_service, "rebuild_document_glossary", fake_glossary
    )
    document = {
        "_id": "doc-1",
        "workspaceId": "ws-1",
        "title": "Synthetic",
        "planSource": "manual",
    }
    pages = [
        {"page": 1, "text": TOC_TEXT},
        {"page": 2, "text": IDSA_TEXT},
    ]
    asyncio.run(
        chunking.chunk_document(
            None,
            document=document,
            pages=pages,
            plan={"chunkerStrategy": "structure_v3"},
        )
    )
    assert inserted
    toc = [doc for doc in inserted if doc.get("page") == 1 and doc.get("unitType") != "parent"]
    assert toc and all(
        doc["evidenceEligible"] is False and doc["nonEvidenceType"] == "toc"
        for doc in toc
    )
    # Non-evidence units stay stored for the viewer/review.
    assert len(toc) >= 1
    clinical = [
        doc for doc in inserted if doc.get("unitType") == "rec"
    ]
    assert clinical and all(doc["evidenceEligible"] is True for doc in clinical)
