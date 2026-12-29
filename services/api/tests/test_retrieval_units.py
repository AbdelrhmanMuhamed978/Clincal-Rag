"""Synthetic Phase C3 tests: unit filters, index schema, trace and expansion."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

from app.db import indexes
from app.rag import chunker
from app.services import analysis
from app.services.analysis import (
    AtlasRetriever,
    build_retrieval_filter,
    expand_to_parent,
    retrievable,
)


class _Cursor:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    async def to_list(self, length: int | None = None) -> list[dict[str, Any]]:
        return list(self.rows)


class _ChunksCollection:
    def __init__(
        self,
        vector_rows: list[dict[str, Any]] | None = None,
        text_rows: list[dict[str, Any]] | None = None,
        parent_rows: list[dict[str, Any]] | None = None,
    ) -> None:
        self.vector_rows = vector_rows or []
        self.text_rows = text_rows or []
        self.parent_rows = parent_rows or []
        self.aggregate_calls: list[list[dict[str, Any]]] = []
        self.find_calls: list[tuple[dict[str, Any], dict[str, Any] | None]] = []

    async def aggregate(self, stages: list[dict[str, Any]]) -> _Cursor:
        self.aggregate_calls.append(stages)
        if "$vectorSearch" in stages[0]:
            return _Cursor(self.vector_rows)
        if "$search" in stages[0]:
            return _Cursor(self.text_rows)
        return _Cursor([])

    def find(
        self, query: dict[str, Any], projection: dict[str, Any] | None = None
    ) -> _Cursor:
        self.find_calls.append((query, projection))
        if query.get("unitType") == "parent":
            return _Cursor(self.parent_rows)
        return _Cursor([])


class _DocumentsCollection:
    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self.rows = rows or []

    def find(
        self, query: dict[str, Any], projection: dict[str, Any] | None = None
    ) -> _Cursor:
        ids = set(query.get("_id", {}).get("$in", []))
        return _Cursor([row for row in self.rows if row.get("_id") in ids])


class _Db:
    def __init__(
        self,
        *,
        vector_rows: list[dict[str, Any]] | None = None,
        text_rows: list[dict[str, Any]] | None = None,
        parent_rows: list[dict[str, Any]] | None = None,
        documents: list[dict[str, Any]] | None = None,
    ) -> None:
        self.chunks = _ChunksCollection(vector_rows, text_rows, parent_rows)
        self.documents = _DocumentsCollection(documents)


class _Inference:
    def __init__(self, rerank_scores: dict[str, float] | None = None) -> None:
        self.rerank_scores = rerank_scores or {}
        self.pairs: list[str] = []

    async def embed(
        self, texts: list[str], mode: str = "document", embedder_id: str | None = None
    ) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    async def rerank(
        self, query: str, pairs: list[str], reranker_id: str | None = None
    ) -> list[float]:
        self.pairs = list(pairs)
        scores = []
        for pair in pairs:
            score = 0.0
            for key, value in self.rerank_scores.items():
                if key in pair:
                    score = value
                    break
            scores.append(score)
        return scores


def _settings(**overrides: Any) -> SimpleNamespace:
    values: dict[str, Any] = {
        "vector_index_name": "idx",
        "vector_num_candidates": 10,
        "vector_candidate_limit": 10,
        "hybrid_search_enabled": False,
        "text_index_name": "txt",
        "rrf_k": 60,
        "rerank_max_chars": 2000,
        "section_cap": 0,
        "mmr_enabled": False,
        "mmr_lambda": 0.7,
        "embedding_include_header": True,
        "semantic_in_vector": False,
        "semantic_in_text_index": False,
        "parent_expansion": True,
        "parent_expansion_budget_tokens": 800,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _doc(
    chunk_id: str,
    *,
    unit_type: str = "rec",
    section: str = "A",
    page: int = 1,
    text: str | None = None,
    document_id: str = "doc-1",
    chunker_version: str = "3",
    parent_id: str | None = "p1",
    embedding: list[float] | None = None,
) -> dict[str, Any]:
    return {
        "_id": chunk_id,
        "documentId": document_id,
        "workspaceId": "ws-1",
        "page": page,
        "section": section,
        "text": text or f"{chunk_id} recommendation",
        "guidelineStatus": "final",
        "indexStatus": "indexed",
        "chunkerVersion": chunker_version,
        "unitType": unit_type,
        "parentId": parent_id,
        "embedding": embedding or [1.0, 0.0],
        "metadata": {},
    }


# ---------- index schema ----------


def test_vector_fields_include_c3_unit_filters() -> None:
    filters = {
        field["path"]
        for field in indexes.VECTOR_FIELDS
        if field["type"] == "filter"
    }
    assert {
        "workspaceId",
        "documentId",
        "indexStatus",
        "guidelineStatus",
        "society",
        "year",
        "unitType",
        "parentId",
        "sectionPath",
        "evidenceEligible",
    } <= filters


def test_text_mappings_include_section_path_semantic_and_unit_filters() -> None:
    fields = indexes.TEXT_MAPPINGS["fields"]
    for name in (
        "text",
        "section",
        "title",
        "workspaceId",
        "indexStatus",
        "guidelineStatus",
        "sectionPath",
        "unitType",
        "parentId",
        "semantic",
        "evidenceEligible",
    ):
        assert name in fields
    assert fields["evidenceEligible"]["type"] == "boolean"
    assert indexes.TEXT_MAPPINGS["dynamic"] is False


class _SearchCollection:
    def __init__(self, existing: list[dict[str, Any]]) -> None:
        self.indexes = existing
        self.updated: list[tuple[str, dict[str, Any]]] = []
        self.created: list[Any] = []

    def list_search_indexes(self) -> list[dict[str, Any]]:
        return self.indexes

    def create_search_index(self, model: Any) -> str:
        self.created.append(model)
        self.indexes.append(
            {
                "name": model.document.get("name"),
                "queryable": True,
                "latestDefinition": model.document.get("definition"),
            }
        )
        return str(model.document.get("name"))

    def update_search_index(self, name: str, definition: dict[str, Any]) -> None:
        self.updated.append((name, definition))
        for idx in self.indexes:
            if idx.get("name") == name:
                idx["latestDefinition"] = definition


def _index_settings() -> SimpleNamespace:
    return SimpleNamespace(
        vector_index_name="chunks_vector",
        text_index_name="chunks_search",
        embedding_dim=768,
        hybrid_search_enabled=True,
        vector_index_wait_seconds=1,
    )


def test_existing_vector_index_is_updated_with_unit_filter_paths(
    monkeypatch: Any,
) -> None:
    old_definition = {
        "fields": [
            {"type": "vector", "path": "embedding", "numDimensions": 768},
            {"type": "filter", "path": "workspaceId"},
            {"type": "filter", "path": "indexStatus"},
            {"type": "filter", "path": "guidelineStatus"},
        ]
    }
    collection = _SearchCollection(
        [
            {
                "name": "chunks_vector",
                "queryable": True,
                "latestDefinition": old_definition,
            }
        ]
    )
    monkeypatch.setattr(indexes, "get_settings", _index_settings)
    result = asyncio.run(
        indexes.ensure_vector_index(
            SimpleNamespace(chunks=collection), wait_seconds=1
        )
    )
    assert result["name"] == "chunks_vector"
    assert len(collection.updated) == 1
    name, definition = collection.updated[0]
    assert name == "chunks_vector"
    paths = {field["path"] for field in definition["fields"]}
    assert {"unitType", "parentId", "sectionPath"} <= paths
    assert "workspaceId" in paths and "indexStatus" in paths


def test_current_vector_index_is_not_updated(monkeypatch: Any) -> None:
    current = {
        "name": "chunks_vector",
        "queryable": True,
        "latestDefinition": {"fields": indexes.VECTOR_FIELDS},
    }
    collection = _SearchCollection([current])
    monkeypatch.setattr(indexes, "get_settings", _index_settings)
    asyncio.run(
        indexes.ensure_vector_index(
            SimpleNamespace(chunks=collection), wait_seconds=1
        )
    )
    assert collection.updated == []


def test_existing_text_index_is_updated_with_section_path_and_semantic(
    monkeypatch: Any,
) -> None:
    old_definition = {
        "mappings": {
            "dynamic": False,
            "fields": {
                "text": {"type": "string"},
                "section": {"type": "string"},
                "title": {"type": "string"},
                "workspaceId": {"type": "string"},
                "indexStatus": {"type": "string"},
                "guidelineStatus": {"type": "string"},
            },
        }
    }
    collection = _SearchCollection(
        [
            {
                "name": "chunks_search",
                "queryable": True,
                "latestDefinition": old_definition,
            }
        ]
    )
    monkeypatch.setattr(indexes, "get_settings", _index_settings)
    asyncio.run(
        indexes.ensure_text_index(
            SimpleNamespace(chunks=collection), wait_seconds=1
        )
    )
    assert len(collection.updated) == 1
    name, definition = collection.updated[0]
    assert name == "chunks_search"
    fields = definition["mappings"]["fields"]
    assert {"sectionPath", "unitType", "parentId", "semantic"} <= fields.keys()


# ---------- retrieval filters ----------


def test_retrieval_filter_keeps_workspace_and_status_and_adds_unit_filters() -> None:
    base = build_retrieval_filter("ws-1", False)
    assert base == {
        "workspaceId": "ws-1",
        "indexStatus": "indexed",
        "guidelineStatus": "final",
        "evidenceEligible": True,
    }
    assert "evidenceEligible" not in build_retrieval_filter(
        "ws-1", False, non_evidence_policy="include"
    )
    draft = build_retrieval_filter(
        "ws-1",
        True,
        unit_types=["rec"],
        parent_id="p1",
        section_path="Sepsis > Treatment",
    )
    assert draft["guidelineStatus"] == {"$in": ["final", "draft"]}
    assert draft["unitType"] == "rec"
    assert draft["parentId"] == "p1"
    assert draft["sectionPath"] == "Sepsis > Treatment"
    multi = build_retrieval_filter("ws-1", False, unit_types=["rec", "table"])
    assert multi["unitType"] == {"$in": ["rec", "table"]}


def test_retriever_filter_and_text_filter_clauses_include_unit_filters() -> None:
    retriever = AtlasRetriever(
        db=_Db(),
        inference=_Inference(),
        workspace_id="ws-1",
        include_draft=False,
        min_score=0.0,
        top_k=5,
        unit_types=["rec"],
        parent_id="p1",
        section_path="Sepsis > Treatment",
    )
    vector_filter = retriever._filter()
    assert vector_filter["workspaceId"] == "ws-1"
    assert vector_filter["indexStatus"] == "indexed"
    assert vector_filter["guidelineStatus"] == "final"
    assert vector_filter["unitType"] == "rec"
    assert vector_filter["parentId"] == "p1"
    assert vector_filter["sectionPath"] == "Sepsis > Treatment"
    clauses = retriever._text_filter_clauses()
    assert {"equals": {"path": "workspaceId", "value": "ws-1"}} in clauses
    assert {"equals": {"path": "indexStatus", "value": "indexed"}} in clauses
    assert {
        "in": {"path": "unitType", "value": ["rec"]}
    } in clauses
    assert {"equals": {"path": "parentId", "value": "p1"}} in clauses
    assert {
        "equals": {"path": "sectionPath", "value": "Sepsis > Treatment"}
    } in clauses


def test_text_search_paths_add_semantic_only_when_enabled(monkeypatch: Any) -> None:
    db = _Db(text_rows=[])
    retriever = AtlasRetriever(
        db=db,
        inference=_Inference(),
        workspace_id="ws-1",
        include_draft=False,
        min_score=0.0,
        top_k=5,
        unit_types=["rec"],
        parent_id="p1",
        section_path="Sepsis",
    )
    monkeypatch.setattr(
        analysis,
        "get_settings",
        lambda: _settings(hybrid_search_enabled=True),
    )
    asyncio.run(retriever._text_search("septic shock"))
    stage = db.chunks.aggregate_calls[-1][0]["$search"]
    paths = stage["compound"]["must"][0]["text"]["path"]
    assert paths == ["text", "section", "title"]
    filters = stage["compound"]["filter"]
    assert {"in": {"path": "unitType", "value": ["rec"]}} in filters
    assert {"equals": {"path": "parentId", "value": "p1"}} in filters
    assert {"equals": {"path": "sectionPath", "value": "Sepsis"}} in filters

    monkeypatch.setattr(
        analysis,
        "get_settings",
        lambda: _settings(
            hybrid_search_enabled=True, semantic_in_text_index=True
        ),
    )
    asyncio.run(retriever._text_search("septic shock"))
    stage = db.chunks.aggregate_calls[-1][0]["$search"]
    assert "semantic" in stage["compound"]["must"][0]["text"]["path"]


def test_retrievable_accepts_only_child_rec_table_and_legacy_hits() -> None:
    base = {"indexStatus": "indexed", "chunkerVersion": "3"}
    for unit_type in ("rec", "child", "table", "merged", "", None):
        doc = dict(base)
        if unit_type is not None:
            doc["unitType"] = unit_type
        assert retrievable(doc), unit_type
    for unit_type in ("parent", "heading"):
        assert not retrievable(dict(base, unitType=unit_type)), unit_type
    assert not retrievable({"indexStatus": "indexed", "superseded": True})
    assert not retrievable({"indexStatus": "not_indexed"})
    assert not retrievable(
        {"indexStatus": "indexed", "chunkerVersion": "2"}, "3"
    )
    assert retrievable({"indexStatus": "indexed"}, "2")


# ---------- header content / embedding input ----------


def test_structured_context_header_adds_section_path_rec_number_and_strength() -> None:
    document = {"title": "Synthetic Guideline", "society": "TEST", "year": 2026}
    chunk = {
        "section": "Treatment",
        "sectionPath": ["Sepsis", "Treatment"],
        "recommendation": "3.2",
        "grade": "A-II",
        "page": 4,
    }
    structured = chunker.context_header(document, chunk, content="structured")
    assert "Sepsis > Treatment" in structured
    assert "Rec 3.2" in structured
    assert "A-II" in structured
    assert structured.endswith("p.4")
    basic = chunker.context_header(document, chunk)
    assert "Sepsis > Treatment" not in basic
    assert "Rec 3.2" not in basic
    assert basic.endswith("Treatment · p.4")


def test_embedding_input_includes_semantic_only_when_enabled() -> None:
    chunk = {
        "contextHeader": "Guideline · p.2",
        "semantic": "Preferred empiric regimen for severe infection.",
        "text": "Piperacillin-tazobactam 4.5 g IV q6h.",
    }
    assert chunker.embedding_input(chunk).splitlines() == [
        "Guideline · p.2",
        "Piperacillin-tazobactam 4.5 g IV q6h.",
    ]
    assert chunker.embedding_input(chunk, include_semantic=True).splitlines() == [
        "Guideline · p.2",
        "Preferred empiric regimen for severe infection.",
        "Piperacillin-tazobactam 4.5 g IV q6h.",
    ]


# ---------- parent expansion ----------


def test_expand_to_parent_keeps_child_fields_and_returns_a_copy() -> None:
    hit = {
        "chunk_id": "c1",
        "text": "We recommend norepinephrine.",
        "page": "3",
        "bboxes": [[1.0, 2.0, 3.0, 4.0]],
    }
    expanded = expand_to_parent(
        hit, {"text": "Full subsection.", "pageStart": 2, "pageEnd": 4}
    )
    assert expanded["chunk_id"] == "c1"
    assert expanded["text"] == hit["text"]
    assert expanded["page"] == "3"
    assert expanded["bboxes"] == hit["bboxes"]
    assert expanded["parent_text"] == "Full subsection."
    assert expanded["parent_page_start"] == 2
    assert expanded["parent_page_end"] == 4
    assert "parent_text" not in hit
    assert expand_to_parent(hit, None) == hit


def test_retriever_expand_to_parent_helper_fetches_by_parent_id(
    monkeypatch: Any,
) -> None:
    db = _Db(
        parent_rows=[
            {"_id": "p1", "text": "Parent text.", "pageStart": 1, "pageEnd": 2}
        ]
    )
    retriever = AtlasRetriever(
        db=db,
        inference=_Inference(),
        workspace_id="ws-1",
        include_draft=False,
        min_score=0.0,
        top_k=5,
    )
    monkeypatch.setattr(analysis, "get_settings", lambda: _settings())
    expanded = asyncio.run(
        retriever.expand_to_parent(
            {"chunk_id": "c1", "parent_id": "p1", "text": "child"}
        )
    )
    assert expanded["chunk_id"] == "c1"
    assert expanded["text"] == "child"
    assert expanded["parent_text"] == "Parent text."
    query, _ = db.chunks.find_calls[0]
    assert query == {
        "_id": "p1",
        "workspaceId": "ws-1",
        "unitType": "parent",
    }
    monkeypatch.setattr(
        analysis, "get_settings", lambda: _settings(parent_expansion=False)
    )
    unchanged = asyncio.run(
        retriever.expand_to_parent(
            {"chunk_id": "c1", "parent_id": "p1", "text": "child"}
        )
    )
    assert "parent_text" not in unchanged
    assert len(db.chunks.find_calls) == 1


def test_parent_expansion_switch_skips_parent_fetch(monkeypatch: Any) -> None:
    db = _Db(
        parent_rows=[
            {"_id": "p1", "text": "Parent text.", "pageStart": 1, "pageEnd": 2}
        ]
    )
    retriever = AtlasRetriever(
        db=db,
        inference=_Inference(),
        workspace_id="ws-1",
        include_draft=False,
        min_score=0.0,
        top_k=5,
    )
    monkeypatch.setattr(
        analysis, "get_settings", lambda: _settings(parent_expansion=False)
    )
    hits = [{"chunk_id": "c1", "parent_id": "p1", "text": "child"}]
    result = asyncio.run(retriever._expand_parents(hits))
    assert result[0] == hits[0]
    assert db.chunks.find_calls == []


# ---------- per-stage trace ----------


def _trace_db() -> _Db:
    vector_rows = [
        _doc("c1", section="A", page=1, text="alpha recommendation", embedding=[1.0, 0.0]),
        _doc("c2", section="A", page=1, text="beta recommendation", embedding=[0.9, 0.1]),
        _doc("c7", section="A", page=1, text="alpha recommendation", embedding=[0.95, 0.05]),
        _doc("c3", section="B", page=2, text="gamma recommendation", embedding=[0.8, 0.2]),
        _doc("c4", unit_type="child", section="C", page=3, text="delta recommendation", embedding=[0.7, 0.3]),
        _doc("c5", unit_type="table", section="D", page=4, text="epsilon recommendation", embedding=[0.6, 0.4]),
        _doc("p1", unit_type="parent", section="A", page=1, text="parent text", embedding=[0.5, 0.5]),
        _doc("stale", section="A", page=1, text="stale recommendation", chunker_version="2", embedding=[0.4, 0.6]),
        _doc("bad", unit_type="heading", section="A", page=1, text="heading text", embedding=[0.3, 0.7]),
    ]
    text_rows = [
        _doc("c3", section="B", page=2, text="gamma recommendation", embedding=[0.8, 0.2]),
    ]
    parent_rows = [
        {"_id": "p1", "text": "Parent section text.", "pageStart": 1, "pageEnd": 4}
    ]
    return _Db(
        vector_rows=vector_rows,
        text_rows=text_rows,
        parent_rows=parent_rows,
        documents=[{"_id": "doc-1", "activeChunkerVersion": "3"}],
    )


def _rerank_scores() -> dict[str, float]:
    return {
        "alpha": 0.95,
        "beta": 0.85,
        "gamma": 0.75,
        "delta": 0.70,
        "epsilon": 0.20,
        "stale": 0.90,
    }


def test_reranker_disabled_skips_rerank_and_gate(monkeypatch: Any) -> None:
    db = _trace_db()
    monkeypatch.setattr(
        analysis,
        "get_settings",
        lambda: _settings(
            hybrid_search_enabled=False,
            section_cap=0,
            mmr_enabled=False,
            parent_expansion=False,
            retrieval_mode="finalist2",
            reranker_enabled=False,
        ),
    )
    inference = _Inference(_rerank_scores())
    retriever = AtlasRetriever(
        db=db,
        inference=inference,
        workspace_id="ws-1",
        include_draft=False,
        min_score=0.60,
        top_k=2,
    )
    result = asyncio.run(retriever.retrieve("septic shock"))
    assert inference.pairs == [], "rerank must not be called when disabled"
    assert result["rerankFailed"] is False
    # Honest gate: RRF order without a reranker is never reported as "pass".
    assert result["gateZone"] == "uncalibrated"
    assert result["gateStatus"] == "reranker_disabled_uncalibrated"
    assert result["gate"]["disabled"] is True
    assert result["gate"]["status"] == "reranker_disabled_uncalibrated"
    assert result["gate"]["reason"] == "reranker_disabled"
    assert result["trace"]["stages"]["rerank"]["skipped"] is True
    assert result["trace"]["stages"]["gate"]["disabled"] is True
    assert len(result["chunks"]) == 2
    assert result["chunks"][0]["chunk_id"] in {"c1", "c2", "c3", "c4", "c5", "c7"}


def test_retrieval_trace_records_stages_scores_and_drop_reasons(
    monkeypatch: Any,
) -> None:
    db = _trace_db()
    monkeypatch.setattr(
        analysis,
        "get_settings",
        lambda: _settings(
            hybrid_search_enabled=True,
            section_cap=1,
            mmr_enabled=True,
            top_k=2,
        ),
    )
    retriever = AtlasRetriever(
        db=db,
        inference=_Inference(_rerank_scores()),
        workspace_id="ws-1",
        include_draft=False,
        min_score=0.60,
        top_k=2,
    )
    result = asyncio.run(retriever.retrieve("septic shock"))
    trace = result["trace"]
    stages = trace["stages"]
    assert set(stages) == {
        "vector",
        "text",
        "rrf",
        "rerank",
        "dedupe",
        "section_cap",
        "mmr",
        "top_k",
    }
    # Every stage records candidate ids with scores.
    for name, stage in stages.items():
        assert isinstance(stage["candidates"], list), name
        assert isinstance(stage["dropped"], list), name
        for candidate in stage["candidates"]:
            assert "id" in candidate and "score" in candidate, name
    vector_dropped = {item["id"]: item["reason"] for item in stages["vector"]["dropped"]}
    assert vector_dropped["p1"] == "parent_unit"
    assert vector_dropped["bad"] == "unit_type_heading"
    assert "stale" in {item["id"] for item in stages["vector"]["candidates"]}
    assert "c3" in {item["id"] for item in stages["text"]["candidates"]}
    rrf_dropped = {item["id"]: item["reason"] for item in stages["rrf"]["dropped"]}
    assert rrf_dropped["stale"] == "inactive_chunker_version"
    rerank_dropped = {
        item["id"]: item["reason"] for item in stages["rerank"]["dropped"]
    }
    assert rerank_dropped["c5"] == "below_min_score"
    assert stages["rerank"]["threshold"] == 0.60
    assert stages["rerank"]["rerankFailed"] is False
    dedupe_dropped = {
        item["id"]: item["reason"] for item in stages["dedupe"]["dropped"]
    }
    assert dedupe_dropped["c7"] == "duplicate_text"
    cap_dropped = {
        item["id"]: item["reason"] for item in stages["section_cap"]["dropped"]
    }
    assert cap_dropped["c2"] == "section_cap"
    assert stages["section_cap"]["cap"] == 1
    mmr_dropped = stages["mmr"]["dropped"]
    assert len(mmr_dropped) == 1
    assert mmr_dropped[0]["reason"] == "mmr_not_selected"
    assert stages["top_k"]["dropped"] == []
    assert len(result["chunks"]) == 2
    assert trace["parent_expansion"]["enabled"] is True
    assert set(trace["parent_expansion"]["expanded"]) == {
        item["chunk_id"] for item in result["chunks"]
    }
    for item in result["chunks"]:
        assert item["parent_text"] == "Parent section text."
        assert item["chunk_id"] != "p1"


def test_retrieval_trace_records_top_k_drops(monkeypatch: Any) -> None:
    db = _trace_db()
    monkeypatch.setattr(
        analysis,
        "get_settings",
        lambda: _settings(
            hybrid_search_enabled=False,
            section_cap=1,
            mmr_enabled=False,
            top_k=1,
        ),
    )
    retriever = AtlasRetriever(
        db=db,
        inference=_Inference(_rerank_scores()),
        workspace_id="ws-1",
        include_draft=False,
        min_score=0.60,
        top_k=1,
    )
    result = asyncio.run(retriever.retrieve("septic shock"))
    stages = result["trace"]["stages"]
    assert stages["mmr"]["enabled"] is False
    dropped = {item["id"]: item["reason"] for item in stages["top_k"]["dropped"]}
    assert dropped
    assert set(dropped.values()) == {"top_k_limit"}
    assert len(result["chunks"]) == 1
