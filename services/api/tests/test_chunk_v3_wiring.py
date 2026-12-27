"""Synthetic Phase C2 tests for service wiring of chunker v3 units.

Covers ingestion storage (parents, parentId, activeChunkerVersion), indexing
(parent skip + truncation count), retrieval (active version filter + parent
expansion), document profile gradeSystem suggestion and page figure metadata.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

from app.rag import embed_tokens, pdf_repair
from app.repositories import content
from app.services import chunking, document_profile, indexing
from app.services.analysis import AtlasRetriever, retrievable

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
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _document() -> dict[str, Any]:
    return {
        "_id": "doc-1",
        "workspaceId": "ws-1",
        "title": "Synthetic ICU Guideline",
        "society": "TEST",
        "year": 2026,
        "fileName": "synthetic.pdf",
        "guidelineStatus": "final",
        "documentType": "guideline",
        "version": "",
        "planSource": "manual",
    }


def _run_chunk_document(
    monkeypatch: Any, settings: SimpleNamespace
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    inserted: list[dict[str, Any]] = []
    active: dict[str, Any] = {}
    deleted: list[tuple[Any, ...]] = []

    async def fake_all(_db: Any, _ws: Any, _doc: Any) -> list[dict[str, Any]]:
        return []

    async def fake_delete(_db: Any, ws: Any, doc_id: Any) -> None:
        deleted.append((ws, doc_id))

    async def fake_insert(_db: Any, docs: list[dict[str, Any]]) -> int:
        inserted.extend(docs)
        return len(docs)

    async def fake_active(
        _db: Any, *, workspace_id: str, document_id: str, version: str
    ) -> None:
        active.update(
            {"workspaceId": workspace_id, "documentId": document_id, "version": version}
        )

    async def fake_glossary(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(chunking, "get_settings", lambda: settings)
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
    count = asyncio.run(
        chunking.chunk_document(
            None,
            document=_document(),
            pages=[{"page": 1, "text": IDSA_TEXT}],
            plan={},
        )
    )
    assert count == len(inserted)
    assert deleted
    return inserted, active, {"count": count}


def test_chunk_document_marks_semantic_pending_for_evidence_only(
    monkeypatch: Any,
) -> None:
    docs, _, _ = _run_chunk_document(
        monkeypatch,
        _settings(chunker_strategy="structure_v3", chunk_semantic_enabled=True),
    )
    parents = [doc for doc in docs if doc.get("unitType") == "parent"]
    assert parents and all("semanticStatus" not in doc for doc in parents)
    evidence = [
        doc
        for doc in docs
        if doc.get("unitType") != "parent" and doc.get("evidenceEligible") is True
    ]
    assert evidence and all(doc.get("semanticStatus") == "pending" for doc in evidence)
    assert all(doc.get("semantic", "") == "" for doc in docs)


def test_chunk_document_stores_v3_units_with_parent_ids(monkeypatch: Any) -> None:
    docs, active, _ = _run_chunk_document(
        monkeypatch, _settings(chunker_strategy="structure_v3")
    )
    parents = [doc for doc in docs if doc.get("unitType") == "parent"]
    recs = [doc for doc in docs if doc.get("unitType") == "rec"]
    assert len(parents) == 1
    assert len(recs) == 3
    parent = parents[0]
    assert parent["status"] == "accepted"
    assert parent["embed"] is False
    assert parent["indexStatus"] == "not_indexed"
    assert parent["embeddingText"] == ""
    assert parent["parentId"] is None
    parent_ids = {str(doc["_id"]) for doc in parents}
    assert parent["_id"] in parent_ids
    for doc in recs:
        assert doc["chunkerVersion"] == "3"
        assert doc["parentId"] in parent_ids
        assert doc["embed"] is True
        assert doc["sectionPath"] == ["Diagnostic Evaluation"]
        assert doc["boundaryReason"] == "recommendation"
        assert doc["pageStart"] == 1 and doc["pageEnd"] == 1
        assert isinstance(doc["bboxes"], list)
        assert set(doc["flags"]) == {
            "figureAdjacent",
            "headingFontDisagreement",
            "gradeMissing",
            "overLimit",
        }
        assert doc["metadata"]["recommendation"] == doc["metadata"]["recommendation"]
        assert doc["metadata"]["gradeSystem"] == "idsa"
    assert [doc["chunkIndex"] for doc in docs] == list(range(len(docs)))
    assert active["version"] == "3"
    assert active["documentId"] == "doc-1"


def test_chunk_document_default_v2_keeps_legacy_shape(monkeypatch: Any) -> None:
    docs, active, _ = _run_chunk_document(
        monkeypatch, _settings(chunker_strategy="page_bounded_v2")
    )
    assert docs
    assert all(doc["chunkerVersion"] == "2" for doc in docs)
    assert all("unitType" not in doc for doc in docs)
    assert all(doc["status"] == "pending" for doc in docs)
    assert active["version"] == "2"


def test_retrievable_enforces_active_chunker_version_and_skips_parents() -> None:
    indexed = {"indexStatus": "indexed", "chunkerVersion": "3", "unitType": "rec"}
    assert retrievable(indexed) is True
    assert retrievable(indexed, "3") is True
    assert retrievable(indexed, "2") is False
    assert retrievable({**indexed, "unitType": "parent"}, "3") is False
    assert retrievable({"indexStatus": "indexed", "chunkerVersion": "2"}, "2") is True
    assert retrievable({"indexStatus": "indexed", "chunkerVersion": "2"}, "3") is False
    # Legacy chunks without a version count as generation 2.
    assert retrievable({"indexStatus": "indexed"}, "2") is True
    assert retrievable({"indexStatus": "indexed"}, "3") is False
    assert retrievable({"indexStatus": "not_indexed", "chunkerVersion": "3"}, "3") is False
    assert retrievable({"indexStatus": "indexed", "superseded": True}) is False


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
        self.find_calls: list[tuple[Any, Any]] = []
        self.aggregate_calls: list[Any] = []
        self.inserted: list[dict[str, Any]] = []

    def find(
        self, query: dict[str, Any], projection: dict[str, Any] | None = None
    ) -> _FakeCursor:
        self.find_calls.append((query, projection))
        return _FakeCursor(self.rows)

    async def aggregate(self, pipeline: list[dict[str, Any]]) -> _FakeCursor:
        self.aggregate_calls.append(pipeline)
        return _FakeCursor(self.rows)

    async def insert_one(self, doc: dict[str, Any]) -> Any:
        self.inserted.append(doc)
        return SimpleNamespace(inserted_id=doc.get("_id"))

    async def update_many(self, *_args: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(modified_count=1)


class _FakeDb:
    def __init__(self) -> None:
        self.chunks = _FakeCollection()
        self.documents = _FakeCollection()


class _FakeInference:
    def __init__(self) -> None:
        self.embedding_model = "fake-embedder"
        self.embedded_texts: list[str] = []

    async def embed(
        self, texts: list[str], mode: str = "document", embedder_id: str | None = None
    ) -> list[list[float]]:
        self.embedded_texts.extend(texts)
        return [[0.1, 0.2] for _ in texts]

    async def rerank(
        self, query: str, pairs: list[str], reranker_id: str | None = None
    ) -> list[float]:
        return [0.9 for _ in pairs]


def _retrieval_settings() -> SimpleNamespace:
    return SimpleNamespace(
        vector_index_name="idx",
        vector_num_candidates=10,
        vector_candidate_limit=10,
        hybrid_search_enabled=False,
        rrf_k=60,
        rerank_max_chars=2000,
        section_cap=0,
        mmr_enabled=False,
        mmr_lambda=0.5,
    )


def test_atlas_retriever_filters_active_version_and_expands_parent(
    monkeypatch: Any,
) -> None:
    import app.services.analysis as analysis

    chunk_rows = [
        {
            "_id": "c1",
            "documentId": "doc-1",
            "workspaceId": "ws-1",
            "page": 3,
            "section": "Hemodynamics",
            "text": "We recommend norepinephrine.",
            "guidelineStatus": "final",
            "indexStatus": "indexed",
            "chunkerVersion": "3",
            "unitType": "rec",
            "parentId": "p1",
            "embedding": [0.1, 0.2],
            "metadata": {},
        },
        {
            "_id": "c2",
            "documentId": "doc-1",
            "workspaceId": "ws-1",
            "page": 2,
            "section": "Old",
            "text": "Stale v2 chunk text.",
            "guidelineStatus": "final",
            "indexStatus": "indexed",
            "chunkerVersion": "2",
            "embedding": [0.1, 0.2],
            "metadata": {},
        },
        {
            "_id": "p1",
            "documentId": "doc-1",
            "workspaceId": "ws-1",
            "page": 2,
            "section": "Hemodynamics",
            "text": "Parent full subsection text.",
            "guidelineStatus": "final",
            "indexStatus": "indexed",
            "chunkerVersion": "3",
            "unitType": "parent",
            "embedding": [0.1, 0.2],
            "metadata": {},
        },
        {
            "_id": "c3",
            "documentId": "doc-2",
            "workspaceId": "ws-1",
            "page": 5,
            "section": "Legacy",
            "text": "Legacy document chunk text.",
            "guidelineStatus": "final",
            "indexStatus": "indexed",
            "chunkerVersion": "2",
            "embedding": [0.1, 0.2],
            "metadata": {},
        },
    ]
    db = _FakeDb()
    db.chunks.rows = chunk_rows

    class _ParentChunks(_FakeCollection):
        def find(self, query: dict[str, Any], projection: dict[str, Any] | None = None) -> _FakeCursor:
            self.find_calls.append((query, projection))
            if query.get("unitType") == "parent":
                return _FakeCursor(
                    [
                        {
                            "_id": "p1",
                            "text": "Parent full subsection text.",
                            "pageStart": 2,
                            "pageEnd": 4,
                            "page": 2,
                        }
                    ]
                )
            return _FakeCursor([])

    db.chunks = _ParentChunks(chunk_rows)
    db.documents = _FakeCollection(
        [
            {"_id": "doc-1", "activeChunkerVersion": "3"},
            {"_id": "doc-2"},
        ]
    )
    monkeypatch.setattr(analysis, "get_settings", _retrieval_settings)
    inference = _FakeInference()
    retriever = AtlasRetriever(
        db=db,
        inference=inference,
        workspace_id="ws-1",
        include_draft=False,
        min_score=0.0,
        top_k=5,
    )
    result = asyncio.run(retriever.retrieve("septic shock vasopressor"))
    chunks = result["chunks"]
    ids = {item["chunk_id"] for item in chunks}
    assert "c1" in ids
    assert "c3" in ids
    assert "c2" not in ids  # stale chunker generation for an active v3 document
    assert "p1" not in ids  # parent units are never retrieval results
    rec = next(item for item in chunks if item["chunk_id"] == "c1")
    assert rec["parent_id"] == "p1"
    assert rec["parent_text"] == "Parent full subsection text."
    assert rec["parent_page_start"] == 2
    assert rec["parent_page_end"] == 4
    assert rec["unit_type"] == "rec"
    assert rec["chunker_version"] == "3"
    legacy = next(item for item in chunks if item["chunk_id"] == "c3")
    assert "parent_text" not in legacy
    assert result["context"] == "\n\n".join(item["text"] for item in chunks)
    # Vector search projection now carries the v3 unit fields.
    stage, project = db.chunks.aggregate_calls[0]
    projected = project["$project"]
    for field in (
        "chunkerVersion",
        "unitType",
        "parentId",
        "sectionPath",
        "pageStart",
        "pageEnd",
        "bboxes",
        "boundaryReason",
        "flags",
    ):
        assert projected.get(field) == 1


def test_index_document_skips_parents_and_logs_truncation(monkeypatch: Any) -> None:
    parent = {
        "_id": "p1",
        "unitType": "parent",
        "text": "Parent full subsection text.",
        "contextHeader": "Guideline · p.1",
        "indexStatus": "not_indexed",
        "status": "accepted",
    }
    rec = {
        "_id": "c1",
        "unitType": "rec",
        "text": "We recommend norepinephrine.",
        "contextHeader": "Guideline · p.1",
        "indexStatus": "not_indexed",
        "status": "accepted",
        "chunkerVersion": "3",
    }
    updated: list[tuple[str, dict[str, Any]]] = []
    logs: list[tuple[str, dict[str, Any]]] = []

    class _Log:
        def info(self, event: str, **kwargs: Any) -> None:
            logs.append((event, kwargs))

        def warning(self, event: str, **kwargs: Any) -> None:
            logs.append((event, kwargs))

    async def fake_document(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return _document()

    async def fake_accepted(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return [parent, rec]

    async def fake_update(
        _db: Any, *, workspace_id: str, chunk_id: str, fields: dict[str, Any]
    ) -> None:
        updated.append((str(chunk_id), fields))

    async def fake_noop(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(indexing, "get_settings", lambda: _settings())
    monkeypatch.setattr(indexing, "log", _Log())
    monkeypatch.setattr(
        embed_tokens, "get_token_counter", lambda _model: _FakeCounter(max_seq_length=350)
    )
    monkeypatch.setattr(content, "get_document", fake_document)
    monkeypatch.setattr(content, "accepted_chunks", fake_accepted)
    monkeypatch.setattr(content, "update_chunk_index", fake_update)
    monkeypatch.setattr(content, "clear_index_failure", fake_noop)
    monkeypatch.setattr(content, "mark_index_failure", fake_noop)
    inference = _FakeInference()
    indexed = asyncio.run(
        indexing.index_document(None, document=_document(), inference=inference)
    )
    assert indexed == 1
    assert [chunk_id for chunk_id, _ in updated] == ["c1"]
    assert len(inference.embedded_texts) == 1
    assert "Parent full subsection" not in inference.embedded_texts[0]
    assert updated[0][1]["indexStatus"] == "indexed"
    events = dict(logs)
    assert events["document_indexed"]["embedding_truncated_total"] == 0
    assert not any(event == "embedding_truncated_total" for event, _ in logs)


def test_index_document_warns_when_embedding_input_is_truncated(
    monkeypatch: Any,
) -> None:
    rec = {
        "_id": "c1",
        "unitType": "rec",
        "text": "one two three four five six seven eight",
        "contextHeader": "Guideline · p.1",
        "indexStatus": "not_indexed",
        "status": "accepted",
        "chunkerVersion": "3",
    }
    logs: list[tuple[str, dict[str, Any]]] = []

    class _Log:
        def info(self, event: str, **kwargs: Any) -> None:
            logs.append((event, kwargs))

        def warning(self, event: str, **kwargs: Any) -> None:
            logs.append((event, kwargs))

    async def fake_document(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return _document()

    async def fake_accepted(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return [rec]

    async def fake_noop(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def fake_update(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(indexing, "get_settings", lambda: _settings())
    monkeypatch.setattr(indexing, "log", _Log())
    monkeypatch.setattr(
        embed_tokens, "get_token_counter", lambda _model: _FakeCounter(max_seq_length=5)
    )
    monkeypatch.setattr(content, "get_document", fake_document)
    monkeypatch.setattr(content, "accepted_chunks", fake_accepted)
    monkeypatch.setattr(content, "update_chunk_index", fake_update)
    monkeypatch.setattr(content, "clear_index_failure", fake_noop)
    monkeypatch.setattr(content, "mark_index_failure", fake_noop)
    asyncio.run(indexing.index_document(None, document=_document(), inference=_FakeInference()))
    warning = next(kwargs for event, kwargs in logs if event == "embedding_truncated_total")
    assert warning["embedding_truncated_total"] == 1
    assert warning["embedder_limit"] == 5


def test_count_truncated_embeddings_helper() -> None:
    chunks = [
        {"text": "one two three", "contextHeader": "h"},
        {"text": "one two three four five six", "contextHeader": "h"},
    ]
    count = indexing.count_truncated_embeddings(
        chunks,
        count_tokens=lambda text: len(text.split()),
        limit=3,
        include_header=False,
    )
    assert count == 1
    count_with_header = indexing.count_truncated_embeddings(
        chunks,
        count_tokens=lambda text: len(text.split()),
        limit=3,
        include_header=True,
    )
    assert count_with_header == 2


def test_index_document_requires_an_embeddable_chunk(monkeypatch: Any) -> None:
    parent = {
        "_id": "p1",
        "unitType": "parent",
        "text": "Parent only.",
        "indexStatus": "not_indexed",
        "status": "accepted",
    }

    async def fake_document(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return _document()

    async def fake_accepted(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return [parent]

    monkeypatch.setattr(indexing, "get_settings", lambda: _settings())
    monkeypatch.setattr(content, "get_document", fake_document)
    monkeypatch.setattr(content, "accepted_chunks", fake_accepted)
    try:
        asyncio.run(
            indexing.index_document(
                None, document=_document(), inference=_FakeInference()
            )
        )
    except Exception as exc:
        assert "Accept at least one chunk" in str(exc)
    else:  # pragma: no cover - must raise
        raise AssertionError("index_document should reject parent-only documents")


def test_document_profile_coerces_grade_system_suggestion() -> None:
    raw = (
        '{"chunkingPlan": {"strategy": "section_aware", "gradeSystem": "KDIGO"}, '
        '"confidence": 0.8}'
    )
    parsed = document_profile._parse_profile(raw, 10)
    assert parsed.plan.gradeSystem == "kdigo"
    raw_unknown = (
        '{"chunkingPlan": {"strategy": "section_aware", "gradeSystem": "made-up"}}'
    )
    parsed = document_profile._parse_profile(raw_unknown, 10)
    # Custom/unknown grade labels are kept as metadata; chunker only uses
    # known adapters for grade extraction.
    assert parsed.plan.gradeSystem == "made-up"
    parsed = document_profile._parse_profile(
        '{"chunkingPlan": {"strategy": "page_bounded"}}', 10
    )
    assert parsed.plan.gradeSystem == ""
    assert parsed.plan.chunkerStrategy == "structure_v3"
    assert "gradeSystem" in document_profile.PROFILE_PROMPT


def test_pdf_repair_figure_info_flags_large_images() -> None:
    large = pdf_repair.figure_info([[0, 0, 612, 300]], 612, 792)
    assert large["largeImage"] is True
    assert large["imageCount"] == 1
    assert large["imageAreaRatio"] > 0.3
    small = pdf_repair.figure_info([[10, 10, 40, 40]], 612, 792)
    assert small["largeImage"] is False
    assert small["imageCount"] == 1
    empty = pdf_repair.figure_info([], 612, 792)
    assert empty == {"imageCount": 0, "imageAreaRatio": 0.0, "largeImage": False}
    clipped = pdf_repair.figure_info([[600, 700, 900, 1000]], 612, 792)
    assert clipped["imageAreaRatio"] < 0.01


def test_merge_chunks_inherits_generation_and_structure_fields() -> None:
    sources = [
        {
            "_id": "c1",
            "documentId": "doc-1",
            "chunkIndex": 1,
            "page": 2,
            "pageStart": 2,
            "pageEnd": 2,
            "section": "Shock",
            "sectionPath": ["Shock"],
            "bboxes": [[1.0, 2.0, 3.0, 4.0]],
            "text": "First recommendation.",
            "contextHeader": "Guideline · p.2",
            "chunkerVersion": "3",
            "unitType": "rec",
            "strength": "strong",
            "society": "TEST",
            "year": 2026,
        },
        {
            "_id": "c2",
            "documentId": "doc-1",
            "chunkIndex": 2,
            "page": 3,
            "pageStart": 3,
            "pageEnd": 3,
            "section": "Shock",
            "sectionPath": ["Shock"],
            "bboxes": [[5.0, 6.0, 7.0, 8.0]],
            "text": "Second recommendation.",
            "contextHeader": "Guideline · p.3",
            "chunkerVersion": "3",
            "unitType": "rec",
            "strength": "strong",
            "society": "TEST",
            "year": 2026,
        },
    ]

    class _MergeChunks(_FakeCollection):
        def find(self, query: dict[str, Any], projection: dict[str, Any] | None = None) -> _FakeCursor:
            self.find_calls.append((query, projection))
            if "$in" in query.get("_id", {}):
                return _FakeCursor(sources)
            return _FakeCursor([{"chunkIndex": 9}])

    db = _FakeDb()
    db.chunks = _MergeChunks()
    merged = asyncio.run(content.merge_chunks(db, "ws-1", ["c1", "c2"], "user-1"))
    assert merged is not None
    inserted = db.chunks.inserted[0]
    assert inserted["chunkerVersion"] == "3"
    assert inserted["unitType"] == "merged"
    assert inserted["boundaryReason"] == "merge"
    assert inserted["parentId"] is None
    assert inserted["sectionPath"] == ["Shock"]
    assert inserted["pageStart"] == 2
    assert inserted["pageEnd"] == 3
    assert inserted["bboxes"] == [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
    assert inserted["chunkIndex"] == 10
    assert inserted["status"] == "accepted"


def test_chunk_document_structured_header_carries_section_path_rec_and_grade(
    monkeypatch: Any,
) -> None:
    docs, _, _ = _run_chunk_document(
        monkeypatch,
        _settings(
            chunker_strategy="structure_v3",
            embedding_header_content="structured",
        ),
    )
    recs = [doc for doc in docs if doc.get("unitType") == "rec"]
    assert recs
    header = recs[0]["contextHeader"]
    assert "Diagnostic Evaluation" in header
    assert "Rec " in header
    assert "A-II" in header
    assert header.endswith("p.1")


def _run_index_document(
    monkeypatch: Any, settings: SimpleNamespace, chunk: dict[str, Any]
) -> list[str]:
    async def fake_document(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return _document()

    async def fake_accepted(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return [chunk]

    async def fake_noop(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(indexing, "get_settings", lambda: settings)
    monkeypatch.setattr(
        embed_tokens,
        "get_token_counter",
        lambda _model: _FakeCounter(max_seq_length=350),
    )
    monkeypatch.setattr(content, "get_document", fake_document)
    monkeypatch.setattr(content, "accepted_chunks", fake_accepted)
    monkeypatch.setattr(content, "update_chunk_index", fake_noop)
    monkeypatch.setattr(content, "clear_index_failure", fake_noop)
    monkeypatch.setattr(content, "mark_index_failure", fake_noop)
    inference = _FakeInference()
    asyncio.run(
        indexing.index_document(None, document=_document(), inference=inference)
    )
    return inference.embedded_texts


def test_index_document_includes_semantic_in_vector_only_when_enabled(
    monkeypatch: Any,
) -> None:
    rec = {
        "_id": "c1",
        "unitType": "rec",
        "text": "We recommend norepinephrine.",
        "contextHeader": "Guideline · p.1",
        "semantic": "Summary sentence for reranking only.",
        "indexStatus": "not_indexed",
        "status": "accepted",
        "chunkerVersion": "3",
    }
    off = _run_index_document(
        monkeypatch, _settings(semantic_in_vector=False), rec
    )
    assert len(off) == 1
    assert "Summary sentence" not in off[0]
    on = _run_index_document(
        monkeypatch, _settings(semantic_in_vector=True), rec
    )
    assert len(on) == 1
    assert "Summary sentence for reranking only." in on[0]
    assert on[0].splitlines() == [
        "Guideline · p.1",
        "Summary sentence for reranking only.",
        "We recommend norepinephrine.",
    ]


def test_list_chunks_hides_parents_by_default_and_stats_exclude_them() -> None:
    db = _FakeDb()
    calls: list[dict[str, Any]] = []

    class _ListChunks(_FakeCollection):
        def find(self, query: dict[str, Any], projection: dict[str, Any] | None = None) -> _FakeCursor:
            calls.append(query)
            return _FakeCursor([])

        async def count_documents(self, query: dict[str, Any]) -> int:
            calls.append(query)
            return 0

    db.chunks = _ListChunks()
    asyncio.run(content.list_chunks(db, "ws-1"))
    assert calls[0]["unitType"] == {"$ne": "parent"}
    calls.clear()
    asyncio.run(content.list_chunks(db, "ws-1", include_parents=True))
    assert "unitType" not in calls[0]

    pipeline_db = _FakeDb()
    asyncio.run(content.chunk_stats(pipeline_db, "ws-1", ["doc-1"]))
    pipeline = pipeline_db.chunks.aggregate_calls[0]
    rendered = str(pipeline)
    # Parent units are counted separately; only accepted evidence counts as toIndex.
    assert "parents" in rendered
    assert "toIndex" in rendered
    assert "evidenceEligible" in rendered
    assert "acceptedNotIndexed" in rendered
