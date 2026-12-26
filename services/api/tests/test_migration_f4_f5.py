"""F4/F5 migration regression tests: vector index dimension change and C4 defaults."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

from app.core.config import Settings
from app.db import indexes


class _DimCollection:
    def __init__(self) -> None:
        self.indexes: list[dict[str, Any]] = [
            {
                "name": "chunks_vector",
                "queryable": True,
                "latestDefinition": {
                    "fields": [
                        {"type": "vector", "path": "embedding", "numDimensions": 768},
                        *[
                            {"type": "filter", "path": path}
                            for path in indexes.VECTOR_FILTER_PATHS
                        ],
                    ]
                },
            }
        ]
        self.updated: list[tuple[str, dict[str, Any]]] = []
        self.dropped: list[str] = []
        self.created: list[Any] = []

    def list_search_indexes(self) -> list[dict[str, Any]]:
        return self.indexes

    def update_search_index(self, name: str, definition: dict[str, Any]) -> None:
        self.updated.append((name, definition))
        raise RuntimeError("numDimensions cannot be updated in place")

    def drop_search_index(self, name: str) -> bool:
        self.dropped.append(name)
        self.indexes = [idx for idx in self.indexes if idx.get("name") != name]
        return True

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


def test_vector_index_is_recreated_when_dimensions_change(monkeypatch: Any) -> None:
    collection = _DimCollection()
    settings = SimpleNamespace(
        vector_index_name="chunks_vector",
        text_index_name="chunks_search",
        embedding_dim=1024,
        hybrid_search_enabled=False,
        vector_index_wait_seconds=1,
    )
    monkeypatch.setattr(indexes, "get_settings", lambda: settings)
    result = asyncio.run(
        indexes.ensure_vector_index(SimpleNamespace(chunks=collection), wait_seconds=1)
    )
    assert collection.dropped == ["chunks_vector"]
    assert len(collection.created) == 1
    assert result["name"] == "chunks_vector"
    fields = result["latestDefinition"]["fields"]
    assert fields[0]["numDimensions"] == 1024


def test_c4_chunking_defaults_are_aligned(monkeypatch: Any) -> None:
    monkeypatch.delenv("CHUNKER_STRATEGY", raising=False)
    monkeypatch.delenv("CHUNK_TARGET_TOKENS", raising=False)
    monkeypatch.delenv("CHUNK_MAX_TOKENS", raising=False)
    monkeypatch.delenv("PARENT_EXPANSION", raising=False)
    settings = Settings(_env_file=None)
    assert settings.chunker_strategy == "structure_v3"
    assert settings.embedding_header_content == "basic"
    assert settings.chunk_target_tokens == 220
    assert settings.chunk_max_tokens == 500
    assert settings.parent_expansion is False
