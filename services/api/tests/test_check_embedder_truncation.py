"""Synthetic tests for scripts/check_embedder_truncation.py (Task E1)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "check_embedder_truncation.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


trunc = _load_module("check_embedder_truncation", SCRIPT)


class FakeTokenizer:
    model_max_length = 512

    def __init__(self) -> None:
        self.seen: list[str] = []

    def __call__(self, text: str, **kwargs: object) -> dict[str, list[int]]:
        self.seen.append(text)
        return {"input_ids": [1] * len(text.split())}

    def encode(self, text: str, **kwargs: object) -> list[int]:
        return [1] * len(text.split())


def _write_inputs(tmp_path: Path) -> tuple[Path, Path]:
    profile_key = "structure_v3|target=220|header=basic|max=500"
    chunks = {
        "doc.pdf": {
            profile_key: [
                {"i": 0, "unitType": "parent", "page": 1, "text": "Parent text"},
                {
                    "i": 1,
                    "unitType": "child",
                    "page": 1,
                    "text": "short text",
                    "contextHeader": "Doc\nSection 1",
                },
                {
                    "i": 2,
                    "unitType": "child",
                    "page": 1,
                    "text": " ".join(f"w{index}" for index in range(400)),
                    "contextHeader": "Doc\nSection 1",
                },
            ]
        }
    }
    pages = [
        {
            "documentId": "doc.pdf",
            "pageCount": 1,
            "pages": [{"page": 1, "text": "short text\n"}],
        }
    ]
    cache_path = tmp_path / "cache.json"
    pages_path = tmp_path / "pages.json"
    cache_path.write_text(json.dumps(chunks), encoding="utf-8")
    pages_path.write_text(json.dumps(pages), encoding="utf-8")
    return cache_path, pages_path


def test_load_units_skips_parents_and_headers(tmp_path: Path) -> None:
    cache_path, pages_path = _write_inputs(tmp_path)
    units = trunc.load_units(cache_path, "structure_v3|target=220|header=basic|max=500", pages_path)
    assert [unit["id"] for unit in units] == ["doc.pdf#1", "doc.pdf#2"]
    assert all(unit["embeddingInput"].startswith(("short", "w0")) for unit in units)
    assert all("Section 1" not in unit["embeddingInput"] for unit in units)
    assert all(isinstance(unit["evidenceEligible"], bool) for unit in units)


def test_check_profile_counts_against_effective_limit(
    tmp_path: Path, monkeypatch
) -> None:
    import transformers

    cache_path, pages_path = _write_inputs(tmp_path)
    units = trunc.load_units(cache_path, "structure_v3|target=220|header=basic|max=500", pages_path)

    fake = FakeTokenizer()
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *args, **kwargs: fake),
    )
    result = trunc.check_profile("pubmedbert_msmarco", units)
    assert result["maxLength"] == 350
    assert result["effectiveLimit"] == 350
    assert result["totalUnits"] == 2
    assert result["truncatedUnits"] == 1
    assert result["truncatedPct"] == 50.0
    assert result["maxTokens"] == 400

    bm = trunc.check_profile("bmretriever_410m", units)
    assert bm["effectiveLimit"] == 511
    assert bm["appendEos"] is True
    assert bm["prefixTokens"] > 0
    assert any(fake.seen)

    markdown = trunc.render_markdown([result], units, "key")
    assert "pubmedbert_msmarco" in markdown
    assert "50.00%" in markdown
