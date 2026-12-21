"""Synthetic tests for scripts/pin_model_revision.py (Task E1)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "pin_model_revision.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


pin = _load_module("pin_model_revision", SCRIPT)
NEW_SHA = "a" * 40
OTHER_SHA = "b" * 40


def _copy_registry(tmp_path: Path) -> Path:
    target = tmp_path / "embedder_profiles.py"
    target.write_text(pin.PROFILE_FILE.read_text(encoding="utf-8"), encoding="utf-8")
    return target


def test_resolve_profile_covers_asymmetric_embedder_and_reranker() -> None:
    calls: list[str] = []

    def fetcher(repo_id: str) -> str:
        calls.append(repo_id)
        return NEW_SHA

    medcpt = pin.resolve_profile("medcpt", fetcher=fetcher)
    assert medcpt["kind"] == "embedder"
    assert medcpt["models"] == [
        "ncbi/MedCPT-Article-Encoder",
        "ncbi/MedCPT-Query-Encoder",
    ]
    assert calls == [
        "ncbi/MedCPT-Query-Encoder",
        "ncbi/MedCPT-Article-Encoder",
    ]
    assert medcpt["updates"] == {
        "query_revision": NEW_SHA,
        "document_revision": NEW_SHA,
    }
    assert set(medcpt["changed"]) == {"query_revision", "document_revision"}

    reranker = pin.resolve_profile("bge_reranker_v2_m3", fetcher=lambda _: OTHER_SHA)
    assert reranker["kind"] == "reranker"
    assert reranker["updates"] == {"revision": OTHER_SHA}
    assert reranker["changed"] == {"revision": OTHER_SHA}

    with pytest.raises(KeyError, match="unknown profile"):
        pin.resolve_profile("nope", fetcher=fetcher)


def test_same_model_is_fetched_once_for_symmetric_profiles() -> None:
    calls: list[str] = []
    pin.resolve_profile(
        "bge_large_en_v1_5", fetcher=lambda repo: calls.append(repo) or NEW_SHA
    )
    assert calls == ["BAAI/bge-large-en-v1.5"]


def test_run_pin_is_dry_run_by_default(tmp_path: Path) -> None:
    path = _copy_registry(tmp_path)
    before = path.read_text(encoding="utf-8")
    lines: list[str] = []
    results = pin.run_pin(
        ["bge_large_en_v1_5"],
        path=path,
        fetcher=lambda _: NEW_SHA,
        out=lines.append,
    )
    assert path.read_text(encoding="utf-8") == before
    assert results[0]["fileChanged"] is True
    assert results[0]["written"] is False
    assert any("would update profile" in line for line in lines)
    assert any(NEW_SHA in line for line in lines)


def test_run_pin_write_updates_only_the_target_profile(tmp_path: Path) -> None:
    path = _copy_registry(tmp_path)
    before = path.read_text(encoding="utf-8")
    old_block = pin._profile_block(before, "medcpt")
    other_block = pin._profile_block(before, "bge_m3")
    lines: list[str] = []
    results = pin.run_pin(
        ["medcpt"],
        write=True,
        path=path,
        fetcher=lambda _: NEW_SHA,
        out=lines.append,
    )
    after = path.read_text(encoding="utf-8")
    assert results[0]["written"] is True
    assert any("written to profile" in line for line in lines)
    assert NEW_SHA in pin._profile_block(after, "medcpt")
    assert pin._profile_block(after, "bge_m3") == other_block
    assert old_block != pin._profile_block(after, "medcpt")
    # Every other line is untouched.
    assert before.replace(old_block, pin._profile_block(after, "medcpt")) == after

    # A second run finds the profile already pinned and does not rewrite.
    lines.clear()
    second = pin.run_pin(
        ["medcpt"],
        write=True,
        path=path,
        fetcher=lambda _: NEW_SHA,
        out=lines.append,
    )
    assert second[0]["fileChanged"] is False
    assert second[0]["written"] is False
    assert any("already pinned" in line for line in lines)
    assert path.read_text(encoding="utf-8") == after


def test_parse_args_requires_a_target() -> None:
    with pytest.raises(SystemExit):
        pin.parse_args([])
    args = pin.parse_args(["medcpt"])
    assert args.profile == "medcpt"
    assert args.write is False
    assert pin.parse_args(["--all-candidates", "--write"]).all_candidates is True
