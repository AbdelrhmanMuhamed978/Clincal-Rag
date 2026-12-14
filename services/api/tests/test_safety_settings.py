"""Each safety setting must have a live reader and an enforced floor."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from starlette.requests import Request

from app.api.v1 import analyze as analyze_api
from app.core.config import Settings
from app.core.errors import AppError
from app.models.schemas import CaseExtractIn
from app.rag import pipeline, semantic_gate
from app.services import analysis, workspaces


def test_min_quote_match_floor_is_enforced_at_startup():
    with pytest.raises(RuntimeError, match="MIN_QUOTE_MATCH"):
        Settings(min_quote_match=0.5).validate_runtime()


def test_min_quote_match_upper_bound_is_enforced():
    with pytest.raises(RuntimeError, match="MIN_QUOTE_MATCH"):
        Settings(min_quote_match=1.5).validate_runtime()


def test_verifier_lock_is_required_outside_development():
    with pytest.raises(RuntimeError, match="VERIFIER_LOCKED"):
        Settings(
            env="production",
            jwt_secret="x" * 32,
            verifier_locked=False,
        ).validate_runtime()


def test_verifier_lock_may_be_off_in_development():
    Settings(env="development", verifier_locked=False).validate_runtime()


def test_lowered_min_quote_match_is_rejected_by_the_verifier(monkeypatch):
    monkeypatch.setattr(pipeline, "_min_quote_match", lambda: 0.4)
    item = {"tag": "S1", "rec": "Start ceftriaxone.", "quote": "start ceftriaxone"}
    source = {"S1": {"id": "S1", "text": "Start ceftriaxone now.", "strength": "strong"}}
    with pytest.raises(RuntimeError, match="MIN_QUOTE_MATCH"):
        pipeline.verify_item(item, source)
    with pytest.raises(RuntimeError, match="MIN_QUOTE_MATCH"):
        pipeline.repair_item(item, source)


def test_min_quote_match_controls_repair(monkeypatch):
    source_text = "We recommend ceftriaxone 2 g IV for 7 days in adults."
    item = {
        "tag": "S1",
        "rec": source_text,
        "quote": "We recommend ceftriaxone 2 g IV for seven days in adults",
    }
    sources = {"S1": {"id": "S1", "text": source_text, "strength": "strong"}}

    monkeypatch.setattr(pipeline, "_min_quote_match", lambda: 0.93)
    repaired = pipeline.repair_item(item, sources)
    assert repaired.get("repaired") == "quote corrected to the source text"

    monkeypatch.setattr(pipeline, "_min_quote_match", lambda: 0.96)
    assert pipeline.repair_item(item, sources) == item


def test_workspace_config_has_no_verifier_override(monkeypatch):
    monkeypatch.setattr(
        workspaces,
        "get_settings",
        lambda: Settings(min_rerank=0.42),
    )
    config = workspaces.default_config()
    assert config["retrieval"]["minRerank"] == 0.42
    assert "safety" not in config


def test_semantic_gate_disabled_does_not_call_the_model(monkeypatch):
    class Backend:
        async def generate(self, prompt: str, max_new_tokens: int = 400) -> str:
            raise AssertionError("the model must not be called when the gate is off")

    monkeypatch.setattr(
        semantic_gate,
        "get_settings",
        lambda: SimpleNamespace(semantic_gate_enabled=False),
    )
    result = asyncio.run(semantic_gate.run_semantic_gate([], Backend()))
    assert result == {
        "enabled": False,
        "checked": 0,
        "rejected": 0,
        "total": 0,
        "skipped": 0,
    }


def test_inference_mode_on_prem_blocks_external_provider(monkeypatch):
    async def workspace_settings(db, workspace_id):
        return {}

    monkeypatch.setattr(analysis, "get_settings", lambda: Settings(inference_mode="on_prem"))
    monkeypatch.setattr(analysis.workspaces_repo, "get_settings", workspace_settings)
    with pytest.raises(AppError, match="on-prem"):
        asyncio.run(
            analysis.resolve_inference_choice(
                object(), workspace_id="ws", provider="external"
            )
        )


def _patch_extract(monkeypatch, *, redaction: bool, captured: dict) -> None:
    async def allow(*args, **kwargs):
        return None

    async def resolve(*args, **kwargs):
        return "colab", None

    async def extract(text, backend):
        captured["text"] = text
        return "snapshot"

    monkeypatch.setattr(analyze_api, "ensure_verified", lambda user: None)
    monkeypatch.setattr(analyze_api, "require_workspace_access", allow)
    monkeypatch.setattr(analyze_api.analysis_service, "resolve_inference_choice", resolve)
    monkeypatch.setattr(analyze_api, "get_inference_service", lambda: object())
    monkeypatch.setattr(
        analyze_api,
        "get_settings",
        lambda: SimpleNamespace(phi_redaction_enabled=redaction),
    )
    monkeypatch.setattr(analyze_api, "extract_case_snapshot", extract)


def test_phi_redaction_setting_is_consumed_by_case_extract(monkeypatch):
    captured: dict = {}
    _patch_extract(monkeypatch, redaction=True, captured=captured)
    request = Request(
        {"type": "http", "method": "POST", "path": "/", "headers": []}
    )
    asyncio.run(
        analyze_api.extract_case(
            request,
            "ws",
            CaseExtractIn(message="Email jane.doe@example.org about the dose."),
            {"_id": "u1"},
            object(),  # type: ignore[arg-type]
        )
    )
    assert "jane.doe@example.org" not in captured["text"]
    assert "[EMAIL]" in captured["text"]


def test_phi_redaction_disabled_passes_raw_text(monkeypatch):
    captured: dict = {}
    _patch_extract(monkeypatch, redaction=False, captured=captured)
    message = "Email jane.doe@example.org about the dose."
    request = Request(
        {"type": "http", "method": "POST", "path": "/", "headers": []}
    )
    asyncio.run(
        analyze_api.extract_case(
            request,
            "ws",
            CaseExtractIn(message=message),
            {"_id": "u1"},
            object(),  # type: ignore[arg-type]
        )
    )
    assert captured["text"] == message
