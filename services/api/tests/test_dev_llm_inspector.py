"""Dev-only LLM prompt inspector: gating, dry-run guard, and dry-run endpoints.

The inspector must (1) stay hidden unless explicitly enabled in a non-production
environment and (2) never dispatch an LLM request from any preview endpoint.
"""
from __future__ import annotations

import io
import json
from typing import Any

import pymupdf
import pytest
from fastapi import UploadFile

from app.api.v1 import dev_llm_inspector as inspector
from app.core.config import Settings
from app.core.errors import NotFound
from app.services import inference as inference_module
from app.services.inference import (
    DryRunBlocked,
    InferenceService,
    dry_run_scope,
    preview_outbound_call,
)
from tests.test_job_cancel import _MemCollection

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _matches(doc: dict[str, Any], filt: dict[str, Any]) -> bool:
    for key, expected in filt.items():
        actual = doc.get(key)
        if isinstance(expected, dict):
            for op, value in expected.items():
                if op == "$in" and actual not in value:
                    return False
                if op == "$nin" and actual in value:
                    return False
                if op == "$ne" and actual == value:
                    return False
                if op == "$exists" and (key in doc) != bool(value):
                    return False
                if op == "$lt" and (actual is None or not actual < value):
                    return False
                if op == "$gt" and (actual is None or not actual > value):
                    return False
        elif actual != expected:
            return False
    return True


class _Coll(_MemCollection):
    """In-memory collection supporting the operators the inspector queries use."""

    def _filtered(self, filt: dict[str, Any]) -> list[dict[str, Any]]:
        return [doc for doc in self.docs if _matches(doc, filt)]


class _DB:
    def __init__(self, **collections: list[dict[str, Any]]) -> None:
        self._collections = {name: _Coll(docs) for name, docs in collections.items()}

    def __getattr__(self, name: str) -> _Coll:
        if name.startswith("_"):
            raise AttributeError(name)
        return self._collections.setdefault(name, _Coll())

    def docs(self, name: str) -> list[dict[str, Any]]:
        return self._collections[name].docs


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "env": "dev",
        "dev_llm_inspector_enabled": True,
        "llm_provider": "external",
        "external_llm_base_url": "https://llm.example/v1",
        "external_llm_api_key": "sk-test-secret",
        "external_llm_model": "openai/gpt-oss-120b",
        "external_llm_disable_thinking": False,
        "inference_mode": "hybrid",
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)


USER = {"_id": "u-1", "email": "dev@example.com", "emailVerified": True}


def _db(**extra: list[dict[str, Any]]) -> _DB:
    base: dict[str, list[dict[str, Any]]] = {
        "workspaces": [{"_id": "ws-1", "name": "Dev workspace"}],
        "memberships": [{"workspaceId": "ws-1", "userId": "u-1", "role": "owner"}],
        "workspace_settings": [
            {
                "workspaceId": "ws-1",
                "llm": {"provider": "external", "model": "openai/gpt-oss-120b"},
            }
        ],
        "glossaries": [],
        "rules": [],
        "configs": [],
        "documents": [],
        "chunks": [],
        "conversations": [],
        "messages": [],
        "conversation_memory": [],
    }
    base.update(extra)
    return _DB(**base)


CHUNK_TEXT = (
    "Norepinephrine is recommended as the first-line vasopressor in septic shock "
    "to maintain a mean arterial pressure of at least 65 mmHg."
)

CHUNK = {
    "chunk_id": "c-1",
    "document_id": "doc-1",
    "workspace_id": "ws-1",
    "society": "ESC",
    "year": 2021,
    "section": "Initial management",
    "page": 12,
    "strength": "Class I",
    "status": "accepted",
    "index_status": "indexed",
    "table": False,
    "bbox": [],
    "unit_type": "rec",
    "parent_text": "",
    "rerank_score": 0.92,
    "text": CHUNK_TEXT,
}


class _FakeRetriever:
    """Deterministic retrieval result; records calls but performs no network I/O."""

    calls: list[str] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    async def retrieve(self, query: str, min_score: float | None = None) -> dict[str, Any]:
        type(self).calls.append(query)
        return {
            "context": CHUNK_TEXT,
            "chunks": [dict(CHUNK)],
            "gateZone": "pass",
            "gate": {"score": 0.92, "pass_threshold": 0.8, "hard_reject_threshold": 0.15},
            "trace": {"candidates": 12, "kept": 1},
        }


@pytest.fixture
def fake_env(monkeypatch: pytest.MonkeyPatch) -> Settings:
    settings = _settings()
    monkeypatch.setattr(inference_module, "get_settings", lambda: settings)
    monkeypatch.setattr(inspector, "AtlasRetriever", _FakeRetriever)

    async def _no_llm(self: InferenceService, **kwargs: Any) -> str:
        raise AssertionError("LLM generation must never run inside the inspector")

    monkeypatch.setattr(InferenceService, "generate", _no_llm)
    _FakeRetriever.calls = []
    return settings


# ---------------------------------------------------------------------------
# Gating
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_require_dev_inspector_hidden_when_disabled() -> None:
    with pytest.raises(NotFound):
        await inspector._require_dev_inspector(
            _settings(dev_llm_inspector_enabled=False)
        )


@pytest.mark.asyncio
async def test_require_dev_inspector_hidden_in_production() -> None:
    with pytest.raises(NotFound):
        await inspector._require_dev_inspector(
            _settings(env="production", dev_llm_inspector_enabled=True)
        )


@pytest.mark.asyncio
async def test_require_dev_inspector_enabled_in_dev() -> None:
    settings = await inspector._require_dev_inspector(_settings())
    assert settings.dev_llm_inspector_enabled is True


# ---------------------------------------------------------------------------
# Dry-run guard and outbound preview
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dry_run_scope_blocks_llm_and_counts_local_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = InferenceService()
    provider_called: list[str] = []

    async def _boom(*args: Any, **kwargs: Any) -> str:
        provider_called.append("generate")
        raise AssertionError("provider must not be called in dry-run")

    async def _embed(texts: list[str], **kwargs: Any) -> list[list[float]]:
        return [[0.1, 0.2] for _ in texts]

    async def _rerank(query: str, documents: list[str], **kwargs: Any) -> list[float]:
        return [0.5 for _ in documents]

    monkeypatch.setattr(service.external, "generate", _boom)
    monkeypatch.setattr(service.groq, "generate", _boom)
    monkeypatch.setattr(service.colab, "generate", _boom)
    monkeypatch.setattr(service.colab, "embed", _embed)
    monkeypatch.setattr(service.colab, "rerank", _rerank)

    with dry_run_scope() as dry:
        with pytest.raises(DryRunBlocked):
            await service.generate(
                provider="external", prompt="hello", max_tokens=16, model="m"
            )
        vectors = await service.embed(["alpha"])
        scores = await service.rerank("q", ["alpha"])
        assert dry["llm_calls_attempted"] == 1
        assert dry["embed_calls"] == 1
        assert dry["rerank_calls"] == 1
    assert vectors and scores
    assert provider_called == []


def test_preview_outbound_external_payload_and_secret_masking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(
        external_llm_api_key="sk-very-secret-key",
        external_llm_base_url="https://api.example/v1",
        external_llm_session="sess-abc",
        external_llm_max_tokens=4096,
    )
    monkeypatch.setattr(inference_module, "get_settings", lambda: settings)
    preview = preview_outbound_call(
        "external",
        "Patient contact: jane@example.org",
        max_tokens=600,
        temperature=0.0,
        model="openai/gpt-oss-120b",
        reasoning_effort="low",
        phase="answer_draft",
    )
    assert preview["phase"] == "answer_draft"
    assert preview["endpoint"] == "https://api.example/v1/chat/completions"
    assert preview["headers"]["Authorization"] == "Bearer ***"
    assert preview["headers"]["x-opencode-session"] == "sess-abc"
    assert "sk-very-secret-key" not in json.dumps(preview)
    payload = preview["payload"]
    assert payload["model"] == "openai/gpt-oss-120b"
    assert payload["reasoning_effort"] == "low"
    assert payload["messages"][0]["content"] == preview["prompt_redacted"]
    assert preview["redaction_changed"] is True
    assert "jane@example.org" not in payload["messages"][0]["content"]
    assert "chat_template_kwargs" not in payload


def test_preview_outbound_groq_and_colab_shapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(
        groq_api_key="gsk-secret-value",
        groq_base_url="https://api.groq.com/openai/v1",
        colab_base_url="http://127.0.0.1:8100",
        colab_llm_model="medgemma-2",
    )
    monkeypatch.setattr(inference_module, "get_settings", lambda: settings)
    groq = preview_outbound_call(
        "groq", "prompt", max_tokens=500, model="openai/gpt-oss-120b", phase="summary"
    )
    assert groq["endpoint"] == "https://api.groq.com/openai/v1/chat/completions"
    assert groq["headers"]["Authorization"] == "Bearer ***"
    assert "gsk-secret-value" not in json.dumps(groq)

    colab = preview_outbound_call("colab", "prompt", max_tokens=500, phase="chunk_qa")
    assert colab["endpoint"] == "http://127.0.0.1:8100/generate"
    assert colab["headers"]["X-Inference-Token"] == "***"
    assert colab["payload"]["max_new_tokens"] == 500
    assert colab["payload"]["prompt"] == colab["prompt_redacted"]


# ---------------------------------------------------------------------------
# Consultant dry-run
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_consultant_dry_run_builds_prompts_with_zero_llm_calls(
    fake_env: Settings,
) -> None:
    result = await inspector.consultant_dry_run(
        workspace_id="ws-1",
        body=inspector.ConsultantDryRunIn(
            message="Initial management of septic shock in adults",
            mode="question",
        ),
        user=USER,
        db=_db(),
        settings=fake_env,
    )
    assert result["llmCalls"] == 0
    assert result["networkCalls"]["llm"] == 0
    assert result["networkCalls"]["llm_attempts_blocked"] == 0
    phases = [step.get("phase") for step in result["steps"]]
    assert "query_plan" in phases
    assert "retrieval" in phases
    assert "answer_draft" in phases
    assert "post_draft" in phases
    assert result["problems"] and result["problems"][0]["gateZone"] == "pass"

    retrieval = next(s for s in result["steps"] if s.get("phase") == "retrieval")
    assert retrieval["chunks"] and retrieval["chunks"][0]["text"] == CHUNK_TEXT
    assert retrieval["gateZone"] == "pass"
    assert "[S1]" in retrieval["contextText"]

    answer = next(s for s in result["steps"] if s.get("phase") == "answer_draft")
    assert CHUNK_TEXT in answer["prompt"]
    assert answer["grayGuardApplied"] is False
    assert answer["outbound"]["phase"] == "answer_draft"

    post = next(s for s in result["steps"] if s.get("phase") == "post_draft")
    assert post["draftSource"] == "stub"
    assert post["verifiedItems"], "stub draft should verify against its verbatim source"
    post_phases = {p["phase"] for p in post["prompts"]}
    assert "summary" in post_phases
    assert "composer" in post_phases
    for item in post["prompts"]:
        assert item["outbound"]["phase"] == item["phase"]
    assert _FakeRetriever.calls, "retrieval should call the local retriever"


@pytest.mark.asyncio
async def test_consultant_dry_run_uses_mock_plan_and_mock_draft(
    fake_env: Settings,
) -> None:
    mock_plan = json.dumps(
        {
            "queries": ["septic shock vasopressor"],
            "facets": [{"name": "vasopressor", "query": "septic shock vasopressor"}],
        }
    )
    mock_draft = (
        "SOURCE: S1\n"
        "RECOMMENDATION: Norepinephrine is the first-line vasopressor.\n"
        "QUOTE: Norepinephrine is recommended as the first-line vasopressor in septic shock."
    )
    result = await inspector.consultant_dry_run(
        workspace_id="ws-1",
        body=inspector.ConsultantDryRunIn(
            message="Initial management of septic shock in adults",
            mode="question",
            mockPlan=mock_plan,
            mockDraft=mock_draft,
        ),
        user=USER,
        db=_db(),
        settings=fake_env,
    )
    assert result["planSource"] == "mock_plan"
    post = next(s for s in result["steps"] if s.get("phase") == "post_draft")
    assert post["draftSource"] == "mock"
    assert post["draftText"] == mock_draft
    assert post["verifiedItems"], "verbatim mock quote should pass verification"
    assert result["llmCalls"] == 0
    assert result["networkCalls"]["llm_attempts_blocked"] == 0


@pytest.mark.asyncio
async def test_consultant_dry_run_case_mode_includes_snapshot_prompt(
    fake_env: Settings,
) -> None:
    result = await inspector.consultant_dry_run(
        workspace_id="ws-1",
        body=inspector.ConsultantDryRunIn(
            message="72M with septic shock, MAP 55 mmHg, lactate 4.2 mmol/L.",
            mode="case",
        ),
        user=USER,
        db=_db(),
        settings=fake_env,
    )
    phases = [step.get("phase") for step in result["steps"]]
    assert "case_snapshot" in phases
    assert "case_plan" in phases
    assert result["llmCalls"] == 0
    snapshot_step = next(s for s in result["steps"] if s.get("phase") == "case_snapshot")
    assert snapshot_step["prompt"]
    assert snapshot_step["outbound"]["phase"] == "case_snapshot"


@pytest.mark.asyncio
async def test_consultant_dry_run_smalltalk_returns_without_retrieval(
    fake_env: Settings,
) -> None:
    result = await inspector.consultant_dry_run(
        workspace_id="ws-1",
        body=inspector.ConsultantDryRunIn(message="hello", mode="question"),
        user=USER,
        db=_db(),
        settings=fake_env,
    )
    assert result["steps"][0]["phase"] == "smalltalk"
    assert result["llmCalls"] == 0
    assert _FakeRetriever.calls == []


# ---------------------------------------------------------------------------
# Assistant dry-run
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_assistant_dry_run_builds_prompts_and_memory(
    fake_env: Settings,
) -> None:
    result = await inspector.assistant_dry_run(
        workspace_id="ws-1",
        body=inspector.AssistantDryRunIn(
            message="What is the dose of noradrenaline?",
            history=[
                {"role": "user", "content": "We are discussing septic shock management."},
                {"role": "assistant", "content": "Norepinephrine is first-line."},
            ],
            memoryFacts=["Patient is 72 years old", "MAP target 65 mmHg"],
        ),
        user=USER,
        db=_db(),
        settings=fake_env,
    )
    assert result["llmCalls"] == 0
    assert result["networkCalls"]["llm_attempts_blocked"] == 0
    assert result["toolPreview"] is None
    assert "Patient is 72 years old" in result["pinnedFacts"]
    assert "Patient is 72 years old" in result["memoryText"]
    phases = [step.get("phase") for step in result["steps"]]
    assert "retrieval" in phases
    assert "assistant_answer" in phases
    assert "assistant_general_fallback" in phases
    assert "compaction" in phases
    retrieval = next(s for s in result["steps"] if s.get("phase") == "retrieval")
    assert retrieval["chunks"][0]["text"] == CHUNK_TEXT
    answer = next(s for s in result["steps"] if s.get("phase") == "assistant_answer")
    assert CHUNK_TEXT in answer["prompt"]
    fallback = next(
        s for s in result["steps"] if s.get("phase") == "assistant_general_fallback"
    )
    assert "What is the dose of noradrenaline?" in fallback["prompt"]
    compaction = next(s for s in result["steps"] if s.get("phase") == "compaction")
    assert "Compaction not triggered" in compaction["title"]


@pytest.mark.asyncio
async def test_assistant_dry_run_previews_tools_without_executing(
    fake_env: Settings,
) -> None:
    result = await inspector.assistant_dry_run(
        workspace_id="ws-1",
        body=inspector.AssistantDryRunIn(
            message="archive 0123456789abcdef01234567 please"
        ),
        user=USER,
        db=_db(),
        settings=fake_env,
    )
    assert result["toolPreview"] is not None
    assert result["toolPreview"]["tool"] == "archive"
    assert result["toolPreview"]["executed"] is False
    tool_step = next(s for s in result["steps"] if s.get("phase") == "tool_routing")
    assert tool_step["executed"] is False
    assert result["llmCalls"] == 0


# ---------------------------------------------------------------------------
# Document-bound previews (chunk QA, semantic prompts, snapshot)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chunk_qa_prompt_returns_prompt_and_fallback_issues(
    fake_env: Settings,
) -> None:
    db = _db(
        documents=[
            {
                "_id": "doc-1",
                "workspaceId": "ws-1",
                "status": "review",
                "pageCount": 12,
                "chunkingPlan": {"maxTokens": 500},
            }
        ],
        chunks=[
            {
                "_id": "c1",
                "workspaceId": "ws-1",
                "documentId": "doc-1",
                "status": "accepted",
                "unitType": "rec",
                "chunkIndex": 1,
                "page": 3,
                "section": "Initial management",
                "text": CHUNK_TEXT,
            },
            {
                "_id": "c2",
                "workspaceId": "ws-1",
                "documentId": "doc-1",
                "status": "pending",
                "unitType": "rec",
                "chunkIndex": 2,
                "page": 4,
                "section": "Diagnosis",
                "text": "Measure serum lactate at presentation.",
            },
        ],
    )
    result = await inspector.chunk_qa_prompt(
        workspace_id="ws-1",
        document_id="doc-1",
        user=USER,
        db=db,
        settings=fake_env,
    )
    assert result["llmCalls"] == 0
    assert result["stats"]["total"] == 2
    assert len(result["sample"]) == 2
    assert CHUNK_TEXT in result["prompt"]
    assert result["outbound"]["phase"] == "chunk_qa"
    assert isinstance(result["deterministicFallbackIssues"], list)


@pytest.mark.asyncio
async def test_semantic_prompts_batches_eligible_chunks_only(
    fake_env: Settings,
) -> None:
    chunks = [
        {
            "_id": f"c{i}",
            "workspaceId": "ws-1",
            "documentId": "doc-1",
            "unitType": "rec",
            "evidenceEligible": True,
            "status": "accepted",
            "chunkIndex": i,
            "page": i,
            "section": "S",
            "text": f"Recommendation number {i} about vasopressors.",
        }
        for i in range(1, 4)
    ] + [
        {
            "_id": "p1",
            "workspaceId": "ws-1",
            "documentId": "doc-1",
            "unitType": "parent",
            "evidenceEligible": False,
            "status": "accepted",
            "chunkIndex": 10,
            "page": 1,
            "section": "S",
            "text": "Parent context unit",
        },
        {
            "_id": "n1",
            "workspaceId": "ws-1",
            "documentId": "doc-1",
            "unitType": "rec",
            "evidenceEligible": False,
            "status": "accepted",
            "chunkIndex": 11,
            "page": 1,
            "section": "Cover",
            "text": "Cover page text",
        },
        {
            "_id": "d1",
            "workspaceId": "ws-1",
            "documentId": "doc-1",
            "unitType": "rec",
            "evidenceEligible": True,
            "status": "accepted",
            "chunkIndex": 12,
            "page": 2,
            "section": "S",
            "text": "Already enriched recommendation.",
            "semanticStatus": "done",
        },
    ]
    db = _db(
        documents=[{"_id": "doc-1", "workspaceId": "ws-1", "status": "review"}],
        chunks=chunks,
    )
    result = await inspector.semantic_prompts(
        workspace_id="ws-1",
        document_id="doc-1",
        user=USER,
        db=db,
        settings=fake_env,
    )
    assert result["llmCalls"] == 0
    assert result["eligibleTargets"] == 3
    assert len(result["batches"]) == 1
    batch = result["batches"][0]
    assert batch["chunkIds"] == ["c1", "c2", "c3"]
    assert "c1" in batch["prompt"]
    assert batch["outbound"]["phase"] == "semantic_enrichment"


@pytest.mark.asyncio
async def test_snapshot_prompt_redacts_and_returns_deterministic_patient(
    fake_env: Settings,
) -> None:
    result = await inspector.snapshot_prompt(
        workspace_id="ws-1",
        body=inspector.SnapshotPromptIn(
            message="72M with septic shock, MAP 55, lactate 4.2, contact jane@example.org"
        ),
        user=USER,
        db=_db(),
        settings=fake_env,
    )
    assert result["llmCalls"] == 0
    assert result["redactionCounts"].get("EMAIL") == 1
    assert "jane@example.org" not in result["prompt"]
    assert "[EMAIL]" in result["prompt"]
    assert result["outbound"]["phase"] == "case_snapshot"
    assert isinstance(result["deterministicPatient"], dict)


# ---------------------------------------------------------------------------
# Profile preview (upload path saves to the dev DB, skips the LLM)
# ---------------------------------------------------------------------------


def _tiny_pdf() -> bytes:
    texts = [
        "Surviving Sepsis Campaign guideline. Initial resuscitation and management of "
        "septic shock in adults. Norepinephrine is recommended as the first-line "
        "vasopressor to maintain a mean arterial pressure of at least 65 mmHg. Serum "
        "lactate should be measured at presentation and remeasured within two to four "
        "hours.",
        "Antimicrobial therapy should be initiated within one hour of recognition of "
        "septic shock. Broad-spectrum coverage is recommended, with daily reassessment "
        "for de-escalation. Fluid resuscitation with balanced crystalloids is suggested "
        "for the first thirty milliliters per kilogram.",
        "Vasopressor therapy with norepinephrine is preferred over dopamine. Vasopressin "
        "may be added when norepinephrine requirements escalate. Hydrocortisone is "
        "suggested for patients with ongoing vasopressor requirement after adequate "
        "fluid resuscitation.",
    ]
    doc = pymupdf.open()
    for text in texts:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(72, 72, 520, 700), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.mark.asyncio
async def test_profile_preview_saves_document_and_chunks_without_llm(
    fake_env: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_bytes = _tiny_pdf()

    async def _fake_save_pdf(
        *, upload: UploadFile, workspace_id: str, document_id: str
    ) -> tuple[str, int, str]:
        await upload.read()
        return f"dev/{workspace_id}/{document_id}.pdf", len(pdf_bytes), "dev-preview.pdf"

    async def _fake_read_bytes(key: str) -> bytes:
        return pdf_bytes

    monkeypatch.setattr(inspector.files, "save_pdf", _fake_save_pdf)
    monkeypatch.setattr(inspector.files, "read_bytes", _fake_read_bytes)

    db = _db()
    upload = UploadFile(file=io.BytesIO(pdf_bytes), filename="dev-preview.pdf")
    result = await inspector.profile_preview(
        workspace_id="ws-1",
        file=upload,
        society="ESC",
        year=2021,
        guidelineStatus="final",
        documentType="guideline",
        user=USER,
        db=db,
        settings=fake_env,
    )
    assert result["llmCalls"] == 0
    assert result["pageCount"] == 3
    assert result["textPageCount"] == 3
    assert result["sampledPages"]
    assert result["prompt"]
    assert result["outbound"]["phase"] == "document_profile"
    assert result["documentStatus"] == "review"
    assert result["chunksStored"] and result["chunksStored"] > 0
    assert db.docs("documents"), "document must be persisted in the dev DB"
    saved = db.docs("documents")[0]
    assert saved["status"] == "review"
    assert saved["planSource"] == "fallback"
    assert db.docs("chunks"), "deterministic chunks must be persisted"
    assert db.docs("document_pages"), "pages must be persisted"
    assert db.docs("audit_events")[0]["action"] == "document.uploaded"
    assert db.docs("audit_events")[0]["details"]["source"] == "dev_llm_inspector"
