import asyncio
from types import SimpleNamespace

from app.services import document_profile
from app.services.inference import InferenceError

PLAN = {
    "strategy": "section_aware",
    "maxTokens": 400,
    "minTokens": 80,
    "overlapTokens": 0,
    "preserveTables": True,
    "excludePages": [1],
    "detectHeadings": True,
    "notes": "Keep tables together.",
}


def _prior_profile():
    return {
        "documentId": "doc-1",
        "metadata": {"title": "", "suggested": {"society": "IDSA", "year": 2010}},
        "samplePages": [1],
        "plan": PLAN,
        "planSource": "llm",
        "planError": None,
        "model": "openai/gpt-oss-120b",
        "confidence": 0.92,
        "risks": [],
        "llmMeta": {},
    }


class _FailingInference:
    async def generate(self, **_kwargs):
        raise InferenceError("Colab inference is unavailable: connection refused")


def _document(with_prior: bool):
    document = {"_id": "doc-1", "workspaceId": "ws-1"}
    if with_prior:
        document["documentProfile"] = _prior_profile()
    return document


def _run(document, monkeypatch, stale_calls, profile_calls):
    async def fake_mark_stale(_db, *, workspace_id, document_id, error):
        stale_calls.append((workspace_id, document_id, error))

    async def fake_set_profile(
        _db, *, workspace_id, document_id, profile, plan, source
    ):
        profile_calls.append((workspace_id, document_id, source, plan))

    monkeypatch.setattr(document_profile.content, "mark_profile_stale", fake_mark_stale)
    monkeypatch.setattr(document_profile.content, "set_document_profile", fake_set_profile)
    monkeypatch.setattr(
        document_profile, "resolve_aux_provider", lambda *a, **k: _aux()
    )
    monkeypatch.setattr(document_profile, "_sample_pages", lambda *a, **k: [{"page": 1, "text": "x"}])
    monkeypatch.setattr(
        document_profile,
        "_metadata",
        lambda *a, **k: {
            "title": "",
            "emptyPages": [],
            "toc": [],
            "pageCount": 1,
            "textPageCount": 1,
            "layout": "single-column",
            "hasTables": False,
        },
    )
    pdf = SimpleNamespace(page_count=1, get_toc=lambda simple=True: [])
    return asyncio.run(
        document_profile.profile_document(
            None, document=document, pdf=pdf, pages=[], inference=_FailingInference()
        )
    )


async def _aux():
    return "groq", "openai/gpt-oss-120b"


def test_outage_keeps_previous_llm_plan(monkeypatch):
    stale_calls: list = []
    profile_calls: list = []
    result = _run(_document(with_prior=True), monkeypatch, stale_calls, profile_calls)

    assert result["planSource"] == "llm"
    assert result["plan"]["strategy"] == "section_aware"
    assert result["confidence"] == 0.92
    assert result["profileStale"] is True
    assert "unavailable" in result["profileError"]
    assert len(stale_calls) == 1
    assert stale_calls[0][:2] == ("ws-1", "doc-1")
    assert profile_calls == []


def test_outage_without_prior_llm_plan_writes_fallback(monkeypatch):
    stale_calls: list = []
    profile_calls: list = []
    result = _run(_document(with_prior=False), monkeypatch, stale_calls, profile_calls)

    assert result["planSource"] == "fallback"
    assert result["plan"]["chunkerStrategy"] == "structure_v3"
    assert result["plan"]["targetTokens"] == 220
    assert result["plan"]["maxTokens"] == 500
    assert result["plan"]["embeddingHeaderContent"] == "basic"
    assert result["plan"]["parentExpansion"] is False
    assert result["profileStale"] is False
    assert stale_calls == []
    assert len(profile_calls) == 1
    assert profile_calls[0][:2] == ("ws-1", "doc-1")