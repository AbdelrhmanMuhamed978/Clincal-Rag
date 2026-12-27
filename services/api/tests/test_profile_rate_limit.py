"""Document profiler retries transient Groq 429 TPM windows, not hard errors."""
from __future__ import annotations

import pytest

from app.services import document_profile
from app.services.inference import InferenceError

VALID_REPLY = (
    '{"title": "Test Guideline", "society": "ESC", "year": 2024, '
    '"documentScope": "adult heart failure", "excludePages": [], '
    '"gradeSystem": "COR/LOE", "layout": "single-column", "hasTables": false, '
    '"confidence": 0.9, "risks": []}'
)


def _patch_common(monkeypatch):
    async def fake_aux(*a, **k):
        return "external", "openai/gpt-oss-120b"

    sleeps: list[float] = []

    async def fake_sleep(seconds: float):
        sleeps.append(seconds)

    profile_calls = []

    async def fake_set_profile(_db, *, workspace_id, document_id, profile, plan, source):
        profile_calls.append(profile)

    monkeypatch.setattr(document_profile, "resolve_aux_provider", fake_aux)
    monkeypatch.setattr(document_profile, "_sleep", fake_sleep)
    monkeypatch.setattr(document_profile, "_sample_pages", lambda *a, **k: [{"page": 1, "text": "t"}])
    monkeypatch.setattr(document_profile.content, "set_document_profile", fake_set_profile)
    monkeypatch.setattr(
        document_profile,
        "_metadata",
        lambda *a, **k: {
            "title": "Test Guideline",
            "emptyPages": [],
            "toc": [],
            "pageCount": 1,
            "textPageCount": 1,
            "layout": "single-column",
            "hasTables": False,
        },
    )
    from types import SimpleNamespace
    return sleeps, profile_calls, SimpleNamespace(page_count=1, get_toc=lambda simple=True: [])


def test_profile_retries_429_honouring_retry_after_then_succeeds(monkeypatch):
    sleeps, profile_calls, pdf = _patch_common(monkeypatch)
    calls = 0

    class _FlakyInference:
        async def generate(self, **_kwargs):
            nonlocal calls
            calls += 1
            if calls <= 2:
                raise InferenceError(
                    "External LLM returned HTTP 429: Rate limit reached for model `openai/gpt-oss-120b` "
                    "on tokens per minute (TPM): Limit 8000, Used 3370, Requested 5584. "
                    "Please try again in 7.15s."
                )
            return VALID_REPLY

    result = __import__("asyncio").run(
        document_profile.profile_document(
            None, document={"_id": "d1", "workspaceId": "ws-1"}, pdf=pdf, pages=[], inference=_FlakyInference()
        )
    )
    assert result["planSource"] == "llm"
    assert result["planError"] is None
    assert calls == 3
    assert len(sleeps) == 2
    assert all(7.6 <= s <= 7.7 for s in sleeps)
    assert len(profile_calls) == 1


def test_profile_persistent_429_still_falls_back_without_raising(monkeypatch):
    sleeps, profile_calls, pdf = _patch_common(monkeypatch)
    calls = 0

    class _LimitedInference:
        async def generate(self, **_kwargs):
            nonlocal calls
            calls += 1
            raise InferenceError("External LLM returned HTTP 429: rate limit, try again in 2s")

    result = __import__("asyncio").run(
        document_profile.profile_document(
            None, document={"_id": "d1", "workspaceId": "ws-1"}, pdf=pdf, pages=[], inference=_LimitedInference()
        )
    )
    assert result["planSource"] == "fallback"
    assert calls == document_profile.MAX_RATE_LIMIT_RETRIES + 1
    assert len(sleeps) == document_profile.MAX_RATE_LIMIT_RETRIES


def test_profile_non_429_error_does_not_retry(monkeypatch):
    sleeps, _profile_calls, pdf = _patch_common(monkeypatch)
    calls = 0

    class _BadRequestInference:
        async def generate(self, **_kwargs):
            nonlocal calls
            calls += 1
            raise InferenceError("External LLM returned HTTP 400: invalid model")

    result = __import__("asyncio").run(
        document_profile.profile_document(
            None, document={"_id": "d1", "workspaceId": "ws-1"}, pdf=pdf, pages=[], inference=_BadRequestInference()
        )
    )
    assert result["planSource"] == "fallback"
    assert calls == 1
    assert sleeps == []
