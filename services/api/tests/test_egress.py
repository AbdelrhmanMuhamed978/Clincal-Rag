"""Assistant kill-switches and one PHI-redacting outbound boundary."""
from __future__ import annotations

import ast
import asyncio
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.v1 import assistant as assistant_api
from app.core.config import Settings
from app.core.errors import install_error_handlers
from app.services import analysis, assistant, egress
from app.services.inference import InferenceService

PHI_TEXT = (
    "Jane Doe, email jane.doe@example.org, phone 555-123-4567, "
    "SSN 123-45-6789, MRN-448291."
)
RAW_IDENTIFIERS = (
    "jane.doe@example.org",
    "555-123-4567",
    "123-45-6789",
    "MRN-448291",
)
LABELS = ("[EMAIL]", "[PHONE]", "[SSN]", "[MRN]")


class _RecordingProvider:
    """Stands in for a real inference provider; records only what it receives."""

    def __init__(self) -> None:
        self.embed_batches: list[list[str]] = []
        self.rerank_calls: list[tuple[str, list[str]]] = []
        self.prompts: list[str] = []

    async def embed(
        self, texts: list[str], **kwargs: object
    ) -> list[list[float]]:
        self.embed_batches.append(list(texts))
        return [[0.0] * 4 for _ in texts]

    async def rerank(
        self, query: str, documents: list[str], **kwargs: object
    ) -> list[float]:
        self.rerank_calls.append((query, list(documents)))
        return [0.5] * len(documents)

    async def generate(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float = 0.0,
        **kwargs: object,
    ) -> str:
        self.prompts.append(prompt)
        return "ok"


def _wrapped_service() -> InferenceService:
    service = InferenceService.__new__(InferenceService)
    service.colab = _RecordingProvider()
    service.external = _RecordingProvider()
    service.groq = _RecordingProvider()
    return service


def _assert_redacted(text: str) -> None:
    for raw in RAW_IDENTIFIERS:
        assert raw not in text, f"raw identifier left the process: {raw}"
    for label in LABELS:
        assert label in text, f"missing redaction marker: {label}"


def test_assistant_and_web_search_are_off_by_default() -> None:
    settings = Settings()
    assert settings.assistant_enabled is False
    assert settings.assistant_web_search_enabled is False


def test_assistant_routes_return_a_clear_404_when_disabled(monkeypatch) -> None:
    monkeypatch.setattr(
        assistant_api,
        "get_settings",
        lambda: SimpleNamespace(assistant_enabled=False),
    )
    app = FastAPI()
    install_error_handlers(app)
    app.include_router(assistant_api.router)
    response = TestClient(app).get("/workspaces/ws/conversations")
    assert response.status_code == 404
    body = response.json()
    assert body["code"] == "assistant_disabled"
    assert "ASSISTANT_ENABLED" in body["detail"]


def test_web_search_tool_is_disabled_and_never_calls_out(monkeypatch) -> None:
    async def explode(*args: object, **kwargs: object) -> dict:
        raise AssertionError("outbound web search must not run while disabled")

    monkeypatch.setattr(assistant, "_web_search", explode)
    monkeypatch.setattr(
        assistant,
        "get_settings",
        lambda: SimpleNamespace(assistant_web_search_enabled=False),
    )
    result = asyncio.run(
        assistant._execute_tool(
            object(),  # type: ignore[arg-type]
            workspace_id="ws",
            conversation_id="c",
            user_id="u",
            retriever=object(),  # type: ignore[arg-type]
            tool="web_search",
            args={"query": PHI_TEXT},
        )
    )
    assert "disabled" in str(result["error"]).lower()


def test_inference_egress_redacts_embed_rerank_and_generate() -> None:
    service = _wrapped_service()

    asyncio.run(service.embed([PHI_TEXT]))
    _assert_redacted(service.colab.embed_batches[-1][0])

    asyncio.run(service.rerank(PHI_TEXT, [PHI_TEXT, "Unrelated guideline text."]))
    query, documents = service.colab.rerank_calls[-1]
    _assert_redacted(query)
    _assert_redacted(documents[0])
    assert documents[1] == "Unrelated guideline text."

    for provider in ("colab", "external", "groq"):
        asyncio.run(
            service.generate(provider=provider, prompt=PHI_TEXT, max_tokens=16)
        )
    for provider in (service.colab, service.external, service.groq):
        _assert_redacted(provider.prompts[-1])


def test_analyze_backend_redacts_before_egress() -> None:
    service = _wrapped_service()
    backend = analysis.AnalysisBackend(
        retriever=None,  # type: ignore[arg-type]
        inference=service,
        provider="colab",
        model="synthetic-model",
    )
    asyncio.run(backend.generate(PHI_TEXT, 16))
    _assert_redacted(service.colab.prompts[-1])


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._payload = payload
        self.text = ""

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


class _FakeClient:
    def __init__(self, calls: list[dict]) -> None:
        self._calls = calls

    async def __aenter__(self) -> _FakeClient:
        return self

    async def __aexit__(self, *args: object) -> bool:
        return False

    async def get(
        self,
        url: str,
        params: dict | None = None,
        headers: dict | None = None,
    ) -> _FakeResponse:
        self._calls.append({"url": url, "params": params, "headers": headers})
        return _FakeResponse(
            {
                "AbstractText": "Synthetic abstract.",
                "Heading": "Synthetic",
                "AbstractURL": "https://example.org/synthetic",
            }
        )


def test_assistant_web_search_redacts_the_query_before_egress(monkeypatch) -> None:
    calls: list[dict] = []
    monkeypatch.setattr(
        egress,
        "httpx",
        SimpleNamespace(AsyncClient=lambda *args, **kwargs: _FakeClient(calls)),
    )
    monkeypatch.setattr(
        assistant,
        "get_settings",
        lambda: SimpleNamespace(
            assistant_web_search_enabled=True,
            web_search_api_url="https://example.org/search",
        ),
    )
    result = asyncio.run(
        assistant._execute_tool(
            object(),  # type: ignore[arg-type]
            workspace_id="ws",
            conversation_id="c",
            user_id="u",
            retriever=object(),  # type: ignore[arg-type]
            tool="web_search",
            args={"query": PHI_TEXT},
        )
    )
    assert result.get("results")
    query = calls[0]["params"]["q"]
    _assert_redacted(query)


APP_ROOT = Path(__file__).resolve().parents[1] / "app"

# Every module allowed to open an HTTP connection, with the reason it is safe.
HTTP_ALLOWLIST = {
    "app/services/inference.py": (
        "provider transport; InferenceService redacts every embed/rerank/generate "
        "payload before dispatch"
    ),
    "app/services/egress.py": "the single outbound wrapper; it redacts query params",
    "app/rag/model_registry.py": (
        "model catalogue only; it sends API keys and model ids, never user text"
    ),
}


def test_no_http_client_outside_the_allowlist() -> None:
    offenders: list[str] = []
    for path in APP_ROOT.rglob("*.py"):
        relative = path.relative_to(APP_ROOT.parent).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            if any(
                module.split(".")[0] in {"httpx", "requests", "aiohttp"}
                for module in modules
            ) and relative not in HTTP_ALLOWLIST:
                offenders.append(relative)
                break
    assert not offenders, (
        "direct HTTP clients are only allowed in the outbound wrapper: "
        + ", ".join(sorted(set(offenders)))
    )
    assert all(reason.strip() for reason in HTTP_ALLOWLIST.values())


def test_provider_content_methods_are_not_called_directly() -> None:
    """Only InferenceService may call a provider's embed/rerank/generate."""
    offenders: list[str] = []
    for path in APP_ROOT.rglob("*.py"):
        relative = path.relative_to(APP_ROOT.parent).as_posix()
        if relative == "app/services/inference.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not isinstance(func, ast.Attribute) or func.attr not in {
                "embed",
                "rerank",
                "generate",
            }:
                continue
            receiver = func.value
            if isinstance(receiver, ast.Attribute) and receiver.attr in {
                "colab",
                "external",
                "groq",
            }:
                offenders.append(f"{relative}:{node.lineno}")
    assert not offenders, (
        "provider content calls bypass the redacting InferenceService: "
        + ", ".join(offenders)
    )
