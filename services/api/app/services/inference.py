"""Inference provider abstraction: Colab (default) and external LLM (optional).

Colab owns generation, embeddings and reranking.  The external provider is a
generation-only OpenAI-compatible client.  Retrieval always uses the Colab
embedding/reranker so that one vector index and one dimension are maintained.
"""
from __future__ import annotations

import asyncio
import math
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from typing import Any, Protocol

import httpx

from app.core.config import get_settings
from app.core.errors import AppError, ServiceUnavailable
from app.core.logging import get_logger
from app.rag.embedder_profiles import get_embedder_profile, get_reranker_profile
from app.repositories import workspaces as workspaces_repo
from app.services import egress

log = get_logger(__name__)


class InferenceError(AppError):
    status_code = 502
    code = "inference_error"


class DryRunBlocked(RuntimeError):
    """Raised when any LLM generation is attempted inside a dry-run scope."""


_DRY_RUN: ContextVar[dict[str, Any] | None] = ContextVar("llm_dry_run", default=None)


@contextmanager
def dry_run_scope() -> Iterator[dict[str, Any]]:
    """Block every LLM generation and count local embed/rerank calls.

    The dev LLM inspector runs inside this scope so a preview can never reach
    an LLM provider even if a shared helper unexpectedly tries to generate.
    """
    state: dict[str, Any] = {
        "llm_calls_attempted": 0,
        "embed_calls": 0,
        "rerank_calls": 0,
        "blocked": [],
    }
    token = _DRY_RUN.set(state)
    try:
        yield state
    finally:
        _DRY_RUN.reset(token)


def dry_run_active() -> bool:
    return _DRY_RUN.get() is not None


def build_external_payload(
    *,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    reasoning_effort: str | None,
    disable_thinking: bool,
    max_tokens_cap: int,
) -> dict[str, Any]:
    """OpenAI-compatible chat-completions payload shared by real calls and previews."""
    requested = max(1, int(max_tokens))
    # Use the caller's budget (clamped by the global cap). Do not inflate small
    # requests: providers with low output-tokens-per-minute limits (e.g. Groq
    # qwen3.8-27b: 1000 OTPM) reject a 4096-token request with HTTP 429.
    effective_max = min(int(max_tokens_cap), requested)
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": effective_max,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload


def preview_outbound_call(
    provider: str,
    prompt: str,
    *,
    max_tokens: int,
    temperature: float = 0.0,
    model: str | None = None,
    reasoning_effort: str | None = None,
    phase: str = "",
) -> dict[str, Any]:
    """Build the exact outbound HTTP request preview with zero network calls.

    Mirrors ``InferenceService.generate`` (PHI redaction) and the provider
    payload builders so the dev inspector shows precisely what would be sent.
    """
    settings = get_settings()
    redacted = egress.redact_text(prompt)
    notes: list[str] = []
    if provider in {"external", "groq"}:
        if provider == "groq":
            base_url = settings.groq_base_url.rstrip("/")
            api_key = settings.groq_api_key
            cap = settings.groq_max_tokens
            label = "Groq"
            session_header = False
            session = ""
        else:
            base_url = settings.external_llm_base_url.rstrip("/")
            api_key = settings.external_llm_api_key
            cap = settings.external_llm_max_tokens
            label = "External LLM"
            session_header = True
            session = settings.external_llm_session or "<per-provider uuid>"
        selected_model = model or ""
        if not api_key or not base_url:
            notes.append(
                f"{label} is not configured on the server "
                f"({'GROQ_API_KEY' if provider == 'groq' else 'EXTERNAL_LLM_API_KEY'} missing)."
            )
        if not selected_model:
            notes.append(
                "No model selected for this provider; payload model is empty until a model is chosen in Settings."
            )
        payload = build_external_payload(
            model=selected_model,
            prompt=redacted,
            max_tokens=max_tokens,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            disable_thinking=bool(settings.external_llm_disable_thinking),
            max_tokens_cap=cap,
        )
        endpoint = f"{base_url}/chat/completions"
        headers = {
            "Authorization": "Bearer ***",
            "Content-Type": "application/json",
        }
        if session_header:
            headers["x-opencode-session"] = session
        if settings.external_llm_disable_thinking:
            notes.append(
                "EXTERNAL_LLM_DISABLE_THINKING=true -> chat_template_kwargs.enable_thinking=false included; "
                "auto-retries without it on HTTP 400."
            )
        if reasoning_effort:
            notes.append(
                "reasoning_effort included; auto-retries without it on HTTP 400 if unsupported."
            )
        notes.append(
            "Retry policy on HTTP 429/500/502/503/504: up to 2 retries (1s sleep) before failing."
        )
    else:
        base_url = settings.colab_base_url.rstrip("/")
        selected_model = settings.colab_llm_model
        payload = {
            "prompt": redacted,
            "max_new_tokens": int(max_tokens),
            "temperature": temperature,
            "repetition_penalty": 1.0,
        }
        endpoint = f"{base_url}/generate"
        headers = {
            "X-Inference-Token": "***",
            "Content-Type": "application/json",
        }
        notes.append(
            "Colab/local inference server /generate is only available when that server runs with USE_VLLM=true."
        )
    return {
        "phase": phase,
        "provider": provider,
        "model": selected_model or None,
        "endpoint": endpoint,
        "method": "POST",
        "headers": headers,
        "payload": payload,
        "prompt_raw": prompt,
        "prompt_redacted": redacted,
        "redaction_changed": redacted != prompt,
        "notes": notes,
    }


class ModelProvider(Protocol):
    async def generate(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float = 0.0,
        meta: dict[str, Any] | None = None,
    ) -> str: ...

    async def embed(self, texts: list[str]) -> list[list[float]]: ...

    async def rerank(self, query: str, documents: list[str]) -> list[float]: ...

    async def health(self) -> dict[str, Any]: ...


class ColabProvider:
    def __init__(self) -> None:
        settings = get_settings()
        self.base_url = settings.colab_base_url.rstrip("/")
        self.token = settings.colab_token
        self.timeout = settings.colab_timeout_seconds
        self.embedding_model = get_embedder_profile(
            getattr(settings, "embedding_profile", None)
        ).query_model
        self.reranker_model = get_reranker_profile(
            getattr(settings, "reranker_profile", None)
        ).model
        self.default_model = settings.colab_llm_model
        self.default_context_window = settings.colab_context_window
        self.default_max_output = settings.colab_max_output
        self._health_at = 0.0
        self._health_data: dict[str, Any] | None = None

    def _headers(self) -> dict[str, str]:
        return {"X-Inference-Token": self.token, "Content-Type": "application/json"}

    async def _request(self, method: str, path: str, payload: dict[str, Any] | None = None, timeout: float | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                async with httpx.AsyncClient(timeout=timeout or self.timeout, verify=False) as client:
                    response = await client.request(
                        method, url, headers=self._headers(), json=payload
                    )
                    if response.status_code >= 400:
                        if response.status_code == 404 and path == "/rerank":
                            raise InferenceError(
                                "The inference server does not expose POST /rerank. "
                                "Deploy services/inference/server.py; the older "
                                "colab_server build cannot serve reranking."
                            )
                        error = InferenceError(
                            f"Colab inference returned HTTP {response.status_code}: {response.text[:300]}"
                        )
                        # A tunnel error page (Cloudflare 5xx) is often transient.
                        if response.status_code >= 500 and attempt == 0:
                            last_error = error
                            continue
                        raise error
                    return response.json()
            except InferenceError:
                raise
            except Exception as exc:  # network/timeout
                last_error = exc
                if attempt == 0:
                    continue
        raise InferenceError(f"Colab inference is unavailable: {last_error}")

    async def health(self, *, max_age: float = 20.0) -> dict[str, Any]:
        now = time.monotonic()
        if self._health_data is not None and now - self._health_at < max_age:
            return self._health_data
        try:
            data = await self._request("GET", "/health", timeout=5.0)
            context_window = int(
                data.get("max_model_len")
                or data.get("context_window")
                or self.default_context_window
            )
            result = {
                "configured": True,
                "ok": True,
                "model": data.get("llm_model") or data.get("model"),
                "detail": data.get("device"),
                "device": data.get("device"),
                "contextWindow": context_window,
                "maxOutput": int(
                    data.get("max_new_tokens") or self.default_max_output
                ),
                "embeddingModel": data.get("embedding_model"),
                "rerankerModel": data.get("reranker_model"),
                "embedders": data.get("embedders") or {},
                "rerankers": data.get("rerankers") or {},
                "activeProfiles": data.get("active") or {},
                "peakVramMb": data.get("peak_vram_mb"),
                "maxLoadedModels": data.get("max_loaded_models"),
                "loaded": data.get("loaded") or {},
            }
        except Exception as exc:
            result = {
                "configured": bool(self.base_url),
                "ok": False,
                "model": None,
                "detail": str(exc),
                "contextWindow": self.default_context_window,
                "maxOutput": self.default_max_output,
            }
        self._health_data = result
        self._health_at = now
        return result

    def invalidate_health(self) -> None:
        self._health_data = None
        self._health_at = 0.0

    async def embed(
        self,
        texts: list[str],
        *,
        mode: str = "document",
        embedder_id: str | None = None,
    ) -> list[list[float]]:
        payload: dict[str, Any] = {"texts": texts, "mode": mode}
        if embedder_id:
            payload["embedder_id"] = embedder_id
        data = await self._request("POST", "/embed", payload)
        vectors = data.get("vectors") or []
        if len(vectors) != len(texts):
            raise InferenceError("Embedding response count does not match input count")
        profile = get_embedder_profile(
            embedder_id or getattr(get_settings(), "embedding_profile", None)
        )
        dim = profile.dimension
        if data.get("embedder_id") and data["embedder_id"] != profile.id:
            raise InferenceError(
                f"Embedding profile mismatch: requested {profile.id}, "
                f"server used {data['embedder_id']}"
            )
        if data.get("dim") is not None and int(data["dim"]) != dim:
            raise InferenceError(
                f"Embedding dimension mismatch: expected {dim}, got {data['dim']}"
            )
        for vector in vectors:
            if len(vector) != dim:
                raise InferenceError(
                    f"Embedding dimension mismatch: expected {dim}, got {len(vector)}"
                )
        return vectors

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        reranker_id: str | None = None,
    ) -> list[float]:
        if not documents:
            return []
        scores: list[float] = []
        server_activated = False
        # The inference server accepts at most 64 documents per request.
        for start in range(0, len(documents), 64):
            batch = documents[start : start + 64]
            payload: dict[str, Any] = {"query": query, "documents": batch}
            if reranker_id:
                payload["reranker_id"] = reranker_id
            data = await self._request("POST", "/rerank", payload)
            if "score_activation" in data:
                server_activated = True
            batch_scores = [float(s) for s in data.get("scores", [])]
            if len(batch_scores) != len(batch):
                raise InferenceError("Rerank response count does not match document count")
            scores.extend(batch_scores)
        # Legacy servers returned raw logits without naming the activation.
        if (
            not server_activated
            and scores
            and (min(scores) < 0 or max(scores) > 1)
        ):
            scores = [1 / (1 + math.exp(-s)) for s in scores]
        return scores

    async def generate(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float = 0.0,
        meta: dict[str, Any] | None = None,
    ) -> str:
        data = await self._request(
            "POST",
            "/generate",
            {
                "prompt": prompt,
                "max_new_tokens": max_tokens,
                "temperature": temperature,
                "repetition_penalty": 1.0,
            },
        )
        text = (data.get("text") or "").strip()
        usage = data.get("usage") or {}
        prompt_tokens = int(
            usage.get("prompt_tokens") or max(1, len(prompt) // 4)
        )
        completion_tokens = int(
            usage.get("completion_tokens") or max(1, len(text) // 4)
        )
        if meta is not None:
            meta.update(
                {
                    "provider": "colab",
                    "model": data.get("model") or self.default_model,
                    "finish_reason": None,
                    "reasoning_tokens": None,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                    "usage_source": usage.get("source") or "estimated",
                    "max_tokens": max_tokens,
                    "content_chars": len(text),
                    "empty": not text,
                    "billing": "self_hosted",
                }
            )
        if not text:
            raise InferenceError("Colab inference returned an empty generation")
        return text


class ExternalLLMProvider:
    """OpenAI-compatible chat-completions client.

    Used for the generic ``external`` provider and, with the defaults in
    ``GroqProvider``, for Groq.  Subclasses only change endpoints and labels.
    """

    provider_name = "external"
    sends_session_header = True

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        default_model: str | None = None,
        timeout: float | None = None,
        max_tokens: int | None = None,
        session: str | None = None,
        provider_name: str | None = None,
        label: str = "External LLM",
        missing_key_hint: str = "External LLM is not configured. Set EXTERNAL_LLM_API_KEY.",
    ) -> None:
        settings = get_settings()
        self.base_url = (base_url or settings.external_llm_base_url).rstrip("/")
        self.api_key = api_key if api_key is not None else settings.external_llm_api_key
        # No hardcoded fallback model: the workspace selection is passed in.
        self.default_model = default_model or ""
        self.timeout = timeout or settings.external_llm_timeout_seconds
        self.max_tokens = max_tokens or settings.external_llm_max_tokens
        self.missing_key_hint = missing_key_hint
        self.label = label
        if provider_name:
            self.provider_name = provider_name
        # OpenCode Zen routes requests by session; keep one stable session per
        # provider instance so repeated calls are not treated as separate chats.
        self.session = (
            session if session is not None else settings.external_llm_session
        ) or str(uuid.uuid4())

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.base_url)

    async def health(self) -> dict[str, Any]:
        return {
            "configured": self.configured,
            "ok": self.configured,
            "model": self.default_model or None,
            "detail": None if self.configured else self.missing_key_hint,
        }

    async def generate(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float = 0.0,
        model: str | None = None,
        meta: dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
    ) -> str:
        if not self.configured:
            raise ServiceUnavailable(self.missing_key_hint)
        selected_model = model or self.default_model
        if not selected_model:
            raise InferenceError(
                f"No model selected for {self.label}. Discover models from the provider's "
                "/v1/models endpoint and select one in Settings."
            )
        # The external model can use a very large context, but output tokens are
        # the latency/cost driver. Keep a generous per-call ceiling so a
        # reasoning model cannot spend the full global cap on every step.
        payload = build_external_payload(
            model=selected_model,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            disable_thinking=bool(get_settings().external_llm_disable_thinking),
            max_tokens_cap=self.max_tokens,
        )
        effective_max = int(payload["max_tokens"])
        if meta is not None:
            meta.update(
                {
                    "provider": self.provider_name,
                    "model": selected_model,
                    "max_tokens": effective_max,
                    "reasoning_effort": reasoning_effort,
                }
            )
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self.sends_session_header:
            headers["x-opencode-session"] = self.session
        last_error: Exception | None = None
        for attempt in range(4):
            try:
                async with httpx.AsyncClient(timeout=self.timeout, verify=False) as client:
                    response = await client.post(url, headers=headers, json=payload)
                    if response.status_code >= 400:
                        # Not every OpenAI-compatible server accepts vLLM-style
                        # chat_template_kwargs; retry once without it on HTTP 400.
                        if (
                            response.status_code == 400
                            and "chat_template_kwargs" in payload
                        ):
                            log.warning(
                                "external_llm_chat_template_kwargs_fallback",
                                status=response.status_code,
                            )
                            payload.pop("chat_template_kwargs", None)
                            if meta is not None:
                                meta["chat_template_kwargs_fallback"] = True
                            continue
                        if (
                            response.status_code == 400
                            and payload.get("reasoning_effort")
                        ):
                            log.warning(
                                "external_llm_reasoning_fallback",
                                requested=payload.get("reasoning_effort"),
                                status=response.status_code,
                            )
                            payload.pop("reasoning_effort", None)
                            if meta is not None:
                                meta["reasoning_fallback"] = True
                            continue
                        if (
                            response.status_code in {429, 500, 502, 503, 504}
                            and attempt < 2
                        ):
                            last_error = InferenceError(
                                f"{self.label} returned HTTP {response.status_code}"
                            )
                            await asyncio.sleep(1.0)
                            continue
                        raise InferenceError(
                            f"{self.label} returned HTTP {response.status_code}: {response.text[:300]}"
                        )
                    data = response.json()
                    choices = data.get("choices") or []
                    if not choices:
                        raise InferenceError(f"{self.label} returned no choices")
                    choice = choices[0]
                    message = choice.get("message") or {}
                    content = (message.get("content") or "").strip()
                    usage = data.get("usage") or {}
                    details = usage.get("completion_tokens_details") or {}
                    prompt_details = usage.get("prompt_tokens_details") or {}
                    finish_reason = choice.get("finish_reason")
                    reasoning_tokens = details.get("reasoning_tokens")
                    if meta is not None:
                        meta.update(
                            {
                                "finish_reason": finish_reason,
                                "reasoning_tokens": reasoning_tokens,
                                "completion_tokens": usage.get("completion_tokens"),
                                "prompt_tokens": usage.get("prompt_tokens"),
                                "cached_tokens": prompt_details.get("cached_tokens"),
                                "total_tokens": usage.get("total_tokens"),
                                "content_chars": len(content),
                                "empty": not content,
                            }
                        )
                    if not content:
                        log.warning(
                            "external_llm_empty_content",
                            model=selected_model,
                            finish_reason=finish_reason,
                            reasoning_tokens=reasoning_tokens,
                            max_tokens=effective_max,
                        )
                        if finish_reason == "length" and attempt == 0:
                            effective_max = min(self.max_tokens, effective_max * 2)
                            payload["max_tokens"] = effective_max
                            if meta is not None:
                                meta["retried_with_max_tokens"] = effective_max
                            continue
                        raise InferenceError(
                            f"{self.label} returned empty content "
                            f"(finish_reason={finish_reason}, "
                            f"reasoning_tokens={reasoning_tokens}, "
                            f"max_tokens={effective_max})"
                        )
                    if finish_reason == "length":
                        log.warning(
                            "external_llm_length",
                            model=selected_model,
                            reasoning_tokens=reasoning_tokens,
                            content_chars=len(content),
                            max_tokens=effective_max,
                        )
                    return content
            except InferenceError:
                raise
            except Exception as exc:
                last_error = exc
                if attempt < 2:
                    continue
                raise InferenceError(
                    f"{self.label} is unavailable: {exc!r}"
                ) from exc
        raise InferenceError(f"{self.label} is unavailable: {last_error!r}")

    async def embed(self, texts: list[str]) -> list[list[float]]:
        raise ServiceUnavailable(
            "The external provider is generation-only; embeddings use Colab."
        )

    async def rerank(self, query: str, documents: list[str]) -> list[float]:
        raise ServiceUnavailable(
            "The external provider is generation-only; reranking uses Colab."
        )


class GroqProvider(ExternalLLMProvider):
    """Groq's OpenAI-compatible chat-completions endpoint."""

    provider_name = "groq"
    sends_session_header = False

    def __init__(self) -> None:
        settings = get_settings()
        super().__init__(
            base_url=settings.groq_base_url,
            api_key=settings.groq_api_key,
            default_model="",
            timeout=settings.groq_timeout_seconds,
            max_tokens=settings.groq_max_tokens,
            session="",
            provider_name="groq",
            label="Groq",
            missing_key_hint="Groq is not configured. Set GROQ_API_KEY.",
        )


class InferenceService:
    def __init__(self) -> None:
        self.colab = ColabProvider()
        self.external = ExternalLLMProvider()
        self.groq = GroqProvider()

    @property
    def embedding_model(self) -> str:
        return self.colab.embedding_model

    async def context_window(self, provider: str = "colab") -> int:
        if provider == "colab":
            health = await self.colab.health()
            return int(health.get("contextWindow") or self.colab.default_context_window)
        return 128000

    async def health(self) -> dict[str, Any]:
        return {
            "colab": await self.colab.health(),
            "external": await self.external.health(),
            "groq": await self.groq.health(),
        }

    async def embed(
        self,
        texts: list[str],
        *,
        mode: str = "document",
        embedder_id: str | None = None,
    ) -> list[list[float]]:
        dry = _DRY_RUN.get()
        if dry is not None:
            dry["embed_calls"] += 1
        return await self.colab.embed(
            egress.redact_texts(texts), mode=mode, embedder_id=embedder_id
        )

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        reranker_id: str | None = None,
    ) -> list[float]:
        dry = _DRY_RUN.get()
        if dry is not None:
            dry["rerank_calls"] += 1
        return await self.colab.rerank(
            egress.redact_text(query),
            egress.redact_texts(documents),
            reranker_id=reranker_id,
        )

    def auxiliary_provider(self, preferred: str | None = None) -> str:
        """Provider for ingestion/auxiliary generation (profiling, chunk QA).

        Colab is a first-class generator: anything the external model can do
        must still work when only Colab is configured.  A workspace that
        explicitly selected Colab keeps Colab even if an external key exists.
        """
        settings = get_settings()
        choice = (
            preferred
            if preferred in {"colab", "external", "groq"}
            else settings.llm_provider
        )
        if settings.inference_mode == "on_prem":
            return "colab"
        if choice == "external" and self.external.configured:
            return "external"
        if choice == "groq" and self.groq.configured:
            return "groq"
        return "colab"

    async def generate(
        self,
        *,
        provider: str,
        prompt: str,
        max_tokens: int,
        temperature: float = 0.0,
        model: str | None = None,
        meta: dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
    ) -> str:
        prompt = egress.redact_text(prompt)
        dry = _DRY_RUN.get()
        if dry is not None:
            dry["llm_calls_attempted"] += 1
            dry["blocked"].append(
                {"provider": provider, "model": model, "prompt_chars": len(prompt)}
            )
            raise DryRunBlocked(
                "LLM generation is blocked in dev dry-run mode (no LLM calls allowed)."
            )
        if provider == "external":
            if get_settings().inference_mode == "on_prem":
                raise ServiceUnavailable(
                    "External inference is disabled in on-prem-only mode (INFERENCE_MODE=on_prem)."
                )
            return await self.external.generate(
                prompt,
                max_tokens,
                temperature=temperature,
                model=model,
                meta=meta,
                reasoning_effort=reasoning_effort,
            )
        if provider == "groq":
            if get_settings().inference_mode == "on_prem":
                raise ServiceUnavailable(
                    "Groq inference is disabled in on-prem-only mode (INFERENCE_MODE=on_prem)."
                )
            return await self.groq.generate(
                prompt,
                max_tokens,
                temperature=temperature,
                model=model,
                meta=meta,
                reasoning_effort=reasoning_effort,
            )
        return await self.colab.generate(
            prompt,
            max_tokens,
            temperature=temperature,
            meta=meta,
        )


@lru_cache(maxsize=1)
def get_inference_service() -> InferenceService:
    return InferenceService()


async def resolve_aux_provider(
    db: Any, workspace_id: str, inference: InferenceService
) -> tuple[str, str | None]:
    """Resolve the workspace's preferred provider for auxiliary generation."""
    try:
        prefs = await workspaces_repo.get_settings(db, workspace_id)
    except Exception:
        prefs = {}
    llm = (prefs or {}).get("llm") or {}
    provider = inference.auxiliary_provider(llm.get("provider"))
    if provider in {"external", "groq"}:
        # Persisted per-workspace selection only; no hardcoded fallback model.
        model = llm.get("model") or None
    else:
        model = None
    return provider, model
