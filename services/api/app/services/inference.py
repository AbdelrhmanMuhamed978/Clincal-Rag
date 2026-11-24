"""Inference provider abstraction: Colab (default) and external LLM (optional).

Colab owns generation, embeddings and reranking.  The external provider is a
generation-only OpenAI-compatible client.  Retrieval always uses the Colab
embedding/reranker so that one vector index and one dimension are maintained.
"""
from __future__ import annotations

import math
import uuid
from functools import lru_cache
from typing import Any, Protocol

import httpx

from app.core.config import get_settings
from app.core.errors import AppError, ServiceUnavailable
from app.core.logging import get_logger

log = get_logger(__name__)


class InferenceError(AppError):
    status_code = 502
    code = "inference_error"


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
        self.embedding_model = settings.embedding_model

    def _headers(self) -> dict[str, str]:
        return {"X-Inference-Token": self.token, "Content-Type": "application/json"}

    async def _request(self, method: str, path: str, payload: dict[str, Any] | None = None, timeout: float | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                async with httpx.AsyncClient(timeout=timeout or self.timeout) as client:
                    response = await client.request(
                        method, url, headers=self._headers(), json=payload
                    )
                    if response.status_code >= 400:
                        raise InferenceError(
                            f"Colab inference returned HTTP {response.status_code}: {response.text[:300]}"
                        )
                    return response.json()
            except InferenceError:
                raise
            except Exception as exc:  # network/timeout
                last_error = exc
                if attempt == 0:
                    continue
        raise InferenceError(f"Colab inference is unavailable: {last_error}")

    async def health(self) -> dict[str, Any]:
        try:
            data = await self._request("GET", "/health", timeout=5.0)
            return {
                "configured": True,
                "ok": True,
                "model": data.get("llm_model") or data.get("model"),
                "detail": data.get("device"),
            }
        except Exception as exc:
            return {
                "configured": bool(self.base_url),
                "ok": False,
                "model": None,
                "detail": str(exc),
            }

    async def embed(self, texts: list[str]) -> list[list[float]]:
        data = await self._request("POST", "/embed", {"texts": texts})
        vectors = data.get("vectors") or []
        if len(vectors) != len(texts):
            raise InferenceError("Embedding response count does not match input count")
        dim = get_settings().embedding_dim
        for vector in vectors:
            if len(vector) != dim:
                raise InferenceError(
                    f"Embedding dimension mismatch: expected {dim}, got {len(vector)}"
                )
        return vectors

    async def rerank(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        scores: list[float] = []
        # The inference server accepts at most 64 documents per request.
        for start in range(0, len(documents), 64):
            batch = documents[start : start + 64]
            data = await self._request("POST", "/rerank", {"query": query, "documents": batch})
            batch_scores = [float(s) for s in data.get("scores", [])]
            if len(batch_scores) != len(batch):
                raise InferenceError("Rerank response count does not match document count")
            scores.extend(batch_scores)
        if scores and (min(scores) < 0 or max(scores) > 1):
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
        if meta is not None:
            meta.update(
                {
                    "provider": "colab",
                    "model": None,
                    "finish_reason": None,
                    "reasoning_tokens": None,
                    "max_tokens": max_tokens,
                    "content_chars": len(text),
                    "empty": not text,
                }
            )
        if not text:
            raise InferenceError("Colab inference returned an empty generation")
        return text


class ExternalLLMProvider:
    def __init__(self) -> None:
        settings = get_settings()
        self.base_url = settings.external_llm_base_url.rstrip("/")
        self.api_key = settings.external_llm_api_key
        self.default_model = settings.external_llm_model
        self.timeout = settings.external_llm_timeout_seconds
        self.max_tokens = settings.external_llm_max_tokens
        # OpenCode Zen routes requests by session; keep one stable session per
        # provider instance so repeated calls are not treated as separate chats.
        self.session = settings.external_llm_session or str(uuid.uuid4())

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.base_url)

    async def health(self) -> dict[str, Any]:
        return {
            "configured": self.configured,
            "ok": self.configured,
            "model": self.default_model,
            "detail": None if self.configured else "EXTERNAL_LLM_API_KEY is not set",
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
            raise ServiceUnavailable(
                "External LLM is not configured. Set EXTERNAL_LLM_API_KEY."
            )
        selected_model = model or self.default_model
        # The external model can use a very large context, but output tokens are
        # the latency/cost driver. Keep a generous per-call ceiling so a
        # reasoning model cannot spend the full global cap on every step.
        requested = max(1, int(max_tokens))
        effective_max = min(self.max_tokens, max(10000, requested * 3))
        payload = {
            "model": selected_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": effective_max,
        }
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        if meta is not None:
            meta.update(
                {
                    "provider": "external",
                    "model": selected_model,
                    "max_tokens": effective_max,
                    "reasoning_effort": reasoning_effort,
                }
            )
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "x-opencode-session": self.session,
        }
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    response = await client.post(url, headers=headers, json=payload)
                    if response.status_code >= 400:
                        if (
                            response.status_code == 400
                            and payload.get("reasoning_effort")
                            and attempt == 0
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
                        raise InferenceError(
                            f"External LLM returned HTTP {response.status_code}: {response.text[:300]}"
                        )
                    data = response.json()
                    choices = data.get("choices") or []
                    if not choices:
                        raise InferenceError("External LLM returned no choices")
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
                            "External LLM returned empty content "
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
                if attempt == 0:
                    continue
        raise InferenceError(f"External LLM is unavailable: {last_error}")

    async def embed(self, texts: list[str]) -> list[list[float]]:
        raise ServiceUnavailable(
            "The external provider is generation-only; embeddings use Colab."
        )

    async def rerank(self, query: str, documents: list[str]) -> list[float]:
        raise ServiceUnavailable(
            "The external provider is generation-only; reranking uses Colab."
        )


class InferenceService:
    def __init__(self) -> None:
        self.colab = ColabProvider()
        self.external = ExternalLLMProvider()

    @property
    def embedding_model(self) -> str:
        return self.colab.embedding_model

    async def health(self) -> dict[str, Any]:
        return {
            "colab": await self.colab.health(),
            "external": await self.external.health(),
        }

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await self.colab.embed(texts)

    async def rerank(self, query: str, documents: list[str]) -> list[float]:
        return await self.colab.rerank(query, documents)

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
        if provider == "external":
            return await self.external.generate(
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
