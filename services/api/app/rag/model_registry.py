"""Model capabilities, reasoning levels and speed-mode budgets.

The provider is the source of truth for model IDs, context limits, supported
reasoning levels and pricing. The registry fetches /models and caches it; the
static profile is only a fallback when the provider is unreachable.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any

import httpx
from pydantic import BaseModel, Field

from app.core.config import Settings
from app.core.logging import get_logger

log = get_logger(__name__)

REASONING_LEVELS = ("low", "default", "high", "max", "xhigh")
CACHE_TTL_SECONDS = 300
_CACHE: dict[str, tuple[float, list[ModelProfile]]] = {}
_GROQ_CACHE: dict[str, tuple[float, list[ModelProfile]]] = {}


class ModelProfile(BaseModel):
    id: str
    name: str
    provider: str = "external"
    contextWindow: int = 1_000_000
    maxOutput: int = 16_000
    reasoningEfforts: list[str] = Field(default_factory=list)
    supportsTools: bool = True
    supportsStreaming: bool = True
    supportsStructuredOutput: bool = False
    inputCostPerM: float = 0.0
    outputCostPerM: float = 0.0
    cacheReadCostPerM: float = 0.0
    latencyClass: str = "standard"
    family: str | None = None
    description: str = ""
    releaseDate: str | None = None
    apiBase: str | None = None
    source: str = "provider"
    enabled: bool = True


class SpeedProfile(BaseModel):
    id: str
    name: str
    description: str
    maxQueriesPerProblem: int
    maxTotalQueries: int
    maxProblems: int
    vectorCandidates: int
    candidateLimit: int
    topK: int
    maxChunks: int
    reasoningEffort: str
    composeAnswer: bool = True
    critiquePass: bool = False


SPEED_PROFILES: dict[str, SpeedProfile] = {
    "quick": SpeedProfile(
        id="quick",
        name="Quick",
        description="Fastest: fewer planned queries and lower reasoning, but keeps the same evidence depth and verifier.",
        maxQueriesPerProblem=2,
        maxTotalQueries=8,
        maxProblems=4,
        vectorCandidates=300,
        candidateLimit=80,
        topK=12,
        maxChunks=12,
        reasoningEffort="low",
        composeAnswer=False,
    ),
    "moderate": SpeedProfile(
        id="moderate",
        name="Moderate",
        description="Default: facet queries, reranking and a structured verified answer.",
        maxQueriesPerProblem=4,
        maxTotalQueries=24,
        maxProblems=8,
        vectorCandidates=300,
        candidateLimit=80,
        topK=12,
        maxChunks=12,
        reasoningEffort="low",
    ),
    "thinker": SpeedProfile(
        id="thinker",
        name="Thinker",
        description="Most thorough: more queries and evidence, higher reasoning, optional critique.",
        maxQueriesPerProblem=6,
        maxTotalQueries=40,
        maxProblems=10,
        vectorCandidates=450,
        candidateLimit=120,
        topK=16,
        maxChunks=16,
        reasoningEffort="high",
        critiquePass=True,
    ),
}


def speed_profile(value: str | None) -> SpeedProfile:
    return SPEED_PROFILES.get((value or "moderate").lower(), SPEED_PROFILES["moderate"])


_CATALOG_ERRORS: dict[str, str | None] = {"external": None, "groq": None}


def catalog_error(provider: str) -> str | None:
    """Last live /v1/models discovery error for a provider (None when ok)."""
    return _CATALOG_ERRORS.get(provider)


GROQ_CONTEXT_WINDOW = 131_072
GROQ_MAX_OUTPUT = 32_768


def _groq_profile(
    model_id: str, settings: Settings, item: dict[str, Any] | None = None
) -> ModelProfile:
    item = item or {}
    is_oss = "gpt-oss" in model_id
    features = item.get("supported_features")
    pricing = item.get("pricing") or {}

    def per_million(value: Any) -> float:
        try:
            return round(float(value) * 1_000_000, 4)
        except (TypeError, ValueError):
            return 0.0

    context = int(item.get("context_window") or item.get("context_length") or GROQ_CONTEXT_WINDOW)
    max_output = int(
        item.get("max_completion_tokens")
        or item.get("max_output_length")
        or GROQ_MAX_OUTPUT
    )
    return ModelProfile(
        id=model_id,
        name=str(item.get("name") or model_id),
        provider="groq",
        contextWindow=context,
        maxOutput=max_output,
        reasoningEfforts=["low", "medium", "high"] if is_oss else [],
        supportsTools=True if features is None else "tools" in features,
        supportsStreaming=True,
        supportsStructuredOutput=bool(features and "structured_outputs" in features),
        inputCostPerM=per_million(pricing.get("prompt")),
        outputCostPerM=per_million(pricing.get("completion")),
        cacheReadCostPerM=per_million(pricing.get("input_cache_read")),
        latencyClass="fast",
        family="gpt-oss" if is_oss else None,
        description=f"Hosted fast inference on Groq (generation only). Owner: {item.get('owned_by') or 'Groq'}.",
        apiBase=settings.groq_base_url.rstrip("/"),
    )


def _is_groq_chat_model(item: dict[str, Any]) -> bool:
    if item.get("active") is False:
        return False
    outputs = item.get("output_modalities") or ["text"]
    inputs = item.get("input_modalities") or ["text"]
    if "text" not in outputs or "text" not in inputs:
        return False
    context = int(item.get("context_window") or item.get("context_length") or 0)
    return context >= 2048


async def fetch_groq_models(
    settings: Settings, *, refresh: bool = False
) -> list[ModelProfile]:
    """Live discovery from Groq's OpenAI-compatible GET /models endpoint."""
    if not settings.groq_configured:
        _CATALOG_ERRORS["groq"] = "Groq is not configured on the server (GROQ_API_KEY missing)."
        return []
    key = f"{settings.groq_base_url}|{settings.groq_api_key}"
    cached = _GROQ_CACHE.get(key)
    if not refresh and cached and time.monotonic() - cached[0] < CACHE_TTL_SECONDS:
        return cached[1]
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            response = await client.get(
                f"{settings.groq_base_url.rstrip('/')}/models",
                headers={"Authorization": f"Bearer {settings.groq_api_key}"},
            )
            response.raise_for_status()
            payload = response.json()
        data = payload.get("data") if isinstance(payload, dict) else payload
        items = {
            item["id"]: item
            for item in (data or [])
            if isinstance(item, dict) and item.get("id") and _is_groq_chat_model(item)
        }
        if not items:
            raise ValueError("Groq returned no chat models")
        profiles = [_groq_profile(model_id, settings, items[model_id]) for model_id in items]
        _GROQ_CACHE[key] = (time.monotonic(), profiles)
        _CATALOG_ERRORS["groq"] = None
        return profiles
    except Exception as exc:
        log.warning("groq_model_catalog_failed", error=str(exc))
        _CATALOG_ERRORS["groq"] = f"GET /v1/models failed: {str(exc)[:240]}"
        return []


COLAB_MODEL_ID = "colab"


def colab_profile(
    settings: Settings, context_window: int | None = None
) -> ModelProfile:
    """The Colab generator is a first-class model, not an external fallback.

    The context window comes from the live inference server when available
    (vLLM's max_model_len); settings only provide the startup default.
    """
    window = max(1024, int(context_window or settings.colab_context_window))
    return ModelProfile(
        id=COLAB_MODEL_ID,
        name=settings.colab_llm_model,
        provider="colab",
        contextWindow=window,
        maxOutput=min(settings.colab_max_output, window // 2),
        reasoningEfforts=[],
        supportsTools=False,
        supportsStreaming=True,
        inputCostPerM=0.0,
        outputCostPerM=0.0,
        latencyClass="local-gpu",
        family="qwen",
        description=(
            "Local Colab generator. Embeddings and reranking also run on the "
            "same inference server."
        ),
    )


def _parse_provider_model(item: dict[str, Any]) -> ModelProfile | None:
    if item.get("type", "chat") != "chat":
        return None
    if item.get("active") is False:
        return None
    outputs = item.get("output_modalities") or ["text"]
    inputs = item.get("input_modalities") or ["text"]
    if "text" not in outputs or "text" not in inputs:
        return None
    raw_context = int(item.get("context_window") or item.get("context_length") or 0)
    if raw_context and raw_context < 2048:
        return None
    capabilities = item.get("capabilities") or {}
    reasoning = capabilities.get("reasoning") or {}
    tools = capabilities.get("tools") or {}
    limits = item.get("limit") or {}
    cost = (item.get("cost") or {}).get("text") or {}
    input_cost = cost.get("input") or {}
    output_cost = cost.get("output") or {}
    api = (item.get("api") or {}).get("chat-completions") or {}
    model_id = str(item.get("id") or "").strip()
    if not model_id:
        return None
    if item.get("type") is None and _NON_CHAT_MODEL_RE.search(model_id):
        return None
    return ModelProfile(
        id=model_id,
        name=str(item.get("name") or model_id),
        contextWindow=int(limits.get("context") or raw_context or 1_000_000),
        maxOutput=int(limits.get("output") or 16_000),
        reasoningEfforts=[str(value) for value in reasoning.get("effort") or []],
        supportsTools=bool(tools.get("supported")),
        supportsStreaming=bool(api) or True,
        supportsStructuredOutput=bool(capabilities.get("structured_output")),
        inputCostPerM=float(input_cost.get("price") or 0),
        outputCostPerM=float(output_cost.get("price") or 0),
        cacheReadCostPerM=float((input_cost.get("cache") or {}).get("read") or 0),
        family=item.get("family"),
        description=str(item.get("description") or ""),
        releaseDate=item.get("release_date") or item.get("last_updated"),
        apiBase=api.get("base_url"),
        source="provider",
    )


_NON_CHAT_MODEL_RE = re.compile(
    r"(embed|whisper|tts|dall-e|moderation|audio|image|rerank|transcribe|prompt-guard|safeguard|orpheus)",
    re.I,
)


async def fetch_provider_models(
    settings: Settings, *, refresh: bool = False
) -> list[ModelProfile]:
    """Live discovery from the external provider's GET /models endpoint."""
    if not settings.external_configured:
        _CATALOG_ERRORS["external"] = (
            "External LLM is not configured on the server (EXTERNAL_LLM_API_KEY missing)."
        )
        return []
    key = f"{settings.external_llm_base_url}|{settings.external_llm_api_key}|{settings.external_llm_session}"
    cached = _CACHE.get(key)
    if not refresh and cached and time.monotonic() - cached[0] < CACHE_TTL_SECONDS:
        return cached[1]
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.get(
                f"{settings.external_llm_base_url.rstrip('/')}/models",
                headers={
                    "Authorization": f"Bearer {settings.external_llm_api_key}",
                    "x-opencode-session": settings.external_llm_session,
                },
            )
            response.raise_for_status()
            payload = response.json()
        data = payload.get("data") if isinstance(payload, dict) else payload
        profiles = [
            profile
            for profile in (
                _parse_provider_model(item)
                for item in (data or [])
                if isinstance(item, dict)
            )
            if profile
        ]
        if not profiles:
            raise ValueError("Provider returned no chat models")
        _CACHE[key] = (time.monotonic(), profiles)
        _CATALOG_ERRORS["external"] = None
        return profiles
    except Exception as exc:
        log.warning("provider_model_catalog_failed", error=str(exc))
        _CATALOG_ERRORS["external"] = f"GET /v1/models failed: {str(exc)[:240]}"
        return []


async def get_models(settings: Settings, *, refresh: bool = False) -> list[ModelProfile]:
    return await fetch_provider_models(settings, refresh=refresh)


async def get_models_for(
    settings: Settings, provider: str, *, refresh: bool = False
) -> list[ModelProfile]:
    if provider == "groq":
        return await fetch_groq_models(settings, refresh=refresh)
    if provider == "colab":
        return [colab_profile(settings)]
    return await get_models(settings, refresh=refresh)


async def get_model(
    settings: Settings, model_id: str | None, provider: str | None = None
) -> ModelProfile:
    if provider == "colab" or model_id == COLAB_MODEL_ID:
        return colab_profile(settings)
    if provider == "groq":
        profiles = await fetch_groq_models(settings)
        if not profiles:
            raise ValueError(
                catalog_error("groq")
                or "No Groq models discovered from GET /v1/models"
            )
        if not model_id:
            raise ValueError("No Groq model is selected for this workspace")
        for profile in profiles:
            if profile.id == model_id:
                return profile
        raise ValueError(
            "Selected Groq model is not available from the provider; refresh models in Settings"
        )
    models = await get_models(settings)
    if not models:
        raise ValueError(
            catalog_error("external")
            or "No external models discovered from GET /v1/models"
        )
    if not model_id:
        raise ValueError("No external model is selected for this workspace")
    for profile in models:
        if profile.id == model_id and profile.enabled:
            return profile
    raise ValueError(
        "Selected external model is not available from the provider; refresh models in Settings"
    )


def normalize_reasoning(
    profile: ModelProfile, requested: str | None, speed: SpeedProfile
) -> str | None:
    efforts = profile.reasoningEfforts or []
    if not efforts:
        return None
    value = (requested or "").strip().lower()
    if value in {"", "auto", "default", "medium"}:
        candidate = speed.reasoningEffort
        if candidate == "default":
            candidate = "low"
        if candidate in efforts:
            return candidate
        return efforts[0]
    if value == "xhigh" and "xhigh" not in efforts:
        value = "max" if "max" in efforts else "high"
    if value in efforts:
        return value
    if speed.id == "quick":
        priorities = ("minimal", "low", "medium", "high", "max", "xhigh", "none")
    elif speed.id == "thinker":
        priorities = ("xhigh", "max", "high", "medium", "low", "minimal", "none")
    else:
        priorities = ("low", "medium", "high", "max", "xhigh", "minimal", "none")
    for candidate in priorities:
        if candidate in efforts:
            return candidate
    return efforts[0]
