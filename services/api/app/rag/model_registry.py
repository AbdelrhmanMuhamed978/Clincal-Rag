"""Model capabilities, reasoning levels and speed-mode budgets.

The provider is the source of truth for model IDs, context limits, supported
reasoning levels and pricing. The registry fetches /models and caches it; the
static profile is only a fallback when the provider is unreachable.
"""
from __future__ import annotations

import json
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


def _default_profile(model_id: str, settings: Settings | None = None) -> ModelProfile:
    overrides: dict[str, Any] = {}
    raw = getattr(settings, "external_model_profiles", "") if settings else ""
    if raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and isinstance(parsed.get(model_id), dict):
                overrides = parsed[model_id]
        except json.JSONDecodeError:
            overrides = {}
    data = {
        "id": model_id,
        "name": model_id,
        "contextWindow": 1_000_000,
        "maxOutput": 16_000,
        "reasoningEfforts": ["low", "high", "max"],
        "supportsTools": True,
        "supportsStreaming": True,
        "source": "fallback",
    }
    data.update(overrides)
    data["id"] = model_id
    return ModelProfile.model_validate(data)


def configured_models(settings: Settings) -> list[ModelProfile]:
    """Synchronous fallback only; use get_models() for live provider data."""
    ids = settings.external_models or [settings.external_llm_model]
    return [_default_profile(model_id, settings) for model_id in ids]


def _parse_provider_model(item: dict[str, Any]) -> ModelProfile | None:
    if item.get("type", "chat") != "chat":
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
    return ModelProfile(
        id=model_id,
        name=str(item.get("name") or model_id),
        contextWindow=int(limits.get("context") or 1_000_000),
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


async def fetch_provider_models(
    settings: Settings, *, refresh: bool = False
) -> list[ModelProfile]:
    if not settings.external_configured:
        return configured_models(settings)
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
        allowed = {model.strip() for model in settings.external_models if model.strip()}
        if allowed:
            profiles = [profile for profile in profiles if profile.id in allowed]
        if profiles:
            _CACHE[key] = (time.monotonic(), profiles)
            return profiles
        raise ValueError("Provider returned no chat models")
    except Exception as exc:
        log.warning("provider_model_catalog_failed", error=str(exc))
        return configured_models(settings)


async def get_models(settings: Settings, *, refresh: bool = False) -> list[ModelProfile]:
    return await fetch_provider_models(settings, refresh=refresh)


async def get_model(settings: Settings, model_id: str | None) -> ModelProfile:
    models = await get_models(settings)
    if not models:
        return _default_profile(settings.external_llm_model, settings)
    if not model_id:
        return models[0]
    for profile in models:
        if profile.id == model_id and profile.enabled:
            return profile
    raise ValueError("Model is not available from the configured provider")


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
