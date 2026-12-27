"""Workspace lifecycle, membership rules, seeded rules and inference settings."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pymongo.asynchronous.database import AsyncDatabase

from app.core.config import get_settings
from app.core.errors import AppError, Conflict, NotFound
from app.core.logging import get_logger
from app.rag import model_registry
from app.repositories import content, users, workspaces
from app.services.files import delete_file

log = get_logger(__name__)

RULES_PATH = Path(__file__).resolve().parent.parent / "rag" / "rules.json"


def load_seed_rules() -> list[dict[str, Any]]:
    try:
        return json.loads(RULES_PATH.read_text(encoding="utf-8")).get("rules", [])
    except Exception:
        log.exception("seed_rules_unreadable", path=str(RULES_PATH))
        return []


def default_config() -> dict[str, Any]:
    settings = get_settings()
    return {
        "prompts": {"plan": None, "answer": None, "rewrite": None},
        "retrieval": {
            "minRerank": settings.min_rerank,
            "topK": settings.top_k,
            "maxChunks": settings.max_chunks,
            "queriesPerProblem": settings.queries_per_problem,
            "maxQueriesPerProblem": settings.max_queries_per_problem,
            "maxTotalQueries": settings.max_total_queries,
            "maxProblems": settings.max_problems,
            "includeDraft": settings.include_draft_default,
        },
        # Verifier thresholds are environment-only (VERIFIER_LOCKED /
        # MIN_QUOTE_MATCH). There is deliberately no workspace "safety" block:
        # a workspace must not be able to lower an admission threshold.
    }


async def create_workspace(
    db: AsyncDatabase, *, name: str, owner: dict[str, Any]
) -> dict[str, Any]:
    settings = get_settings()
    workspace = await workspaces.create_workspace(
        db,
        name=name,
        owner_id=str(owner["_id"]),
        settings={"llm_provider": settings.llm_provider, "llm_model": None},
    )
    try:
        await content.seed_rules(db, workspace["_id"], load_seed_rules())
        await content.ensure_default_config(
            db, workspace["_id"], default_config(), str(owner["_id"])
        )
    except Exception:
        # The workspace is usable, but seeding must be retried and visible:
        # a missing default config silently changes retrieval behaviour.
        log.exception(
            "workspace_seeding_failed",
            workspace_id=str(workspace["_id"]),
        )
    return workspace


async def delete_workspace(db: AsyncDatabase, workspace_id: str) -> None:
    documents = await db.documents.find(
        {"workspaceId": workspace_id}, {"storageKey": 1}
    ).to_list(length=None)
    for document in documents:
        if document.get("storageKey"):
            delete_file(document["storageKey"])
    await workspaces.delete_workspace(db, workspace_id)


async def get_inference_settings(
    db: AsyncDatabase, workspace_id: str
) -> dict[str, Any]:
    settings = get_settings()
    doc = await workspaces.get_settings(db, workspace_id)
    llm = (doc or {}).get("llm", {})
    provider = llm.get("provider") or settings.llm_provider
    external_models = (
        await model_registry.get_models(settings)
        if settings.external_configured
        else []
    )
    groq = (
        await model_registry.get_models_for(settings, "groq")
        if settings.groq_configured
        else []
    )
    if provider == "external":
        available = external_models
    elif provider == "groq":
        available = groq
    else:
        available = []
    # Persisted workspace selection only; never auto-pick a hardcoded model.
    model = llm.get("model") or None
    available_ids = {profile.id for profile in available}
    model_available = (
        True if provider == "colab" else bool(model and model in available_ids)
    )
    return {
        "provider": provider,
        "model": model,
        "availableProviders": ["colab", "external", "groq"],
        "externalConfigured": settings.external_configured,
        "groqConfigured": settings.groq_configured,
        "colabConfigured": bool(settings.colab_base_url),
        "externalModels": [profile.id for profile in external_models],
        "groqModels": [profile.id for profile in groq],
        "externalModelsError": model_registry.catalog_error("external"),
        "groqModelsError": model_registry.catalog_error("groq"),
        "modelAvailable": model_available,
    }


async def update_inference_settings(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    user_id: str,
    provider: str,
    model: str | None,
) -> dict[str, Any]:
    settings = get_settings()
    if provider not in {"colab", "external", "groq"}:
        raise AppError("Unknown inference provider")
    if provider == "external":
        if not settings.external_configured:
            raise AppError(
                "External LLM is not configured on the server. Set EXTERNAL_LLM_API_KEY first."
            )
        available = await model_registry.get_models(settings)
        if not available:
            raise AppError(
                model_registry.catalog_error("external")
                or "No models discovered from the external provider's GET /v1/models endpoint."
            )
        available_ids = {profile.id for profile in available}
        if not model:
            raise AppError("Select a discovered model for the external provider.")
        if model not in available_ids:
            raise AppError(
                "Model is not available from the configured provider; refresh models."
            )
    if provider == "groq":
        if not settings.groq_configured:
            raise AppError(
                "Groq is not configured on the server. Set GROQ_API_KEY first."
            )
        groq_models = await model_registry.get_models_for(settings, "groq")
        if not groq_models:
            raise AppError(
                model_registry.catalog_error("groq")
                or "No models discovered from Groq's GET /v1/models endpoint."
            )
        available_ids = {profile.id for profile in groq_models}
        if not model:
            raise AppError("Select a discovered model for Groq.")
        if model not in available_ids:
            raise AppError(
                "Model is not available from the configured provider; refresh models."
            )
    if provider == "colab":
        if not settings.colab_base_url:
            raise AppError("Colab inference URL is not configured")
        model = None
    await workspaces.upsert_llm_settings(
        db,
        workspace_id=workspace_id,
        user_id=user_id,
        provider=provider,
        model=model,
    )
    return await get_inference_settings(db, workspace_id)


async def add_member(
    db: AsyncDatabase, *, workspace_id: str, email: str, role: str
) -> dict[str, Any]:
    user = await users.get_by_email(db, email)
    if not user:
        raise NotFound("No registered user with that email")
    existing = await workspaces.get_membership(db, workspace_id, str(user["_id"]))
    if existing:
        raise Conflict("User is already a member of this workspace")
    membership = await workspaces.add_member(
        db, workspace_id=workspace_id, user_id=str(user["_id"]), role=role
    )
    return {
        "userId": str(user["_id"]),
        "email": user["email"],
        "displayName": user.get("displayName"),
        "role": role,
        "joinedAt": membership.get("createdAt"),
    }


async def update_member_role(
    db: AsyncDatabase, *, workspace_id: str, user_id: str, role: str
) -> None:
    membership = await workspaces.get_membership(db, workspace_id, user_id)
    if not membership:
        raise NotFound("Member not found")
    if membership["role"] == "owner" and role != "owner":
        if await workspaces.count_owners(db, workspace_id) <= 1:
            raise AppError("A workspace must have at least one owner")
    await workspaces.update_member_role(
        db, workspace_id=workspace_id, user_id=user_id, role=role
    )


async def remove_member(
    db: AsyncDatabase, *, workspace_id: str, user_id: str
) -> None:
    membership = await workspaces.get_membership(db, workspace_id, user_id)
    if not membership:
        raise NotFound("Member not found")
    if membership["role"] == "owner":
        if await workspaces.count_owners(db, workspace_id) <= 1:
            raise AppError("A workspace must have at least one owner")
    await workspaces.remove_member(db, workspace_id=workspace_id, user_id=user_id)
