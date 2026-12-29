"""Idempotent MongoDB indexes, validators and Atlas search index bootstrap.

Atlas Vector Search / Search indexes are not ordinary B-tree indexes.  They are
created with PyMongo's SearchIndexModel + create_search_index (PyMongo >= 4.7)
or the Atlas Admin API.  `create_index()` is used only for ordinary indexes.
"""
from __future__ import annotations

import asyncio
import inspect
import time
from typing import Any

from pymongo.errors import OperationFailure
from pymongo.operations import SearchIndexModel

from app.core.config import get_settings
from app.core.logging import get_logger

log = get_logger(__name__)

VECTOR_FILTER_PATHS: list[str] = [
    "workspaceId",
    "documentId",
    "indexStatus",
    "guidelineStatus",
    "society",
    "year",
    # Phase C3 unit filters (legacy chunks simply have no unitType/parentId).
    "unitType",
    "parentId",
    "sectionPath",
    # Task 3: non-evidence policy filter (explicit boolean, backfilled on legacy chunks).
    "evidenceEligible",
]

VECTOR_FIELDS: list[dict[str, Any]] = [
    {"type": "vector", "path": "embedding", "numDimensions": 768, "similarity": "cosine"},
    *[{"type": "filter", "path": path} for path in VECTOR_FILTER_PATHS],
]

TEXT_FIELDS: list[str] = [
    "text",
    "section",
    "title",
    "workspaceId",
    "indexStatus",
    "guidelineStatus",
    # Phase C3: unit filters + BM25 semantic field (SEMANTIC_IN_TEXT_INDEX).
    "sectionPath",
    "unitType",
    "parentId",
    "semantic",
    # Task 3: boolean filter field; not a text-query path.
    "evidenceEligible",
]

TEXT_FIELD_TYPES: dict[str, str] = {"evidenceEligible": "boolean"}

TEXT_MAPPINGS = {
    "dynamic": False,
    "fields": {
        name: {"type": TEXT_FIELD_TYPES.get(name, "string")} for name in TEXT_FIELDS
    },
}


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


async def ensure_regular_indexes(db) -> None:
    await db.users.create_index("email", unique=True)
    await db.users.create_index("firebaseUid", unique=True, sparse=True)
    await db.memberships.create_index([("workspaceId", 1), ("userId", 1)], unique=True)
    await db.memberships.create_index("userId")
    await db.refresh_tokens.create_index("tokenHash", unique=True)
    await db.refresh_tokens.create_index("expiresAt", expireAfterSeconds=0)
    await db.email_tokens.create_index("tokenHash", unique=True)
    await db.email_tokens.create_index("expiresAt", expireAfterSeconds=0)
    await db.documents.create_index([("workspaceId", 1), ("createdAt", -1)])
    await db.document_pages.create_index([("documentId", 1), ("page", 1)], unique=True)
    await db.chunks.create_index([("documentId", 1), ("chunkIndex", 1)], unique=True)
    await db.chunks.create_index([("workspaceId", 1), ("indexStatus", 1)])
    await db.chunks.create_index([("workspaceId", 1), ("documentId", 1)])
    await db.configs.create_index([("workspaceId", 1), ("version", 1)], unique=True)
    published = (
        await db.configs.find({"status": "published"})
        .sort([("workspaceId", 1), ("version", -1)])
        .to_list(length=None)
    )
    seen_workspaces: set[str] = set()
    for doc in published:
        workspace_id = doc.get("workspaceId")
        if workspace_id in seen_workspaces:
            await db.configs.update_one({"_id": doc["_id"]}, {"$set": {"status": "archived"}})
            continue
        seen_workspaces.add(workspace_id)
    try:
        await db.configs.create_index(
            [("workspaceId", 1)],
            unique=True,
            partialFilterExpression={"status": "published"},
            name="one_published_config_per_workspace",
        )
    except OperationFailure as exc:
        log.warning("published_config_index_failed", error=str(exc))
    await db.rules.create_index([("workspaceId", 1), ("ruleId", 1)], unique=True)
    await db.test_cases.create_index([("workspaceId", 1), ("createdAt", -1)])
    await db.runs.create_index([("workspaceId", 1), ("createdAt", -1)])
    await db.runs.create_index("testCaseId", sparse=True)
    await db.runs.create_index(
        [("workspaceId", 1), ("idempotencyKey", 1)], unique=True, sparse=True
    )
    await db.jobs.create_index([("workspaceId", 1), ("createdAt", -1)])
    await db.workspace_settings.create_index("workspaceId", unique=True)
    await db.audit_events.create_index([("workspaceId", 1), ("createdAt", -1)])
    await db.audit_events.create_index([("workspaceId", 1), ("entityId", 1)])
    await db.treatment_plans.create_index([("workspaceId", 1), ("createdAt", -1)])
    await db.conversations.create_index([("workspaceId", 1), ("userId", 1), ("updatedAt", -1)])
    await db.messages.create_index([("conversationId", 1), ("createdAt", 1)])
    await db.proposals.create_index([("workspaceId", 1), ("status", 1), ("createdAt", -1)])
    await db.document_glossaries.create_index(
        [("workspaceId", 1), ("documentId", 1)], unique=True
    )
    await db.conversation_memory.create_index(
        [("workspaceId", 1), ("conversationId", 1)], unique=True
    )

    # Non-blocking schema validation (warn-only so prototype data is not rejected).
    validators = {
        "users": {
            "email": {"bsonType": "string"},
            "passwordHash": {"bsonType": "string"},
            "emailVerified": {"bsonType": "bool"},
        },
        "documents": {
            "workspaceId": {"bsonType": "string"},
            "fileName": {"bsonType": "string"},
            "status": {"bsonType": "string"},
        },
        "chunks": {
            "workspaceId": {"bsonType": "string"},
            "documentId": {"bsonType": "string"},
            "text": {"bsonType": "string"},
            "status": {"bsonType": "string"},
        },
    }
    for name, props in validators.items():
        try:
            await db.command(
                {
                    "collMod": name,
                    "validator": {
                        "$jsonSchema": {
                            "bsonType": "object",
                            "required": list(props.keys()),
                            "properties": props,
                        }
                    },
                    "validationLevel": "moderate",
                    "validationAction": "warn",
                }
            )
        except OperationFailure as exc:
            log.debug("validator_not_applied", collection=name, error=str(exc))


async def _list_search_indexes(collection) -> list[dict[str, Any]]:
    result = collection.list_search_indexes()
    result = await _maybe_await(result)
    if hasattr(result, "to_list"):
        result = result.to_list(length=None)
        result = await _maybe_await(result)
    return list(result or [])


async def _create_search_index(collection, model: SearchIndexModel) -> None:
    result = collection.create_search_index(model=model)
    await _maybe_await(result)


async def _update_search_index(collection, name: str, definition: dict[str, Any]) -> None:
    update = getattr(collection, "update_search_index", None)
    if update is None:
        raise RuntimeError("pymongo does not support update_search_index")
    result = update(name, definition)
    await _maybe_await(result)


async def _drop_search_index(collection, name: str) -> None:
    drop = getattr(collection, "drop_search_index", None)
    if drop is None:
        raise RuntimeError("pymongo does not support drop_search_index")
    result = drop(name)
    await _maybe_await(result)


def _vector_num_dimensions(idx: dict[str, Any]) -> int | None:
    fields = _index_definition(idx).get("fields")
    if not isinstance(fields, list):
        return None
    for field in fields:
        if isinstance(field, dict) and field.get("type") == "vector":
            value = field.get("numDimensions")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return int(value)
            try:
                return int(str(value))
            except (TypeError, ValueError):
                return None
    return None


def _index_definition(idx: dict[str, Any]) -> dict[str, Any]:
    for key in ("latestDefinition", "definition"):
        value = idx.get(key)
        if isinstance(value, dict):
            return value
    return {}


def _vector_definition(settings) -> dict[str, Any]:
    definition = {"fields": [dict(field) for field in VECTOR_FIELDS]}
    definition["fields"][0]["numDimensions"] = settings.embedding_dim
    return definition


def _vector_has_filters(idx: dict[str, Any]) -> bool:
    """True when the index definition already declares every C3 filter path.

    Unknown definition shapes return True so we never churn an index we cannot
    inspect; Atlas returns ``latestDefinition`` for created indexes.
    """
    fields = _index_definition(idx).get("fields")
    if not isinstance(fields, list):
        return True
    present = {
        str(field.get("path"))
        for field in fields
        if isinstance(field, dict) and field.get("path")
    }
    return all(path in present for path in VECTOR_FILTER_PATHS)


def _text_has_fields(idx: dict[str, Any]) -> bool:
    mappings = _index_definition(idx).get("mappings")
    fields = mappings.get("fields") if isinstance(mappings, dict) else None
    if not isinstance(fields, dict):
        return True
    return all(name in fields for name in TEXT_FIELDS)


async def _wait_until_queryable(
    collection,
    name: str,
    wait_seconds: int,
    *,
    poll_seconds: float = 3.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + wait_seconds
    last: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        try:
            indexes = await _list_search_indexes(collection)
        except Exception as exc:
            # mongot can briefly cancel gRPC streams while it starts. Retry.
            log.warning("search_index_poll_retry", index=name, error=str(exc))
            await asyncio.sleep(poll_seconds)
            continue
        for idx in indexes:
            if idx.get("name") == name:
                last = idx
                if idx.get("queryable") or idx.get("status") == "READY":
                    return idx
        await asyncio.sleep(poll_seconds)
    raise RuntimeError(
        f"Index {name} did not become queryable within {wait_seconds}s"
        if last is None
        else f"Index {name} did not become queryable: {last}"
    )


async def ensure_vector_index(db, *, wait_seconds: int | None = None) -> dict[str, Any]:
    settings = get_settings()
    name = settings.vector_index_name
    collection = db.chunks
    wait = settings.vector_index_wait_seconds if wait_seconds is None else wait_seconds

    try:
        existing = await _list_search_indexes(collection)
    except Exception as exc:
        log.warning("search_index_list_retry", index=name, error=str(exc))
        existing = []
    for idx in existing:
        if idx.get("name") == name:
            definition = _vector_definition(settings)
            current_dimensions = _vector_num_dimensions(idx)
            dimensions_changed = (
                current_dimensions is not None
                and current_dimensions != settings.embedding_dim
            )
            if dimensions_changed or not _vector_has_filters(idx):
                try:
                    await _update_search_index(collection, name, definition)
                    log.info(
                        "vector_index_updated",
                        index=name,
                        old_dimensions=current_dimensions,
                        new_dimensions=settings.embedding_dim,
                    )
                except Exception as exc:
                    log.warning(
                        "vector_index_update_failed", index=name, error=str(exc)
                    )
                    if dimensions_changed:
                        # Changing numDimensions is not supported by every
                        # mongot build: drop and recreate, then wait for the
                        # rebuilt index (caller re-embeds the corpus).
                        try:
                            await _drop_search_index(collection, name)
                            log.info(
                                "vector_index_dropped_for_dimension_change",
                                index=name,
                                old_dimensions=current_dimensions,
                                new_dimensions=settings.embedding_dim,
                            )
                        except Exception as drop_exc:
                            log.warning(
                                "vector_index_drop_failed",
                                index=name,
                                error=str(drop_exc),
                            )
                        else:
                            model = SearchIndexModel(
                                name=name, type="vectorSearch", definition=definition
                            )
                            try:
                                await _create_search_index(collection, model)
                                log.info(
                                    "vector_index_recreated",
                                    index=name,
                                    dimensions=settings.embedding_dim,
                                )
                            except Exception as create_exc:
                                log.warning(
                                    "vector_index_create_failed",
                                    index=name,
                                    error=str(create_exc),
                                )
                            return await _wait_until_queryable(collection, name, wait)
                else:
                    return await _wait_until_queryable(collection, name, wait)
            if idx.get("queryable") or idx.get("status") == "READY":
                return idx
            return await _wait_until_queryable(collection, name, wait)

    definition = _vector_definition(settings)
    model = SearchIndexModel(name=name, type="vectorSearch", definition=definition)
    try:
        await _create_search_index(collection, model)
        log.info("vector_index_created", index=name)
    except Exception as exc:
        # A concurrent creator may have won the race.
        log.warning("vector_index_create_failed", index=name, error=str(exc))
    return await _wait_until_queryable(collection, name, wait)


async def ensure_text_index(db, *, wait_seconds: int | None = None) -> dict[str, Any] | None:
    settings = get_settings()
    if not settings.hybrid_search_enabled:
        return None
    name = settings.text_index_name
    collection = db.chunks
    wait = settings.vector_index_wait_seconds if wait_seconds is None else wait_seconds
    try:
        existing = await _list_search_indexes(collection)
    except Exception as exc:
        log.warning("search_index_list_retry", index=name, error=str(exc))
        existing = []
    for idx in existing:
        if idx.get("name") == name:
            if not _text_has_fields(idx):
                try:
                    await _update_search_index(
                        collection, name, {"mappings": TEXT_MAPPINGS}
                    )
                    log.info("text_index_updated", index=name)
                except Exception as exc:
                    log.warning(
                        "text_index_update_failed", index=name, error=str(exc)
                    )
                else:
                    return await _wait_until_queryable(collection, name, wait)
            if idx.get("queryable") or idx.get("status") == "READY":
                return idx
            return await _wait_until_queryable(collection, name, wait)
    model = SearchIndexModel(
        name=name,
        type="search",
        definition={"mappings": TEXT_MAPPINGS},
    )
    try:
        await _create_search_index(collection, model)
        log.info("text_index_created", index=name)
    except Exception as exc:
        log.warning("text_index_create_failed", index=name, error=str(exc))
    return await _wait_until_queryable(collection, name, wait)


async def ensure_all_indexes(db) -> None:
    await ensure_regular_indexes(db)
    await ensure_vector_index(db)
    await ensure_text_index(db)


# ---------------------------------------------------------------------------
# Drug knowledge plane (separate database, default clinical_drugs).
# These helpers NEVER run against clinical_rag collections.
# ---------------------------------------------------------------------------

DRUG_VECTOR_FILTER_PATHS: list[str] = [
    "source",
    "drugId",
    "population",
    "sectionLabel",
    "evidenceClass",
    "reviewStatus",
]


def _drug_vector_definition(settings) -> dict[str, Any]:
    return {
        "fields": [
            {
                "type": "vector",
                "path": "embedding",
                "numDimensions": settings.embedding_dim,
                "similarity": "cosine",
            },
            *[
                {"type": "filter", "path": path}
                for path in DRUG_VECTOR_FILTER_PATHS
            ],
        ]
    }


DRUG_TEXT_FIELDS: dict[str, str] = {
    "text": "string",
    "canonicalName": "string",
    "conditionName": "string",
    # Filter fields are indexed as single tokens so exact filters match values
    # that contain separators (e.g. drug ids like "drug:warfarin").
    "drugId": "token",
    "source": "token",
    "sectionLabel": "token",
    "population": "token",
    "evidenceClass": "token",
    "reviewStatus": "token",
}


async def ensure_drug_regular_indexes(db) -> None:
    """Ordinary indexes inside the drug database only."""
    await db.drug_entities.create_index("drugId", unique=True)
    await db.drug_entities.create_index("normalizedName", unique=True)
    await db.drug_entities.create_index("synonymsNormalized")
    await db.drug_entities.create_index("identifiers.lexiDocumentId")
    await db.drug_entities.create_index("identifiers.lexiGlobalId")
    await db.drug_entities.create_index("identifiers.martId")
    await db.drug_products.create_index("productId", unique=True)
    await db.drug_products.create_index("canonicalDrugId")
    await db.drug_monographs.create_index(
        [("drugId", 1), ("source", 1), ("sourceDocId", 1)], unique=True
    )
    await db.drug_monographs.create_index("source")
    await db.drug_section_chunks.create_index(
        [("source", 1), ("drugId", 1), ("sectionLabel", 1)]
    )
    await db.drug_section_chunks.create_index(
        [("sourceDocId", 1), ("sectionLabel", 1), ("chunkIndex", 1)]
    )
    await db.drug_dose_rules.create_index("ruleId", unique=True)
    await db.drug_dose_rules.create_index([("drugId", 1), ("review.status", 1)])
    await db.drug_interactions.create_index("interactionId", unique=True)
    # Unordered pair lookup: both directions are indexed for symmetric queries.
    await db.drug_interactions.create_index([("objectDrugId", 1), ("precipitantDrugId", 1)])
    await db.drug_interactions.create_index([("precipitantDrugId", 1), ("objectDrugId", 1)])
    await db.drug_interactions.create_index("pairKey")
    await db.disease_plans.create_index("conditionId", unique=True)
    await db.disease_plans.create_index("name")
    await db.drug_calculators_meta.create_index("calculatorId", unique=True)


def _text_field_types(idx: dict[str, Any]) -> dict[str, str]:
    """Mapping types declared by an existing Atlas Search index ({} if unknown)."""
    mappings = _index_definition(idx).get("mappings")
    fields = mappings.get("fields") if isinstance(mappings, dict) else None
    if not isinstance(fields, dict):
        return {}
    return {
        str(name): str(spec.get("type") if isinstance(spec, dict) else "")
        for name, spec in fields.items()
    }


async def _ensure_drug_search_index(
    db,
    *,
    name: str,
    index_type: str,
    definition: dict[str, Any],
    wait_seconds: int,
) -> dict[str, Any]:
    collection = db.drug_section_chunks
    try:
        existing = await _list_search_indexes(collection)
    except Exception as exc:
        log.warning("drug_search_index_list_retry", index=name, error=str(exc))
        existing = []
    for idx in existing:
        if idx.get("name") == name:
            if idx.get("queryable") or idx.get("status") == "READY":
                return idx
            return await _wait_until_queryable(collection, name, wait_seconds)
    model = SearchIndexModel(name=name, type=index_type, definition=definition)
    try:
        await _create_search_index(collection, model)
        log.info("drug_search_index_created", index=name)
    except Exception as exc:
        log.warning("drug_search_index_create_failed", index=name, error=str(exc))
    return await _wait_until_queryable(collection, name, wait_seconds)


async def ensure_drug_vector_index(db, *, wait_seconds: int | None = None) -> dict[str, Any]:
    settings = get_settings()
    wait = wait_seconds or settings.vector_index_wait_seconds
    return await _ensure_drug_search_index(
        db,
        name=settings.drug_section_vector_index_name,
        index_type="vectorSearch",
        definition=_drug_vector_definition(settings),
        wait_seconds=wait,
    )


async def ensure_drug_text_index(db, *, wait_seconds: int | None = None) -> dict[str, Any] | None:
    settings = get_settings()
    if not settings.hybrid_search_enabled:
        return None
    wait = wait_seconds or settings.vector_index_wait_seconds
    definition = {
        "mappings": {
            "dynamic": False,
            "fields": {name: {"type": kind} for name, kind in DRUG_TEXT_FIELDS.items()},
        }
    }
    idx = await _ensure_drug_search_index(
        db,
        name=settings.drug_section_text_index_name,
        index_type="search",
        definition=definition,
        wait_seconds=wait,
    )
    current = _text_field_types(idx) if isinstance(idx, dict) else {}
    if current and any(
        current.get(name) != kind for name, kind in DRUG_TEXT_FIELDS.items()
    ):
        try:
            await _update_search_index(
                db.drug_section_chunks, settings.drug_section_text_index_name, definition
            )
            log.info("drug_text_index_updated", index=settings.drug_section_text_index_name)
            return await _wait_until_queryable(
                db.drug_section_chunks, settings.drug_section_text_index_name, wait
            )
        except Exception as exc:
            log.warning("drug_text_index_update_failed", error=str(exc))
    return idx


async def ensure_all_drug_indexes(db) -> None:
    await ensure_drug_regular_indexes(db)
    await ensure_drug_vector_index(db)
    await ensure_drug_text_index(db)
