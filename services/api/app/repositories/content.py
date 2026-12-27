"""Documents, pages, chunks, configs, rules and test-case persistence."""
from __future__ import annotations

import hashlib
from typing import Any

from bson import ObjectId
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import DuplicateKeyError

from app.core.errors import Conflict
from app.rag import chunker
from app.repositories.common import new_id, now


def chunk_object_id(value: str) -> Any:
    """Chunk IDs are BSON ObjectIds; API paths carry their string form."""
    if isinstance(value, ObjectId):
        return value
    try:
        return ObjectId(value)
    except Exception:
        return value


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------
async def create_document(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    file_name: str,
    storage_key: str,
    mime_type: str,
    size: int,
    uploaded_by: str,
    society: str | None = None,
    year: int | None = None,
    guideline_status: str = "final",
    document_type: str = "guideline",
    version: str | None = None,
    publication_date: Any | None = None,
) -> dict[str, Any]:
    document = {
        "_id": new_id(),
        "workspaceId": workspace_id,
        "fileName": file_name,
        "storageKey": storage_key,
        "mimeType": mime_type,
        "size": size,
        "status": "uploaded",
        "pageCount": None,
        "society": society or "",
        "year": year,
        "guidelineStatus": "draft" if guideline_status == "draft" else "final",
        "documentType": document_type,
        "version": version or "",
        "publicationDate": publication_date,
        "supersedes": None,
        "supersededBy": None,
        "superseded": False,
        "uploadedBy": uploaded_by,
        "createdAt": now(),
        "updatedAt": now(),
    }
    await db.documents.insert_one(document)
    return document


async def get_document(
    db: AsyncDatabase, workspace_id: str, document_id: str
) -> dict[str, Any] | None:
    return await db.documents.find_one(
        {"_id": document_id, "workspaceId": workspace_id}
    )


async def list_documents(
    db: AsyncDatabase, workspace_id: str, *, limit: int = 50, offset: int = 0
) -> tuple[list[dict[str, Any]], int]:
    query = {"workspaceId": workspace_id}
    total = await db.documents.count_documents(query)
    items = (
        await db.documents.find(query)
        .sort("createdAt", -1)
        .skip(offset)
        .limit(limit)
        .to_list(length=limit)
    )
    return items, total


async def update_document_metadata(
    db: AsyncDatabase,
    workspace_id: str,
    document_id: str,
    *,
    title: str | None = None,
    society: str | None = None,
    year: int | None = None,
    guideline_status: str | None = None,
    document_type: str | None = None,
    version: str | None = None,
    publication_date: Any | None = None,
) -> None:
    fields: dict[str, Any] = {"updatedAt": now()}
    if title is not None:
        fields["title"] = title
    if society is not None:
        fields["society"] = society
    if year is not None:
        fields["year"] = year
    if version is not None:
        fields["version"] = version
    if publication_date is not None:
        fields["publicationDate"] = publication_date
    chunk_fields: dict[str, Any] = {}
    if society is not None:
        chunk_fields["society"] = society
    if year is not None:
        chunk_fields["year"] = year
    if version is not None:
        chunk_fields["version"] = version
    if publication_date is not None:
        chunk_fields["publicationDate"] = publication_date
    if guideline_status is not None:
        fields["guidelineStatus"] = (
            "draft" if guideline_status == "draft" else "final"
        )
        chunk_fields["guidelineStatus"] = fields["guidelineStatus"]
    if document_type is not None:
        fields["documentType"] = document_type
        chunk_fields["documentType"] = document_type
    if chunk_fields:
        # Keep citation metadata and vector filters consistent with document metadata.
        await db.chunks.update_many(
            {"workspaceId": workspace_id, "documentId": document_id},
            {"$set": chunk_fields},
        )
    await db.documents.update_one(
        {"_id": document_id, "workspaceId": workspace_id}, {"$set": fields}
    )


async def link_supersession(
    db: AsyncDatabase,
    workspace_id: str,
    *,
    document_id: str,
    supersedes_id: str,
) -> None:
    """Point a new guideline at the one it replaces and retire the old one."""
    timestamp = now()
    await db.documents.update_one(
        {"_id": document_id, "workspaceId": workspace_id},
        {"$set": {"supersedes": supersedes_id, "updatedAt": timestamp}},
    )
    await db.documents.update_one(
        {"_id": supersedes_id, "workspaceId": workspace_id},
        {
            "$set": {
                "supersededBy": document_id,
                "superseded": True,
                "updatedAt": timestamp,
            }
        },
    )
    # Exclude the retired guideline from existing vector/text queries without
    # waiting for an Atlas index rebuild.
    await db.chunks.update_many(
        {"workspaceId": workspace_id, "documentId": supersedes_id},
        {"$set": {"superseded": True, "indexStatus": "superseded"}},
    )


async def set_document_status(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    document_id: str,
    status: str,
    **extra: Any,
) -> None:
    fields = {"status": status, "updatedAt": now(), **extra}
    await db.documents.update_one(
        {"_id": document_id, "workspaceId": workspace_id}, {"$set": fields}
    )


async def set_document_profile(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    document_id: str,
    profile: dict[str, Any],
    plan: dict[str, Any],
    source: str,
) -> None:
    await db.documents.update_one(
        {"_id": document_id, "workspaceId": workspace_id},
        {
            "$set": {
                "documentProfile": profile,
                "chunkingPlan": plan,
                "planSource": source,
                "profileUpdatedAt": now(),
                "updatedAt": now(),
            }
        },
    )


async def mark_profile_stale(
    db: AsyncDatabase, *, workspace_id: str, document_id: str, error: str
) -> None:
    """Keep the last successful LLM profile but record that re-profiling failed."""
    await db.documents.update_one(
        {"_id": document_id, "workspaceId": workspace_id},
        {
            "$set": {
                "documentProfile.profileStale": True,
                "documentProfile.profileError": error[:500],
                "documentProfile.profileCheckedAt": now(),
                "updatedAt": now(),
            }
        },
    )


async def mark_index_failure(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    document_id: str,
    error: str,
    retryable: bool,
) -> None:
    await db.documents.update_one(
        {"_id": document_id, "workspaceId": workspace_id},
        {
            "$set": {
                "indexError": error[:500],
                "indexErrorRetryable": retryable,
                "indexErrorAt": now(),
                "updatedAt": now(),
            }
        },
    )


async def clear_index_failure(
    db: AsyncDatabase, *, workspace_id: str, document_id: str
) -> None:
    await db.documents.update_one(
        {"_id": document_id, "workspaceId": workspace_id},
        {
            "$unset": {"indexError": "", "indexErrorRetryable": "", "indexErrorAt": ""},
            "$set": {"updatedAt": now()},
        },
    )


async def set_chunk_qa(
    db: AsyncDatabase, *, workspace_id: str, document_id: str, qa: dict[str, Any]
) -> None:
    await db.documents.update_one(
        {"_id": document_id, "workspaceId": workspace_id},
        {"$set": {"chunkQA": qa, "chunkQAUpdatedAt": now(), "updatedAt": now()}},
    )


async def set_active_chunker_version(
    db: AsyncDatabase, *, workspace_id: str, document_id: str, version: str
) -> None:
    """Record which chunker generation retrieval may use for this document."""
    await db.documents.update_one(
        {"_id": document_id, "workspaceId": workspace_id},
        {"$set": {"activeChunkerVersion": version, "updatedAt": now()}},
    )


async def delete_document(db: AsyncDatabase, workspace_id: str, document_id: str) -> None:
    await db.chunks.delete_many({"workspaceId": workspace_id, "documentId": document_id})
    await db.document_pages.delete_many(
        {"workspaceId": workspace_id, "documentId": document_id}
    )
    await db.document_glossaries.delete_one(
        {"_id": document_id, "workspaceId": workspace_id}
    )
    await db.documents.delete_one({"_id": document_id, "workspaceId": workspace_id})


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
async def replace_pages(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    document_id: str,
    pages: list[dict[str, Any]],
) -> int:
    await db.document_pages.delete_many(
        {"workspaceId": workspace_id, "documentId": document_id}
    )
    if not pages:
        return 0
    docs = [
        {
            "_id": new_id(),
            "workspaceId": workspace_id,
            "documentId": document_id,
            "page": int(page["page"]),
            "text": page["text"],
            "blocks": page.get("blocks") or [],
            "tables": page.get("tables") or [],
            "figures": page.get("figures") or {},
            "width": page.get("width"),
            "height": page.get("height"),
        }
        for page in pages
    ]
    await db.document_pages.insert_many(docs)
    return len(docs)


async def list_pages(
    db: AsyncDatabase, workspace_id: str, document_id: str
) -> list[dict[str, Any]]:
    return (
        await db.document_pages.find(
            {"workspaceId": workspace_id, "documentId": document_id}
        )
        .sort("page", 1)
        .to_list(length=None)
    )


async def get_page(
    db: AsyncDatabase, workspace_id: str, document_id: str, page: int
) -> dict[str, Any] | None:
    return await db.document_pages.find_one(
        {"workspaceId": workspace_id, "documentId": document_id, "page": int(page)}
    )


# ---------------------------------------------------------------------------
# Chunks
# ---------------------------------------------------------------------------
async def delete_chunks_for_document(
    db: AsyncDatabase, workspace_id: str, document_id: str
) -> None:
    await db.chunks.delete_many(
        {"workspaceId": workspace_id, "documentId": document_id}
    )


async def all_chunks_for_document(
    db: AsyncDatabase, workspace_id: str, document_id: str
) -> list[dict[str, Any]]:
    return (
        await db.chunks.find(
            {"workspaceId": workspace_id, "documentId": document_id}
        )
        .sort("chunkIndex", 1)
        .to_list(length=None)
    )


async def insert_chunks(db: AsyncDatabase, chunks: list[dict[str, Any]]) -> int:
    if not chunks:
        return 0
    await db.chunks.insert_many(chunks)
    return len(chunks)


async def list_chunks(
    db: AsyncDatabase,
    workspace_id: str,
    *,
    document_id: str | None = None,
    status: str | None = None,
    index_status: str | None = None,
    page: int | None = None,
    limit: int = 100,
    offset: int = 0,
    include_parents: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    query: dict[str, Any] = {"workspaceId": workspace_id}
    if document_id:
        query["documentId"] = document_id
    if status:
        query["status"] = status
    else:
        query["status"] = {"$ne": "deleted"}
    if index_status:
        query["indexStatus"] = index_status
    if page is not None:
        query["page"] = int(page)
    if not include_parents:
        # Parent context chunks are fetched by parentId, not reviewed or
        # embedded; keep them out of the reviewer-facing listing by default.
        query["unitType"] = {"$ne": "parent"}
    total = await db.chunks.count_documents(query)
    items = (
        await db.chunks.find(query)
        .sort([("documentId", 1), ("chunkIndex", 1)])
        .skip(offset)
        .limit(limit)
        .to_list(length=limit)
    )
    return items, total


async def get_chunk(
    db: AsyncDatabase, workspace_id: str, chunk_id: str
) -> dict[str, Any] | None:
    return await db.chunks.find_one(
        {"_id": chunk_object_id(chunk_id), "workspaceId": workspace_id}
    )


async def update_chunk(
    db: AsyncDatabase,
    workspace_id: str,
    chunk_id: str,
    fields: dict[str, Any],
    reviewed_by: str | None = None,
) -> None:
    set_fields = {**fields, "reviewedAt": now()}
    if reviewed_by:
        set_fields["reviewedBy"] = reviewed_by
    update: dict[str, Any] = {"$set": set_fields}
    text = fields.get("text")
    if text is not None:
        update["$set"]["contentHash"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        update["$set"]["indexStatus"] = "not_indexed"
        update.setdefault("$unset", {}).update({"embedding": "", "indexedAt": ""})
    new_status = fields.get("status")
    if new_status and new_status != "accepted":
        # Rejected, pending or archived chunks must not remain searchable.
        update["$set"]["indexStatus"] = "not_indexed"
        update.setdefault("$unset", {}).update({"embedding": "", "indexedAt": ""})
    if new_status in {"pending", "accepted", "rejected"}:
        update.setdefault("$unset", {}).update(
            {"deletedAt": "", "deletedBy": ""}
        )
    await db.chunks.update_one(
        {"_id": chunk_object_id(chunk_id), "workspaceId": workspace_id}, update
    )


async def soft_delete_chunk(
    db: AsyncDatabase,
    workspace_id: str,
    chunk_id: str,
    deleted_by: str,
) -> bool:
    result = await db.chunks.update_one(
        {"_id": chunk_object_id(chunk_id), "workspaceId": workspace_id},
        {
            "$set": {
                "status": "deleted",
                "deletedAt": now(),
                "deletedBy": deleted_by,
                "indexStatus": "not_indexed",
            },
            "$unset": {"embedding": "", "indexedAt": ""},
        },
    )
    return bool(result.modified_count)


async def bulk_accept(
    db: AsyncDatabase,
    workspace_id: str,
    *,
    document_id: str | None = None,
    reviewed_by: str | None = None,
) -> int:
    query: dict[str, Any] = {"workspaceId": workspace_id, "status": "pending"}
    if document_id:
        query["documentId"] = document_id
    result = await db.chunks.update_many(
        query,
        {
            "$set": {
                "status": "accepted",
                "reviewedAt": now(),
                "reviewedBy": reviewed_by,
            }
        },
    )
    return int(result.modified_count)


async def merge_chunks(
    db: AsyncDatabase, workspace_id: str, chunk_ids: list[str], reviewer_id: str
) -> dict[str, Any] | None:
    object_ids = [chunk_object_id(chunk_id) for chunk_id in chunk_ids]
    chunks = (
        await db.chunks.find({"_id": {"$in": object_ids}, "workspaceId": workspace_id})
        .sort("chunkIndex", 1)
        .to_list(length=None)
    )
    if len(chunks) < 2:
        return None
    document_id = chunks[0]["documentId"]
    if any(c["documentId"] != document_id for c in chunks):
        return None
    last = await db.chunks.find(
        {"workspaceId": workspace_id, "documentId": document_id}
    ).sort("chunkIndex", -1).limit(1).to_list(length=1)
    next_index = (last[0]["chunkIndex"] + 1) if last else 0
    merged_text = "\n\n".join(c["text"] for c in chunks)
    merged_version = (
        chunks[0].get("chunkerVersion") or chunker.CHUNKER_VERSION
    )
    merged_pages = [
        int(c.get("page") or 0) for c in chunks if c.get("page") is not None
    ]
    merged = {
        "_id": new_id(),
        "workspaceId": workspace_id,
        "documentId": document_id,
        "page": chunks[0]["page"],
        "section": chunks[0].get("section"),
        "text": merged_text,
        "contextHeader": chunks[0].get("contextHeader") or "",
        "semantic": "",
        # A reviewer-merged chunk inherits the generation of its sources so
        # the document's active chunker filter still returns it.
        "chunkerVersion": merged_version,
        "unitType": "merged",
        "parentId": None,
        "sectionPath": list(chunks[0].get("sectionPath") or []),
        "pageStart": min(merged_pages) if merged_pages else chunks[0]["page"],
        "pageEnd": max(merged_pages) if merged_pages else chunks[0]["page"],
        "bboxes": [
            bbox for c in chunks for bbox in (c.get("bboxes") or [])
        ][:80],
        "boundaryReason": "merge",
        "flags": {},
        "chunkIndex": next_index,
        "status": "accepted",
        "strength": chunks[0].get("strength", ""),
        "population": chunks[0].get("population", ""),
        "society": chunks[0].get("society", ""),
        "year": chunks[0].get("year"),
        "guidelineStatus": chunks[0].get("guidelineStatus", "final"),
        "metadata": {"mergedFrom": chunk_ids},
        "contentHash": hashlib.sha256(
            merged_text.encode("utf-8")
        ).hexdigest(),
        "embeddingText": (
            (chunks[0].get("contextHeader") or "")
            + ("\n" if chunks[0].get("contextHeader") else "")
            + merged_text
        ),
        "indexStatus": "not_indexed",
        "reviewedBy": reviewer_id,
        "reviewedAt": now(),
        "createdAt": now(),
    }
    await db.chunks.insert_one(merged)
    await db.chunks.update_many(
        {
            "workspaceId": workspace_id,
            "_id": {"$in": [c["_id"] for c in chunks]},
        },
        {
            "$set": {
                "status": "rejected",
                "indexStatus": "not_indexed",
                "reviewedAt": now(),
                "reviewedBy": reviewer_id,
            },
            "$unset": {"embedding": "", "indexedAt": ""},
        },
    )
    return merged


async def chunk_stats(
    db: AsyncDatabase, workspace_id: str, document_ids: list[str]
) -> dict[str, dict[str, int]]:
    """Return per-document chunk counts without loading the chunks.

    Reviewer-facing totals exclude parent context units (stored for expansion,
    never reviewed/embedded); parent units are reported separately. ``toIndex``
    counts only accepted, evidence-eligible, embeddable chunks still lacking an
    embedding; non-evidence units excluded by policy are reported as
    ``excluded`` rather than "to index".
    """
    if not document_ids:
        return {}
    parent = {"$eq": ["$unitType", "parent"]}
    non_parent = {"$ne": ["$unitType", "parent"]}
    not_deleted = {"$ne": ["$status", "deleted"]}
    pipeline: list[dict[str, Any]] = [
        {"$match": {"workspaceId": workspace_id, "documentId": {"$in": document_ids}}},
        {
            "$group": {
                "_id": "$documentId",
                "total": {
                    "$sum": {
                        "$cond": [
                            {"$and": [non_parent, not_deleted]},
                            1,
                            0,
                        ]
                    }
                },
                "deleted": {
                    "$sum": {
                        "$cond": [
                            {"$and": [non_parent, {"$eq": ["$status", "deleted"]}]},
                            1,
                            0,
                        ]
                    }
                },
                "pending": {
                    "$sum": {
                        "$cond": [
                            {"$and": [non_parent, {"$eq": ["$status", "pending"]}]},
                            1,
                            0,
                        ]
                    }
                },
                "accepted": {
                    "$sum": {
                        "$cond": [
                            {"$and": [non_parent, {"$eq": ["$status", "accepted"]}]},
                            1,
                            0,
                        ]
                    }
                },
                "rejected": {
                    "$sum": {
                        "$cond": [
                            {"$and": [non_parent, {"$eq": ["$status", "rejected"]}]},
                            1,
                            0,
                        ]
                    }
                },
                "indexed": {
                    "$sum": {
                        "$cond": [
                            {"$and": [non_parent, {"$eq": ["$indexStatus", "indexed"]}]},
                            1,
                            0,
                        ]
                    }
                },
                "acceptedIndexed": {
                    "$sum": {
                        "$cond": [
                            {
                                "$and": [
                                    non_parent,
                                    {"$eq": ["$status", "accepted"]},
                                    {"$eq": ["$indexStatus", "indexed"]},
                                ]
                            },
                            1,
                            0,
                        ]
                    }
                },
                "toIndex": {
                    "$sum": {
                        "$cond": [
                            {
                                "$and": [
                                    non_parent,
                                    {"$eq": ["$status", "accepted"]},
                                    {"$eq": ["$evidenceEligible", True]},
                                    {"$ne": ["$embed", False]},
                                    {"$ne": ["$indexStatus", "indexed"]},
                                ]
                            },
                            1,
                            0,
                        ]
                    }
                },
                "excluded": {
                    "$sum": {
                        "$cond": [
                            {
                                "$and": [
                                    non_parent,
                                    not_deleted,
                                    {"$eq": ["$evidenceEligible", False]},
                                ]
                            },
                            1,
                            0,
                        ]
                    }
                },
                "parents": {
                    "$sum": {
                        "$cond": [
                            {"$and": [parent, not_deleted]},
                            1,
                            0,
                        ]
                    }
                },
                "failed": {
                    "$sum": {
                        "$cond": [
                            {"$and": [non_parent, {"$eq": ["$indexStatus", "failed"]}]},
                            1,
                            0,
                        ]
                    }
                },
            }
        },
        {
            "$addFields": {
                # Legacy field kept for older clients; now only true indexable work.
                "acceptedNotIndexed": "$toIndex"
            }
        },
    ]
    cursor = await db.chunks.aggregate(pipeline)
    rows = await cursor.to_list(length=None)
    return {
        str(row["_id"]): {k: int(v) for k, v in row.items() if k != "_id"}
        for row in rows
    }


async def accepted_chunks(
    db: AsyncDatabase, workspace_id: str, document_id: str
) -> list[dict[str, Any]]:
    return (
        await db.chunks.find(
            {
                "workspaceId": workspace_id,
                "documentId": document_id,
                "status": "accepted",
            }
        )
        .sort("chunkIndex", 1)
        .to_list(length=None)
    )


async def semantic_eligible_chunks(
    db: AsyncDatabase, workspace_id: str, document_id: str
) -> list[dict[str, Any]]:
    """Evidence, non-parent, non-deleted chunks eligible for semantic enrichment."""
    return (
        await db.chunks.find(
            {
                "workspaceId": workspace_id,
                "documentId": document_id,
                "unitType": {"$ne": "parent"},
                "evidenceEligible": True,
                "status": {"$nin": ["deleted", "rejected"]},
            }
        )
        .sort("chunkIndex", 1)
        .to_list(length=None)
    )


async def update_chunk_semantics(
    db: AsyncDatabase,
    *,
    workspace_id: str,
    chunk_id: str,
    status: str,
    semantic: str | None = None,
    population: str | None = None,
    error: str | None = None,
) -> None:
    """Update only semantic fields; never touches verbatim text or embeddings."""
    fields: dict[str, Any] = {
        "semanticStatus": status,
        "semanticUpdatedAt": now(),
        "semanticError": error[:300] if error else None,
    }
    if semantic is not None:
        fields["semantic"] = semantic
    if population:
        fields["population"] = population
    await db.chunks.update_one(
        {"_id": chunk_object_id(chunk_id), "workspaceId": workspace_id},
        {"$set": fields},
    )


async def clear_pending_semantics(
    db: AsyncDatabase, *, workspace_id: str, document_id: str
) -> int:
    """Remove ``pending`` semantic status left behind by a canceled/disabled run.

    Chunks that already have a stored ``semantic`` text keep it; unsetting the
    status only stops the UI from showing a perpetual ``[pending]`` badge.
    """
    result = await db.chunks.update_many(
        {
            "workspaceId": workspace_id,
            "documentId": document_id,
            "semanticStatus": "pending",
        },
        {"$unset": {"semanticStatus": "", "semanticError": ""}},
    )
    return int(getattr(result, "matched_count", 0) or 0)


async def update_chunk_index(
    db: AsyncDatabase, *, workspace_id: str, chunk_id: str, fields: dict[str, Any]
) -> None:
    await db.chunks.update_one(
        {"_id": chunk_id, "workspaceId": workspace_id}, {"$set": fields}
    )


# ---------------------------------------------------------------------------
# Config versions
# ---------------------------------------------------------------------------
async def get_published_config(db: AsyncDatabase, workspace_id: str) -> dict[str, Any] | None:
    return await db.configs.find_one(
        {"workspaceId": workspace_id, "status": "published"},
        sort=[("version", -1)],
    )


async def list_configs(db: AsyncDatabase, workspace_id: str) -> list[dict[str, Any]]:
    return (
        await db.configs.find({"workspaceId": workspace_id})
        .sort("version", -1)
        .to_list(length=None)
    )


async def create_config_draft(
    db: AsyncDatabase,
    workspace_id: str,
    config: dict[str, Any],
    created_by: str,
) -> dict[str, Any]:
    last = await db.configs.find({"workspaceId": workspace_id}).sort("version", -1).limit(1).to_list(length=1)
    version = (last[0]["version"] + 1) if last else 1
    doc = {
        "_id": new_id(),
        "workspaceId": workspace_id,
        "version": version,
        "status": "draft",
        "config": config,
        "createdBy": created_by,
        "createdAt": now(),
        "publishedAt": None,
    }
    await db.configs.insert_one(doc)
    return doc


async def ensure_default_config(
    db: AsyncDatabase,
    workspace_id: str,
    default_config: dict[str, Any],
    created_by: str,
) -> dict[str, Any]:
    existing = await get_published_config(db, workspace_id)
    if existing:
        return existing
    doc = {
        "_id": new_id(),
        "workspaceId": workspace_id,
        "version": 1,
        "status": "published",
        "config": default_config,
        "createdBy": created_by,
        "createdAt": now(),
        "publishedAt": now(),
    }
    await db.configs.insert_one(doc)
    return doc


async def publish_config(
    db: AsyncDatabase,
    workspace_id: str,
    config_id: str,
    expected_published_id: str | None = None,
) -> dict[str, Any] | None:
    target = await db.configs.find_one({"_id": config_id, "workspaceId": workspace_id})
    if not target:
        return None
    if target.get("status") == "published":
        return target
    current = await get_published_config(db, workspace_id)
    current_id = current.get("_id") if current else None
    if expected_published_id is not None and current_id != expected_published_id:
        raise Conflict(
            "The published configuration changed since it was loaded. Reload and retry."
        )
    if current_id:
        archived = await db.configs.update_one(
            {"_id": current_id, "workspaceId": workspace_id, "status": "published"},
            {"$set": {"status": "archived"}},
        )
        if archived.modified_count == 0:
            raise Conflict(
                "Another publish is in progress for this workspace. Reload and retry."
            )
    try:
        await db.configs.update_one(
            {"_id": config_id, "workspaceId": workspace_id},
            {"$set": {"status": "published", "publishedAt": now()}},
        )
    except DuplicateKeyError as exc:
        raise Conflict(
            "Another publish is in progress for this workspace. Reload and retry."
        ) from exc
    return await db.configs.find_one(
        {"_id": config_id, "workspaceId": workspace_id}
    )


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------
async def list_rules(db: AsyncDatabase, workspace_id: str) -> list[dict[str, Any]]:
    return await db.rules.find({"workspaceId": workspace_id}).sort("createdAt", 1).to_list(length=None)


async def create_rule(
    db: AsyncDatabase, workspace_id: str, rule: dict[str, Any]
) -> dict[str, Any]:
    doc = {
        "_id": new_id(),
        "workspaceId": workspace_id,
        "ruleId": rule["ruleId"],
        "title": rule["title"],
        "drugClasses": rule.get("drugClasses", []),
        "appliesWhen": rule.get("appliesWhen", {"any": []}),
        "level": rule.get("level", "individual_review"),
        "message": rule.get("message", ""),
        "caveat": rule.get("caveat", ""),
        "sources": rule.get("sources", []),
        "linkTerms": rule.get("linkTerms", ""),
        "caseLevel": bool(rule.get("caseLevel", False)),
        "reviewedBy": None,
        "reviewedAt": None,
        "createdAt": now(),
        "updatedAt": now(),
    }
    await db.rules.insert_one(doc)
    return doc


async def update_rule(
    db: AsyncDatabase, workspace_id: str, rule_id: str, fields: dict[str, Any]
) -> None:
    allowed = {
        key: value
        for key, value in fields.items()
        if key
        in {
            "title",
            "drugClasses",
            "appliesWhen",
            "level",
            "message",
            "caveat",
            "sources",
            "linkTerms",
            "caseLevel",
        }
    }
    if not allowed:
        return
    allowed["updatedAt"] = now()
    await db.rules.update_one(
        {"_id": rule_id, "workspaceId": workspace_id}, {"$set": allowed}
    )


async def delete_rule(db: AsyncDatabase, workspace_id: str, rule_id: str) -> None:
    await db.rules.delete_one({"_id": rule_id, "workspaceId": workspace_id})


async def seed_rules(
    db: AsyncDatabase, workspace_id: str, rules: list[dict[str, Any]]
) -> int:
    if not rules:
        return 0
    count = 0
    for rule in rules:
        existing = await db.rules.find_one(
            {"workspaceId": workspace_id, "ruleId": rule["id"]}
        )
        if existing:
            continue
        await db.rules.insert_one(
            {
                "_id": new_id(),
                "workspaceId": workspace_id,
                "ruleId": rule["id"],
                "title": rule["title"],
                "drugClasses": rule.get("drug_classes", []),
                "appliesWhen": rule.get("applies_when", {"any": []}),
                "level": rule.get("level", "individual_review"),
                "message": rule.get("message", ""),
                "caveat": rule.get("caveat", ""),
                "sources": rule.get("sources", []),
                "linkTerms": rule.get("link_terms", ""),
                "caseLevel": bool(rule.get("case_level", False)),
                "reviewedBy": None,
                "reviewedAt": None,
                "createdAt": now(),
                "updatedAt": now(),
            }
        )
        count += 1
    return count


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------
async def list_test_cases(db: AsyncDatabase, workspace_id: str) -> list[dict[str, Any]]:
    return await db.test_cases.find({"workspaceId": workspace_id}).sort("createdAt", 1).to_list(length=None)


async def create_test_case(
    db: AsyncDatabase, workspace_id: str, *, name: str, input_text: str, expected: Any
) -> dict[str, Any]:
    doc = {
        "_id": new_id(),
        "workspaceId": workspace_id,
        "name": name,
        "inputText": input_text,
        "expected": expected,
        "lastRun": None,
        "createdAt": now(),
    }
    await db.test_cases.insert_one(doc)
    return doc


async def update_test_case(
    db: AsyncDatabase, workspace_id: str, test_id: str, fields: dict[str, Any]
) -> None:
    allowed = {k: v for k, v in fields.items() if k in {"name", "inputText", "expected"}}
    if allowed:
        await db.test_cases.update_one(
            {"_id": test_id, "workspaceId": workspace_id}, {"$set": allowed}
        )


async def get_test_case(
    db: AsyncDatabase, workspace_id: str, test_id: str
) -> dict[str, Any] | None:
    return await db.test_cases.find_one({"_id": test_id, "workspaceId": workspace_id})


async def delete_test_case(
    db: AsyncDatabase, workspace_id: str, test_id: str
) -> None:
    await db.test_cases.delete_one({"_id": test_id, "workspaceId": workspace_id})


async def record_test_run(
    db: AsyncDatabase, *, workspace_id: str, test_id: str, result: dict[str, Any]
) -> None:
    await db.test_cases.update_one(
        {"_id": test_id, "workspaceId": workspace_id},
        {"$set": {"lastRun": result, "lastRunAt": now()}},
    )
