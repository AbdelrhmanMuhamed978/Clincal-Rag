"""Atlas Local integration test for evidence-eligibility filtering (Task 3).

Runs against the throwaway Atlas Local instance in the CI integration job
(fake inference on COLAB_BASE_URL). It verifies the contract that replaces
``$ne`` matching of missing fields:

1. A legacy chunk with no ``evidenceEligible`` field is backfilled to
   ``evidenceEligible=true`` / ``nonEvidenceType=null`` by
   ``scripts/evidence_backfill.py`` (dry-run plan printed, rollback manifest
   written).
2. After backfill, under ``NON_EVIDENCE_POLICY=exclude`` the legacy chunk is
   returned by Atlas Vector Search, Atlas Search (text/BM25) and the combined
   ``AtlasRetriever.retrieve`` path.
3. A chunk explicitly labelled ``evidenceEligible=false`` (non-evidence, type
   ``toc``) is returned by neither vector search nor text search nor retrieve,
   even though its text matches the query terms.

This script is safe to run repeatedly: it uses a unique workspace/document id
and deletes its own rows afterwards.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

# Default policy under test must be "exclude" before app settings are imported.
os.environ.setdefault("NON_EVIDENCE_POLICY", "exclude")

import evidence_backfill  # noqa: E402
import pymongo  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.db.mongo import close_client, get_db  # noqa: E402
from app.services.analysis import (  # noqa: E402
    AtlasRetriever,
    _resolved_non_evidence_policy,
)
from app.services.inference import InferenceService  # noqa: E402

QUERY = "norepinephrine septic shock"


def _fail(message: str) -> None:
    print(f"FAIL {message}")
    raise SystemExit(1)


def _ok(message: str) -> None:
    print(f"OK   {message}")


def _chunk(
    *,
    chunk_id: str,
    workspace_id: str,
    document_id: str,
    chunk_index: int,
    text: str,
    embedding: list[float],
    model: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "_id": chunk_id,
        "workspaceId": workspace_id,
        "documentId": document_id,
        "chunkIndex": chunk_index,
        "status": "accepted",
        "text": text,
        "section": "Septic shock",
        "title": "Septic shock",
        "page": 1,
        "indexStatus": "indexed",
        "guidelineStatus": "final",
        "unitType": "rec",
        "chunkerVersion": "3",
        "superseded": False,
        "embedding": embedding,
        "embeddingModel": model,
        "embeddingDim": len(embedding),
        "metadata": {},
    }
    if extra:
        doc.update(extra)
    return doc


async def _run(args: argparse.Namespace) -> int:
    settings = get_settings()
    policy = _resolved_non_evidence_policy()
    if policy != "exclude":
        _fail(f"expected NON_EVIDENCE_POLICY=exclude for this test, got {policy!r}")

    tag = uuid.uuid4().hex[:10]
    workspace_id = f"ws-evidence-it-{tag}"
    document_id = f"doc-evidence-it-{tag}"
    legacy_id = f"legacy-{tag}"
    toc_id = f"toc-{tag}"

    sync_client = pymongo.MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=5000)
    db = get_db()
    inference = InferenceService()
    retriever = AtlasRetriever(
        db=db,
        inference=inference,
        workspace_id=workspace_id,
        include_draft=False,
        min_score=0.0,
        top_k=10,
        num_candidates=100,
        candidate_limit=50,
    )

    try:
        vectors = await inference.embed(
            [QUERY],
            mode="query",
            embedder_id=getattr(settings, "embedding_profile", None),
        )
        if not vectors:
            _fail("inference returned no embedding")
        embedding = vectors[0]
        model = settings.embedding_model

        await db.documents.insert_one(
            {
                "_id": document_id,
                "workspaceId": workspace_id,
                "fileName": "evidence-integration.pdf",
                "status": "indexed",
                "activeChunkerVersion": "3",
            }
        )
        await db.chunks.insert_many(
            [
                _chunk(
                    chunk_id=legacy_id,
                    workspace_id=workspace_id,
                    document_id=document_id,
                    chunk_index=0,
                    text=(
                        "Legacy recommendation: norepinephrine is first-line for "
                        "septic shock."
                    ),
                    embedding=embedding,
                    model=model,
                    # No evidenceEligible / nonEvidenceType: pre-Task-3 chunk.
                ),
                _chunk(
                    chunk_id=toc_id,
                    workspace_id=workspace_id,
                    document_id=document_id,
                    chunk_index=1,
                    text=(
                        "Table of Contents: norepinephrine septic shock review ... "
                        "references ..."
                    ),
                    embedding=embedding,
                    model=model,
                    extra={
                        "evidenceEligible": False,
                        "nonEvidenceType": "toc",
                    },
                ),
            ]
        )
        _ok(f"inserted legacy={legacy_id} and non-evidence={toc_id}")

        # Backfill: legacy unlabelled chunk gets evidenceEligible=true; the
        # labelled non-evidence chunk must stay evidenceEligible=false.
        rollback_file = Path(args.rollback_file)
        if rollback_file.exists():
            rollback_file.unlink()
        summary = evidence_backfill.run_backfill(
            sync_client[settings.mongodb_db]["chunks"],
            apply=True,
            rollback_file=rollback_file,
            out=lambda line: print(f"     {line}"),
        )
        if not summary.get("applied"):
            _fail(f"backfill did not apply: {summary}")
        manifest_ids = set(
            json.loads(rollback_file.read_text(encoding="utf-8"))["ids"]
        )
        if legacy_id not in manifest_ids:
            _fail(f"rollback manifest missing legacy chunk {legacy_id}")
        if toc_id in manifest_ids:
            _fail(f"rollback manifest must not include labelled non-evidence {toc_id}")
        legacy_row = await db.chunks.find_one({"_id": legacy_id})
        toc_row = await db.chunks.find_one({"_id": toc_id})
        if not legacy_row or legacy_row.get("evidenceEligible") is not True:
            _fail(f"legacy chunk not backfilled: {legacy_row}")
        if legacy_row.get("nonEvidenceType") is not None:
            _fail(f"legacy chunk nonEvidenceType not null: {legacy_row}")
        if not toc_row or toc_row.get("evidenceEligible") is not False:
            _fail(f"non-evidence chunk label changed: {toc_row}")
        _ok("backfill labelled legacy chunk and preserved non-evidence label")

        # Vector search with the explicit evidenceEligible=true filter.
        vector_docs = await retriever._vector_search(embedding)
        vector_ids = {str(doc["_id"]) for doc in vector_docs}
        if legacy_id not in vector_ids:
            _fail(f"vector search missed legacy chunk; got {sorted(vector_ids)}")
        if toc_id in vector_ids:
            _fail("vector search returned labelled non-evidence chunk")
        _ok("vector search returns legacy chunk and excludes non-evidence chunk")

        # Text/BM25 search with the boolean filter clause.
        text_docs = await retriever._text_search(QUERY)
        text_ids = {str(doc["_id"]) for doc in text_docs}
        if legacy_id not in text_ids:
            _fail(
                "text search missed legacy chunk "
                f"(is the chunks_search index queryable?); got {sorted(text_ids)}"
            )
        if toc_id in text_ids:
            _fail("text search returned labelled non-evidence chunk")
        _ok("text search returns legacy chunk and excludes non-evidence chunk")

        # Combined retrieval path (RRF + rerank + policy re-check).
        result = await retriever.retrieve(QUERY)
        result_ids = {str(chunk["chunk_id"]) for chunk in result["chunks"]}
        if legacy_id not in result_ids:
            _fail(f"retrieve missed legacy chunk; got {sorted(result_ids)}")
        if toc_id in result_ids:
            _fail("retrieve returned labelled non-evidence chunk")
        _ok("retrieve returns legacy chunk and excludes non-evidence chunk")

        print("\nATLAS EVIDENCE INTEGRATION PASSED")
        return 0
    finally:
        await db.chunks.delete_many(
            {"_id": {"$in": [legacy_id, toc_id]}}
        )
        await db.documents.delete_one({"_id": document_id})
        sync_client.close()
        await close_client()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rollback-file",
        default="/tmp/evidence_backfill_rollback.json",
        help="rollback manifest written by the backfill --apply step",
    )
    args = parser.parse_args()
    try:
        return asyncio.run(_run(args))
    except SystemExit:
        raise
    except Exception as exc:  # pragma: no cover - integration failure
        print(f"ERROR {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
