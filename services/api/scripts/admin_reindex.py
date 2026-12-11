"""Reparse, rechunk, accept and reindex guideline documents in place.

Run inside the api container after a parser or chunker change:

    python /app/scripts_admin_reindex.py <document-id> [<document-id> ...]
"""
import asyncio
import sys

from app.db.mongo import close_client, get_db
from app.repositories import content
from app.services import documents
from app.services.inference import get_inference_service


async def main(document_ids: list[str]) -> None:
    db = get_db()
    inference = get_inference_service()

    async def progress(percent: int, message: str) -> None:
        print(f"  {percent}% {message}", flush=True)

    for document_id in document_ids:
        document = await db.documents.find_one({"_id": document_id})
        print(f"{document_id} {document and document.get('filename')}", flush=True)
        parsed = await documents.parse_document(
            db, document_id=document_id, inference=inference, progress=progress
        )
        print("parse:", parsed, flush=True)
        chunks = await documents.chunk_only(
            db, document_id=document_id, inference=inference, progress=progress
        )
        print("chunks:", chunks, flush=True)
        accepted = await content.bulk_accept(
            db,
            document.get("workspaceId"),
            document_id=document_id,
            reviewed_by="admin_reindex",
        )
        print("accepted:", accepted, flush=True)
        indexed = None
        try:
            indexed = await documents.index_only(
                db, document_id=document_id, inference=inference, progress=progress
            )
        except Exception as exc:
            print(f"index failed: {type(exc).__name__}: {exc}", flush=True)
        print("indexed:", indexed, flush=True)
        graded = await db.chunks.count_documents(
            {"documentId": document_id, "grade": {"$exists": True, "$ne": ""}}
        )
        print("chunks with grade:", graded, flush=True)
        sample = await db.chunks.find_one({"documentId": document_id, "grade": {"$ne": ""}})
        if sample:
            print(
                "sample:",
                {key: sample.get(key) for key in ("recommendation", "grade", "strength", "page")},
                flush=True,
            )
    await close_client()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))