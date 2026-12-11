"""Re-embed reviewed chunks in place, without reparsing or rechunking.

Use after an embedding outage, a model/dimension change (after
``scripts/reindex.py`` or a manual reset), or a semantic backfill:

    python /app/scripts_admin_index.py <document-id> [...]
"""
import asyncio
import sys

from app.db.mongo import close_client, get_db
from app.services import documents
from app.services.inference import get_inference_service


async def main(document_ids: list[str]) -> None:
    db = get_db()
    inference = get_inference_service()

    async def progress(percent: int, message: str) -> None:
        print(f"  {percent}% {message}", flush=True)

    for document_id in document_ids:
        document = await db.documents.find_one({"_id": document_id})
        print(
            document_id,
            document and (document.get("fileName") or document.get("filename")),
            flush=True,
        )
        if not document:
            continue
        try:
            indexed = await documents.index_only(
                db, document_id=document_id, inference=inference, progress=progress
            )
            print(f"  indexed: {indexed}", flush=True)
        except Exception as exc:
            print(f"  index failed: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
    await close_client()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))