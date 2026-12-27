"""Backfill LLM semantics and population for evidence chunks.

Run inside the api container. Uses the workspace provider by default; pass
``--provider groq --model <discovered-model-id>`` to force one (useful while
Colab is offline):

    python /app/scripts_admin_semantic_backfill.py [--provider P] [--model M] <document-id> [...]
"""
import argparse
import asyncio

from app.db.mongo import close_client, get_db
from app.services import chunk_semantics
from app.services.inference import get_inference_service


async def main(
    document_ids: list[str],
    *,
    provider_override: str | None = None,
    model_override: str | None = None,
) -> None:
    db = get_db()
    inference = get_inference_service()
    for document_id in document_ids:
        document = await db.documents.find_one({"_id": document_id})
        print(
            document_id,
            document and (document.get("fileName") or document.get("filename")),
            flush=True,
        )
        if not document:
            continue
        summary = await chunk_semantics.enrich_document(
            db,
            document=document,
            inference=inference,
            provider_override=provider_override,
            model_override=model_override,
        )
        print(f"  {summary}", flush=True)
    await close_client()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("document_ids", nargs="+")
    parser.add_argument("--provider")
    parser.add_argument("--model")
    args = parser.parse_args()
    asyncio.run(
        main(
            args.document_ids,
            provider_override=args.provider,
            model_override=args.model,
        )
    )
