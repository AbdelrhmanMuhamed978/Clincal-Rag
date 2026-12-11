"""Backfill LLM semantics and population for accepted chunks.

Run inside the api container. Uses the workspace provider by default; pass
``--provider groq --model openai/gpt-oss-120b`` to force one (useful while
Colab is offline):

    python /app/scripts_admin_semantic_backfill.py [--provider P] [--model M] <document-id> [...]
"""
import argparse
import asyncio
import json

from app.db.mongo import close_client, get_db
from app.rag import chunker
from app.repositories import content
from app.services.chunking import SEMANTIC_PROMPT, _clean_population
from app.services.inference import get_inference_service, resolve_aux_provider

BATCH_SIZE = 8


async def _generate_with_backoff(
    inference, provider: str, model: str | None, passages: str
) -> str | None:
    """Groq free tier is token-rate limited; wait instead of dropping a batch."""
    for attempt in range(1, 5):
        try:
            return await inference.generate(
                provider=provider,
                prompt=SEMANTIC_PROMPT.format(passages=passages),
                max_tokens=800 if provider == "colab" else 1500,
                temperature=0.0,
                model=model if provider in {"external", "groq"} else None,
                meta={},
            )
        except Exception as exc:
            if "429" in str(exc) and attempt < 4:
                wait = 20 * attempt
                print(f"  rate limited (attempt {attempt}), waiting {wait}s", flush=True)
                await asyncio.sleep(wait)
                continue
            raise
    return None


async def backfill_document(
    db,
    inference,
    document: dict,
    *,
    provider_override: str | None = None,
    model_override: str | None = None,
) -> int:
    if provider_override:
        provider, model = provider_override, model_override
    else:
        provider, model = await resolve_aux_provider(
            db, document["workspaceId"], inference
        )
    if not provider:
        print("  no auxiliary provider available", flush=True)
        return 0
    print(f"  provider {provider} model {model}", flush=True)
    cursor = db.chunks.find(
        {
            "documentId": document["_id"],
            "status": "accepted",
            "semantic": "",
        }
    )
    chunks = await cursor.to_list(length=None)
    print(f"  chunks needing semantics: {len(chunks)}", flush=True)
    filled = 0
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        passages = "\n\n".join(
            f"[{index + 1}] {str(chunk.get('text') or '')[:600]}"
            for index, chunk in enumerate(batch)
        )
        try:
            raw = await _generate_with_backoff(
                inference, provider, model, passages
            )
            if not raw:
                continue
            data = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
        except Exception as exc:
            print(
                f"  batch {start // BATCH_SIZE + 1} failed: "
                f"{type(exc).__name__}: {str(exc)[:140]}",
                flush=True,
            )
            continue
        for item in data.get("summaries") or []:
            index = int(item.get("index") or 0) - 1
            if not (0 <= index < len(batch)):
                continue
            semantic = str(item.get("semantic") or "").strip()[:400]
            if not semantic:
                continue
            chunk = batch[index]
            population = _clean_population(item.get("population")) or (
                chunk.get("population") or ""
            )
            await content.update_chunk_index(
                db,
                chunk["_id"],
                {
                    "semantic": semantic,
                    "population": population,
                    "embeddingText": chunker.embedding_text(
                        {**chunk, "semantic": semantic, "population": population}
                    ),
                },
            )
            filled += 1
        print(
            f"  {min(start + BATCH_SIZE, len(chunks))}/{len(chunks)} processed, "
            f"{filled} filled",
            flush=True,
        )
        if start + BATCH_SIZE < len(chunks):
            await asyncio.sleep(2)
    return filled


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
        filled = await backfill_document(
            db,
            inference,
            document,
            provider_override=provider_override,
            model_override=model_override,
        )
        remaining = await db.chunks.count_documents(
            {"documentId": document_id, "status": "accepted", "semantic": ""}
        )
        print(f"  filled: {filled}  still empty: {remaining}", flush=True)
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