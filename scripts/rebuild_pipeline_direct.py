#!/usr/bin/env python3
"""Direct re-chunk and re-index using app modules (no API auth needed).

Usage:
    cd services/api
    python ../../scripts/rebuild_pipeline_direct.py --workspace <workspaceId>
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

# Add the app directory to the path
sys.path.insert(0, str(Path(__file__).parent.parent / "services" / "api"))

from pymongo import MongoClient
from pymongo.asynchronous.database import AsyncDatabase
from motor.motor_asyncio import AsyncIOMotorClient


MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://root:change-me@localhost:27017/?authSource=admin&directConnection=true")
MONGODB_DB = os.getenv("MONGODB_DB", "clinical_rag")


async def rechunk_and_reindex(workspace_id: str) -> None:
    """Re-chunk and re-index all documents in workspace."""
    from app.core.config import get_settings
    from app.services.chunking import chunk_document
    from app.services.indexing import index_document
    from app.repositories import content
    
    settings = get_settings()
    
    # Connect to MongoDB
    client = AsyncIOMotorClient(MONGODB_URI)
    db = client[MONGODB_DB]
    
    # Get all documents in workspace
    documents = await db.documents.find({"workspaceId": workspace_id}).to_list(None)
    print(f"Found {len(documents)} documents")
    
    for doc in documents:
        doc_id = str(doc["_id"])
        file_name = doc.get("fileName", "unknown")
        print(f"\n{'='*60}")
        print(f"Processing: {file_name}")
        print(f"{'='*60}")
        
        # Get pages for this document
        pages = await content.get_document_pages(db, workspace_id, doc_id)
        if not pages:
            print("  No pages found, skipping")
            continue
        
        print(f"  Found {len(pages)} pages")
        
        # Re-chunk
        print("  Re-chunking...")
        try:
            chunk_count = await chunk_document(
                db,
                document=doc,
                pages=pages,
                progress=None,
                plan=None,
                inference=None,
            )
            print(f"  ✓ Created {chunk_count} chunks")
        except Exception as exc:
            print(f"  ✗ Chunking failed: {exc}")
            continue
        
        # Re-index
        print("  Re-indexing...")
        try:
            from app.services.inference import InferenceService
            inference = InferenceService()
            indexed = await index_document(
                db,
                document=doc,
                inference=inference,
                progress=None,
            )
            print(f"  ✓ Indexed {indexed} chunks")
        except Exception as exc:
            print(f"  ✗ Indexing failed: {exc}")
            continue
    
    # Summary
    chunk_count = await db.chunks.count_documents({"workspaceId": workspace_id})
    indexed_count = await db.chunks.count_documents({
        "workspaceId": workspace_id,
        "indexStatus": "indexed",
    })
    
    print(f"\n{'='*60}")
    print(f"Summary:")
    print(f"  Total chunks: {chunk_count}")
    print(f"  Indexed chunks: {indexed_count}")
    print(f"{'='*60}")
    
    client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-chunk and re-index documents")
    parser.add_argument("--workspace", required=True, help="Workspace ID")
    args = parser.parse_args()
    
    asyncio.run(rechunk_and_reindex(args.workspace))


if __name__ == "__main__":
    main()
