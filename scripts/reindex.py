"""Mark chunks for re-embedding after an embedding-model change.

Usage:
    python scripts/reindex.py --workspace <workspaceId> [--document <documentId>]

Then call POST /api/v1/workspaces/{workspaceId}/documents/{documentId}/index
for each document. This avoids loading embedding models inside the CLI.
"""
from __future__ import annotations

import argparse
import os

from pymongo import MongoClient


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--document")
    args = parser.parse_args()

    uri = os.getenv("MONGODB_URI", "mongodb://root:change-me@localhost:27017/?authSource=admin&directConnection=true")
    client = MongoClient(uri)
    db = client[os.getenv("MONGODB_DB", "clinical_rag")]
    query = {"workspaceId": args.workspace}
    if args.document:
        query["documentId"] = args.document
    result = db.chunks.update_many(
        query,
        {
            "$set": {"indexStatus": "not_indexed"},
            "$unset": {
                "embedding": "",
                "embeddingModel": "",
                "embeddingDim": "",
                "embeddingProfile": "",
                "embeddingHash": "",
                "indexedAt": "",
            },
        },
    )
    document_query = {"workspaceId": args.workspace}
    if args.document:
        document_query["_id"] = args.document
    db.documents.update_many(document_query, {"$set": {"status": "review"}})
    print(f"Marked {result.modified_count} chunks for re-indexing.")
    print("Now call the document /index endpoint or use the UI.")


if __name__ == "__main__":
    main()
