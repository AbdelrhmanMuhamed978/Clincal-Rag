#!/usr/bin/env python3
"""Re-chunk and re-index all documents with new pipeline settings.

This script:
1. Re-chunks all documents (applies overlap, cross-page merging, etc.)
2. Re-indexes all chunks (applies context headers in embeddings)

Usage:
    python scripts/rebuild_pipeline.py --workspace <workspaceId>
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import requests
from pymongo import MongoClient


API_BASE = os.getenv("API_BASE", "http://localhost:8000/api/v1")
MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://root:change-me@localhost:27017/?authSource=admin&directConnection=true")
MONGODB_DB = os.getenv("MONGODB_DB", "clinical_rag")


def get_auth_token() -> str:
    """Get auth token by logging in as admin."""
    response = requests.post(
        f"{API_BASE}/auth/login",
        json={"email": "admin@example.com", "password": "admin123"},
        timeout=10,
    )
    if response.status_code != 200:
        print(f"Login failed: {response.status_code} {response.text}")
        sys.exit(1)
    return response.json()["accessToken"]


def list_documents(workspace_id: str) -> list[dict]:
    """List all documents in workspace."""
    client = MongoClient(MONGODB_URI)
    db = client[MONGODB_DB]
    docs = list(db.documents.find({"workspaceId": workspace_id}, {"fileName": 1, "_id": 1}))
    client.close()
    return docs


def rechunk_document(document_id: str, workspace_id: str, token: str) -> bool:
    """Re-chunk a document."""
    headers = {"Authorization": f"Bearer {token}"}
    response = requests.post(
        f"{API_BASE}/workspaces/{workspace_id}/documents/{document_id}/chunk",
        headers=headers,
        timeout=300,
    )
    if response.status_code != 202:
        print(f"  Re-chunk failed: {response.status_code} {response.text}")
        return False
    job_id = response.json().get("jobId")
    print(f"  Re-chunk job started: {job_id}")
    return True


def reindex_document(document_id: str, workspace_id: str, token: str) -> bool:
    """Re-index a document."""
    headers = {"Authorization": f"Bearer {token}"}
    response = requests.post(
        f"{API_BASE}/workspaces/{workspace_id}/documents/{document_id}/index",
        headers=headers,
        timeout=300,
    )
    if response.status_code != 202:
        print(f"  Re-index failed: {response.status_code} {response.text}")
        return False
    job_id = response.json().get("jobId")
    print(f"  Re-index job started: {job_id}")
    return True


def wait_for_jobs(workspace_id: str, timeout: int = 600) -> bool:
    """Wait for all background jobs to complete."""
    client = MongoClient(MONGODB_URI)
    db = client[MONGODB_DB]
    start = time.time()
    while time.time() - start < timeout:
        pending = db.jobs.count_documents({
            "workspaceId": workspace_id,
            "status": {"$in": ["pending", "running"]},
        })
        if pending == 0:
            client.close()
            return True
        print(f"  Waiting for {pending} jobs... ({int(time.time() - start)}s)")
        time.sleep(5)
    client.close()
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-chunk and re-index documents")
    parser.add_argument("--workspace", required=True, help="Workspace ID")
    parser.add_argument("--skip-chunk", action="store_true", help="Skip re-chunking")
    parser.add_argument("--skip-index", action="store_true", help="Skip re-indexing")
    args = parser.parse_args()

    print(f"Workspace: {args.workspace}")
    
    # Get auth token
    print("\nAuthenticating...")
    token = get_auth_token()
    print("✓ Authenticated")

    # List documents
    print("\nListing documents...")
    documents = list_documents(args.workspace)
    print(f"Found {len(documents)} documents")

    # Re-chunk
    if not args.skip_chunk:
        print("\nRe-chunking documents...")
        for doc in documents:
            doc_id = str(doc["_id"])
            file_name = doc.get("fileName", "unknown")
            print(f"\n[{file_name}]")
            success = rechunk_document(doc_id, args.workspace, token)
            if not success:
                print(f"  Skipping {file_name}")
                continue
        
        print("\nWaiting for chunking jobs...")
        if not wait_for_jobs(args.workspace):
            print("Timeout waiting for chunking jobs")
            sys.exit(1)
        print("✓ Chunking complete")

    # Re-index
    if not args.skip_index:
        print("\nRe-indexing documents...")
        for doc in documents:
            doc_id = str(doc["_id"])
            file_name = doc.get("fileName", "unknown")
            print(f"\n[{file_name}]")
            success = reindex_document(doc_id, args.workspace, token)
            if not success:
                print(f"  Skipping {file_name}")
                continue
        
        print("\nWaiting for indexing jobs...")
        if not wait_for_jobs(args.workspace):
            print("Timeout waiting for indexing jobs")
            sys.exit(1)
        print("✓ Indexing complete")

    # Summary
    client = MongoClient(MONGODB_URI)
    db = client[MONGODB_DB]
    chunk_count = db.chunks.count_documents({"workspaceId": args.workspace})
    indexed_count = db.chunks.count_documents({
        "workspaceId": args.workspace,
        "indexStatus": "indexed",
    })
    client.close()
    
    print(f"\n{'='*60}")
    print(f"Summary:")
    print(f"  Total chunks: {chunk_count}")
    print(f"  Indexed chunks: {indexed_count}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
