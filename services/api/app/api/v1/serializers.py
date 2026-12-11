"""Mongo document -> API response mapping. Keeps private fields out of responses."""
from __future__ import annotations

from typing import Any

from app.repositories.common import to_public


def user_out(doc: dict[str, Any]) -> dict[str, Any]:
    out = to_public(doc, drop=("passwordHash",)) or {}
    return out


def workspace_out(doc: dict[str, Any]) -> dict[str, Any]:
    return to_public(doc) or {}


def document_out(doc: dict[str, Any]) -> dict[str, Any]:
    return to_public(doc, drop=("storageKey", "parsedText")) or {}


def page_out(doc: dict[str, Any]) -> dict[str, Any]:
    return to_public(doc, drop=("workspaceId", "documentId")) or {}


def chunk_out(doc: dict[str, Any]) -> dict[str, Any]:
    return to_public(
        doc,
        drop=(
            "embedding",
            "embeddingModel",
            "embeddingDim",
            "contentHash",
            "embeddingHash",
            "embeddingText",
            "reviewedBy",
        ),
    ) or {}


def config_out(doc: dict[str, Any]) -> dict[str, Any]:
    return to_public(doc, drop=("createdBy",)) or {}


def rule_out(doc: dict[str, Any]) -> dict[str, Any]:
    return to_public(doc, drop=("reviewedBy",)) or {}


def test_case_out(doc: dict[str, Any]) -> dict[str, Any]:
    return to_public(doc) or {}


def run_out(doc: dict[str, Any]) -> dict[str, Any]:
    return to_public(doc, drop=("inputText", "testCaseId")) or {}


def job_out(doc: dict[str, Any]) -> dict[str, Any]:
    return to_public(doc, drop=("payload",)) or {}
