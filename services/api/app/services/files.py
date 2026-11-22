"""Safe local file storage for uploaded PDFs."""
from __future__ import annotations

from pathlib import Path

import aiofiles  # type: ignore[import-untyped]
from fastapi import UploadFile

from app.core.config import get_settings
from app.core.errors import AppError, NotFound

PDF_MAGIC = b"%PDF-"


def _safe_name(name: str) -> str:
    return Path(name or "document.pdf").name


def upload_root() -> Path:
    root = Path(get_settings().upload_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def storage_path(storage_key: str) -> Path:
    root = upload_root()
    path = (root / storage_key).resolve()
    if root not in path.parents and path != root:
        raise AppError("Invalid storage key")
    return path


async def save_pdf(
    *,
    upload: UploadFile,
    workspace_id: str,
    document_id: str,
) -> tuple[str, int, str]:
    settings = get_settings()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    contents = await upload.read()
    size = len(contents)
    if size == 0:
        raise AppError("The uploaded file is empty")
    if size > max_bytes:
        raise AppError(f"File is larger than the {settings.max_upload_mb} MB limit")
    if not contents.startswith(PDF_MAGIC):
        raise AppError("Only valid PDF files are accepted")

    display_name = _safe_name(upload.filename or "document.pdf")
    if not display_name.lower().endswith(".pdf"):
        display_name = f"{display_name}.pdf"

    storage_key = f"{workspace_id}/{document_id}.pdf"
    path = storage_path(storage_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    async with aiofiles.open(path, "wb") as handle:
        await handle.write(contents)
    return storage_key, size, display_name


async def read_bytes(storage_key: str) -> bytes:
    path = storage_path(storage_key)
    if not path.exists():
        raise NotFound("Stored document file not found")
    async with aiofiles.open(path, "rb") as handle:
        return await handle.read()


def delete_file(storage_key: str) -> None:
    try:
        storage_path(storage_key).unlink(missing_ok=True)
    except Exception:
        pass
