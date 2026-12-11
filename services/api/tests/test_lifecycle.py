from app.models.schemas import DocumentOut, DocumentUpdate
from app.services.analysis import retrievable


def test_retired_chunks_are_not_retrievable():
    live = {"indexStatus": "indexed", "superseded": False}
    legacy = {"indexStatus": "indexed"}
    retired = {"indexStatus": "superseded", "superseded": True}
    assert retrievable(live) is True
    assert retrievable(legacy) is True
    assert retrievable(retired) is False
    assert retrievable({"indexStatus": "indexed", "superseded": True}) is False


def test_document_output_exposes_lifecycle_fields():
    document = DocumentOut(
        id="d1",
        workspaceId="w1",
        fileName="guideline.pdf",
        status="uploaded",
        version="2026.1",
        publicationDate="2026-03-01T00:00:00Z",
        supersedes="d0",
        supersededBy=None,
    )
    assert document.version == "2026.1"
    assert document.supersedes == "d0"
    assert document.superseded is False
    assert document.publicationDate is not None


def test_document_update_accepts_lifecycle_fields():
    update = DocumentUpdate(
        version="2026.2",
        publicationDate="2026-06-01T00:00:00Z",
        supersedes="d1",
    )
    assert update.version == "2026.2"
    assert update.supersedes == "d1"


def test_document_version_is_bounded():
    try:
        DocumentUpdate(version="x" * 61)
    except ValueError:
        pass
    else:
        raise AssertionError("version longer than 60 characters must be rejected")
