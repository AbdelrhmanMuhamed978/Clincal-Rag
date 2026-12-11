from __future__ import annotations

from app.rag import chunker


def test_context_header_combines_document_section_and_page():
    document = {
        "fileName": "CID 2010.pdf",
        "society": "IDSA",
        "year": 2010,
        "version": "2",
    }
    header = chunker.context_header(
        document, {"section": "Empiric therapy", "page": 4}
    )
    assert header.startswith("CID 2010.pdf")
    assert "IDSA" in header
    assert "2010" in header
    assert "Empiric therapy" in header
    assert header.endswith("p.4")


def test_context_header_marks_tables():
    header = chunker.context_header(
        {"title": "Guideline"}, {"page": 3, "table": True, "section": "Table"}
    )
    assert header.endswith("p.3 · table")


def test_embedding_text_never_changes_verbatim_body():
    chunk = {
        "contextHeader": "Guideline · p.2",
        "semantic": "Preferred empiric regimen for severe infection.",
        "text": "Piperacillin-tazobactam 4.5 g IV q6h.",
    }
    text = chunker.embedding_text(chunk)
    assert text.splitlines() == [
        "Guideline · p.2",
        "Preferred empiric regimen for severe infection.",
        "Piperacillin-tazobactam 4.5 g IV q6h.",
    ]
    assert chunk["text"] == "Piperacillin-tazobactam 4.5 g IV q6h."


def test_embedding_text_falls_back_to_body_only():
    chunk = {"text": "Source control is recommended."}
    assert chunker.embedding_text(chunk) == "Source control is recommended."


def test_embedding_input_keeps_semantic_out_of_the_vector():
    chunk = {
        "contextHeader": "Guideline · p.2",
        "semantic": "Preferred empiric regimen for severe infection.",
        "text": "Piperacillin-tazobactam 4.5 g IV q6h.",
    }
    assert chunker.embedding_input(chunk).splitlines() == [
        "Guideline · p.2",
        "Piperacillin-tazobactam 4.5 g IV q6h.",
    ]
    assert chunker.embedding_input(chunk, include_header=False) == (
        "Piperacillin-tazobactam 4.5 g IV q6h."
    )