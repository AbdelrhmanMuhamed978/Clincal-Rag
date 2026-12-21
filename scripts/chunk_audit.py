"""Audit current chunks for embedder / reranker truncation and chunk quality.

Usage:
    python scripts/chunk_audit.py --workspace <workspaceId> [--json report.json]
    python scripts/chunk_audit.py --pdf path/to/guideline.pdf [--json report.json]
    python scripts/chunk_audit.py --pdf-dir path/to/pdfs [--json report.json]
    python scripts/chunk_audit.py <workspaceId-or-pdf-path>

Workspace mode reads chunks/document_pages from MongoDB using the application
settings. PDF mode parses and chunks a PDF in memory with the current
deterministic parser/chunker; optional LLM semantic summaries are not included.

The script prints human-readable tables by default and can also write the full
report as JSON. It only reports short excerpts (<= 70 chars) of chunk text.
Synthetic tests cover the metric definitions; no patient data is handled.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

API_DIR = Path(__file__).resolve().parents[1] / "services" / "api"
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from app.rag import chunker, evidence_eligibility, pdf_repair  # noqa: E402

EMBED_MAX_SEQ_FALLBACK = 350
RERANK_MAX_TOKENS = 512
RERANK_CHAR_LIMIT = 2000
RERANK_MODEL_DEFAULT = "BAAI/bge-reranker-large"
TINY_TOKEN_THRESHOLD = 40
HEADING_ONLY_MAX_CHARS = 80
EXCERPT_CHARS = 70

RECOMMENDATION_PHRASE_RE = re.compile(
    r"(?i)\b(?:we\s+recommend|we\s+suggest|should\s+be|is\s+recommended|"
    r"are\s+recommended|recommended\s+for|suggest\s+that)\b"
)
_RUNNING_HEADER_RE = re.compile(
    r"(?:[©℗]|https?://|\bdownloaded\s+from\b|\bpublished\s+by\b|"
    r"\bpage\s+\d+\b|^\d{1,4}$)",
    re.IGNORECASE,
)
_RUNNING_HEADER_WORDS_RE = re.compile(
    r"(?i)\b(?:guidelines?|journal|society|association|task\s+force|"
    r"supplement|volume|issue)\b"
)
_SENTENCE_START_RE = re.compile(
    r"(?i)^(?:we|the|in|for|if|when|this|these|those|patients|adults|"
    r"children|all|any|it|there)\b"
)

DEFINITIONS: dict[str, str] = {
    "wordpiece_tokens": (
        "AutoTokenizer embedding-model tokens including [CLS]/[SEP] special "
        "tokens; embedding input is computed exactly as indexing.py does."
    ),
    "embedding_input": (
        "chunker.embedding_input(chunk, include_header=EMBEDDING_INCLUDE_HEADER)"
    ),
    "embedding_truncated": (
        "embedding input tokens > the embedding model's real max_seq_length "
        "(sentence_bert_config.json when available)"
    ),
    "embedding_avg_cut_tokens_all": (
        "average max(0, embedding_tokens - max_seq_length) over all chunks"
    ),
    "embedding_avg_cut_tokens_truncated": (
        "same average restricted to truncated chunks"
    ),
    "rerank_input": (
        "stored chunk['embeddingText'] when present, otherwise "
        "chunker.embedding_text(chunk); the inference server slices it to 2000 "
        "characters and CrossEncoder(max_length=512) truncates token pairs"
    ),
    "rerank_exceeds_either": (
        "rerank input > reranker max tokens (512) or > server char slice (2000)"
    ),
    "tiny": "raw chunk text tokens < 40",
    "huge": "embedding input tokens > CHUNK_MAX_TOKENS",
    "heading_only": (
        "len(text.strip()) < 80 and chunker.is_heading(text.strip())"
    ),
    "duplicate": (
        "normalized-whitespace text already seen (within document for per-doc; "
        "across the whole audited corpus for overall)"
    ),
    "section_running_header": (
        "matches page boilerplate keys or copyright/URL/download/page-number/"
        "journal-header patterns"
    ),
    "section_sentence_like": (
        "section has > 8 words, > 80 chars, terminal sentence punctuation, "
        "recommendation phrasing, or >= 5 words starting with a sentence opener"
    ),
    "recommendation_phrase_line": f"source line matches {RECOMMENDATION_PHRASE_RE.pattern}",
    "font_heading_proxy": (
        "diagnostic font-size/bold span heuristic (C1 is not implemented yet; "
        "this is a pre-C1 measurement, not used by the chunker)"
    ),
    "semantic_summaries": (
        "not included in PDF audit mode (LLM summaries are optional/best-effort "
        "and non-deterministic)"
    ),
    "section_path_missing": (
        "chunk['sectionPath'] is absent, empty, or has only blank entries"
    ),
    "rec_units_by_grade_system": (
        "recommendation units grouped by chunk['gradeSystem'] "
        "(idsa/kdigo/ssc/esc/generic); 'unset' means no gradeSystem field"
    ),
    "embedding_over_limit": "embedding input tokens > embedding max_seq_length",
    "rerank_over_limit": (
        "rerank input > reranker max tokens (512) or > server char slice (2000)"
    ),
    "grade_missing": (
        "chunk flags.gradeMissing (recommendation unit matched by adapter "
        "without a grade); split into recommendation vs non-recommendation units"
    ),
    "non_evidence": (
        "deterministic evidence_eligibility.classify_unit label per embeddable "
        "unit (Task 2 audit only; no indexing policy applied by this script); "
        "types: cover/toc/references/acknowledgements/abbreviations/index"
    ),
}


@dataclass
class TokenizerAdapter:
    """Counts wordpieces with a real tokenizer or a clearly-labelled estimate."""

    name: str
    source: str
    max_seq_length: int
    tokenizer: Any = None
    estimated: bool = False
    max_seq_length_source: str = ""

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self.tokenizer is None:
            return estimate_token_count(text)
        ids = self.tokenizer.encode(
            text, add_special_tokens=True, truncation=False
        )
        return int(len(ids))

    def info(self) -> dict[str, Any]:
        counts_estimated = self.tokenizer is None
        return {
            "name": self.name,
            "source": self.source,
            "max_seq_length": int(self.max_seq_length),
            "max_seq_length_source": self.max_seq_length_source,
            "estimated": bool(self.estimated or counts_estimated),
            "counts_estimated": bool(counts_estimated),
        }


@dataclass
class DocumentAuditInput:
    document_id: str
    name: str
    chunks: list[dict[str, Any]]
    pages: list[dict[str, Any]] = field(default_factory=list)
    font_heading_lines: int | None = None
    page_count: int | None = None


@dataclass
class ParsedPdf:
    """Parsed pages of one PDF, reusable across chunker strategies."""

    name: str
    title: str
    pages: list[dict[str, Any]]
    font_heading_lines: int
    page_count: int


def estimate_token_count(text: str) -> int:
    """Rough fallback when the real tokenizer cannot be downloaded."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def _try_transformers_tokenizer(model_name: str) -> Any:
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from transformers import AutoTokenizer
    from transformers.utils import logging as transformers_logging

    transformers_logging.set_verbosity_error()
    return AutoTokenizer.from_pretrained(model_name)


def _fetch_sentence_bert_max_seq_length(
    model_name: str,
) -> tuple[int | None, str]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id=model_name, filename="sentence_bert_config.json")
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    value = data.get("max_seq_length")
    if isinstance(value, (int, float)) and value > 0:
        return int(value), "sentence_bert_config.json"
    return None, ""


def load_embedding_tokenizer(model_name: str) -> TokenizerAdapter:
    """Load the configured embedding model tokenizer and real max_seq_length."""
    try:
        tokenizer = _try_transformers_tokenizer(model_name)
    except Exception as exc:  # network/model unavailable: label the fallback
        return TokenizerAdapter(
            name=model_name,
            source=(
                "estimate fallback: tokenizer unavailable "
                f"({type(exc).__name__}); tokens=ceil(chars/4), "
                f"max_seq_length={EMBED_MAX_SEQ_FALLBACK} assumed"
            ),
            max_seq_length=EMBED_MAX_SEQ_FALLBACK,
            tokenizer=None,
            estimated=True,
            max_seq_length_source="assumed fallback (offline/unavailable)",
        )
    max_seq: int | None = None
    max_src = ""
    try:
        max_seq, max_src = _fetch_sentence_bert_max_seq_length(model_name)
    except Exception:
        max_seq, max_src = None, ""
    if max_seq is None:
        candidate = int(getattr(tokenizer, "model_max_length", 0) or 0)
        if 8 <= candidate <= 4096:
            max_seq = candidate
            max_src = "tokenizer.model_max_length"
        else:
            max_seq = EMBED_MAX_SEQ_FALLBACK
            max_src = "assumed fallback (sentence_bert_config unavailable)"
    return TokenizerAdapter(
        name=model_name,
        source=f"transformers.AutoTokenizer({model_name})",
        max_seq_length=max_seq,
        tokenizer=tokenizer,
        estimated=False,
        max_seq_length_source=max_src,
    )


def load_reranker_tokenizer(
    model_name: str, *, fallback: TokenizerAdapter
) -> TokenizerAdapter:
    """Load the reranker tokenizer; fall back to the embedder tokenizer if needed."""
    max_src = "services/inference/server.py CrossEncoder(max_length=512)"
    try:
        tokenizer = _try_transformers_tokenizer(model_name)
    except Exception:
        return TokenizerAdapter(
            name=model_name,
            source=f"fallback embedder tokenizer ({fallback.source})",
            max_seq_length=RERANK_MAX_TOKENS,
            tokenizer=fallback.tokenizer,
            estimated=fallback.estimated,
            max_seq_length_source=max_src,
        )
    return TokenizerAdapter(
        name=model_name,
        source=f"transformers.AutoTokenizer({model_name})",
        max_seq_length=RERANK_MAX_TOKENS,
        tokenizer=tokenizer,
        estimated=False,
        max_seq_length_source=max_src,
    )


def _clean_number(value: float) -> int | float:
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def summarize_tokens(values: list[int]) -> dict[str, int | float]:
    clean = sorted(int(value) for value in values)
    if not clean:
        return {"min": 0, "median": 0, "p90": 0, "max": 0}
    count = len(clean)
    if count % 2:
        median: int | float = clean[count // 2]
    else:
        median = (clean[count // 2 - 1] + clean[count // 2]) / 2
    p90_index = max(0, math.ceil(0.9 * count) - 1)
    return {
        "min": clean[0],
        "median": _clean_number(float(median)),
        "p90": clean[p90_index],
        "max": clean[-1],
    }


def _pct(part: int, total: int) -> float:
    return round(part / total * 100, 2) if total else 0.0


def _avg(values: list[int]) -> float:
    return round(sum(values) / len(values), 2) if values else 0.0


def _safe_excerpt(text: str, max_chars: int = EXCERPT_CHARS) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(0, max_chars - 3)].rstrip() + "..."


def is_running_header_section(section: str, boilerplate_keys: set[str]) -> bool:
    text = " ".join(str(section or "").split())
    if not text:
        return False
    key = re.sub(r"\d+", "#", text.lower())
    if boilerplate_keys and key in boilerplate_keys:
        return True
    if _RUNNING_HEADER_RE.search(text):
        return True
    if len(text.split()) <= 3 and _RUNNING_HEADER_WORDS_RE.search(text):
        return True
    return False


def is_sentence_like_section(section: str) -> bool:
    text = " ".join(str(section or "").split())
    if not text:
        return False
    words = text.split()
    if len(words) > 8 or len(text) > 80:
        return True
    if re.search(r"[.!?;]\s*$", text):
        return True
    if RECOMMENDATION_PHRASE_RE.search(text):
        return True
    return len(words) >= 5 and bool(_SENTENCE_START_RE.search(text))


def _chunk_is_table(chunk: dict[str, Any]) -> bool:
    meta = chunk.get("metadata") if isinstance(chunk.get("metadata"), dict) else {}
    return bool(
        chunk.get("table")
        or meta.get("table")
        or chunk.get("tableBBox")
        or meta.get("tableBBox")
    )


def _chunk_recommendation(chunk: dict[str, Any]) -> Any:
    meta = chunk.get("metadata") if isinstance(chunk.get("metadata"), dict) else {}
    value = chunk.get("recommendation")
    if value is None:
        value = meta.get("recommendation")
    return value


def _font_heading_count(page: Any) -> int:
    """Diagnostic font-size/bold proxy for headings on one PDF page."""
    data = page.get_text("dict")
    records: list[tuple[str, float, bool]] = []
    size_weights: list[float] = []
    for block in data.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            text = "".join(str(s.get("text") or "") for s in spans).strip()
            if not text:
                continue
            sizes = [
                float(s.get("size") or 0)
                for s in spans
                if str(s.get("text") or "").strip()
            ]
            if not sizes:
                continue
            size = max(sizes)
            bold = any(int(s.get("flags") or 0) & 16 for s in spans)
            records.append((text, size, bold))
            rounded = round(size * 2) / 2
            size_weights.extend([rounded] * max(1, len(text)))
    if not records or not size_weights:
        return 0
    body_size = Counter(size_weights).most_common(1)[0][0]
    count = 0
    for text, size, bold in records:
        if len(text) > 120 or len(text.split()) > 18:
            continue
        if text.endswith((".", ";", ",")):
            continue
        is_big = size >= body_size * 1.15 and size >= body_size + 1.0
        is_bold_big = (
            bold
            and size >= body_size
            and len(text) <= 80
            and len(text.split()) <= 12
        )
        if is_big or is_bold_big:
            count += 1
    return count


def _count_heading_like_lines(pages: list[dict[str, Any]]) -> int:
    return sum(
        1
        for page in pages
        for line in str(page.get("text") or "").splitlines()
        if chunker.is_heading(line)
    )


def parse_pdf_pages(path: Path) -> ParsedPdf:
    """Parse one PDF into pages with blocks, tables and figures (read-only)."""
    import pymupdf

    pdf = pymupdf.open(stream=Path(path).read_bytes(), filetype="pdf")
    try:
        metadata = dict(pdf.metadata or {})
        vocab = pdf_repair.document_vocabulary(pdf)
        pages: list[dict[str, Any]] = []
        font_heading_lines = 0
        page_total = pdf.page_count
        for index in range(page_total):
            page = pdf.load_page(index)
            text, blocks = pdf_repair.page_content(page, vocab)
            font_heading_lines += _font_heading_count(page)
            if not text:
                continue
            tables: list[dict[str, Any]] = []
            try:
                for table in page.find_tables().tables:
                    rows = pdf_repair.repair_rows(table.extract(), vocab)
                    tables.append(
                        {
                            "bbox": [float(value) for value in table.bbox],
                            "rows": rows[:250],
                            "rowCount": len(rows),
                            "colCount": max(
                                (len(row) for row in rows), default=0
                            ),
                        }
                    )
            except Exception:
                pass
            pages.append(
                {
                    "page": index + 1,
                    "text": text,
                    "blocks": blocks,
                    "tables": tables,
                    "figures": pdf_repair.page_figures(page),
                    "width": float(page.rect.width),
                    "height": float(page.rect.height),
                }
            )
    finally:
        pdf.close()
    title = str(metadata.get("title") or "").strip() or Path(path).stem
    return ParsedPdf(
        name=Path(path).name,
        title=title,
        pages=pages,
        font_heading_lines=font_heading_lines,
        page_count=page_total,
    )


def build_document_from_pages(
    parsed: ParsedPdf,
    settings: Any,
    *,
    plan: dict[str, Any] | None = None,
    token_counter: Any | None = None,
) -> DocumentAuditInput:
    """Chunk already-parsed pages exactly like the production parse job."""
    pages = parsed.pages
    document = {
        "title": parsed.title,
        "fileName": parsed.name,
        "society": "",
        "year": None,
        "version": "",
    }
    plan = dict(plan or {})
    plan.setdefault("boilerplateBandRatio", settings.chunk_boilerplate_band_ratio)
    plan.setdefault("boilerplateMinPages", settings.chunk_boilerplate_min_pages)
    plan.setdefault("boilerplatePageRatio", settings.chunk_boilerplate_page_ratio)
    plan.setdefault(
        "structureEnabled",
        bool(getattr(settings, "chunk_structure_enabled", False)),
    )
    plan.setdefault(
        "chunkerStrategy",
        str(getattr(settings, "chunker_strategy", "page_bounded_v2")),
    )
    plan.setdefault(
        "targetTokens", int(getattr(settings, "chunk_target_tokens", 220))
    )
    header_content = chunker.normalize_header_content(
        plan.get(
            "embeddingHeaderContent",
            getattr(settings, "embedding_header_content", "basic"),
        )
    )
    plan.setdefault("embeddingHeaderContent", header_content)
    strategy = str(plan.get("chunkerStrategy") or "page_bounded_v2").strip().lower()
    max_tokens = int(plan.get("maxTokens") or settings.chunk_max_tokens)
    max_tokens = max(100, min(max_tokens, 500))
    if strategy in chunker.STRUCTURE_V3_STRATEGIES:
        counter = token_counter or load_embedding_tokenizer(settings.embedding_model)
        candidates = chunker.chunk_pages(
            pages,
            max_tokens=max_tokens,
            plan=plan,
            document=document,
            count_tokens=counter.count,
            embedder_limit=int(counter.max_seq_length),
        )
    else:
        candidates = chunker.chunk_pages(pages, max_tokens=max_tokens, plan=plan)
    if settings.chunk_context_headers:
        for chunk in candidates:
            chunk["contextHeader"] = chunker.context_header(
                document, chunk, content=header_content
            )
    return DocumentAuditInput(
        document_id=parsed.name,
        name=parsed.name,
        chunks=candidates,
        pages=pages,
        font_heading_lines=parsed.font_heading_lines,
        page_count=parsed.page_count,
    )


def build_document_from_pdf(
    path: Path,
    settings: Any,
    *,
    plan: dict[str, Any] | None = None,
    token_counter: Any | None = None,
) -> DocumentAuditInput:
    """Parse + chunk one PDF in memory exactly like the production parse job."""
    return build_document_from_pages(
        parse_pdf_pages(path),
        settings,
        plan=plan,
        token_counter=token_counter,
    )


def _summarize_records(
    records: list[dict[str, Any]],
    *,
    duplicate_chunks: int,
    page_den: int,
    heading_like_lines: int,
    font_heading_lines: int | None,
    phrase_lines: int,
    phrase_lines_undetected: int,
    rec_units_detected: int,
    config: dict[str, Any],
) -> dict[str, Any]:
    embeddable = [r for r in records if not r.get("parent")]
    total = len(embeddable)
    embed_tokens = [int(r["embedding_tokens"]) for r in embeddable]
    raw_tokens = [int(r["raw_tokens"]) for r in embeddable]
    cuts = [int(r["cut_tokens"]) for r in embeddable]
    truncated = [cut for cut in cuts if cut > 0]
    rerank_chars = [int(r["rerank_chars"]) for r in embeddable]
    over_tokens = sum(1 for r in embeddable if r["rerank_over_tokens"])
    over_chars = sum(1 for r in embeddable if r["rerank_over_chars"])
    over_either = sum(
        1 for r in embeddable if r["rerank_over_tokens"] or r["rerank_over_chars"]
    )
    section_missing = sum(1 for r in embeddable if r["section_missing"])
    section_running = sum(1 for r in embeddable if r["section_running_header"])
    section_sentence = sum(1 for r in embeddable if r["section_sentence_like"])
    tiny = sum(1 for r in embeddable if r["tiny"])
    huge = sum(1 for r in embeddable if r["huge"])
    heading_only = sum(1 for r in embeddable if r["heading_only"])
    unit_type_counts = Counter(str(r.get("unit_type") or "legacy") for r in records)
    section_path_missing = sum(
        1 for r in embeddable if r.get("section_path_missing")
    )
    rec_embeddable = [r for r in embeddable if r.get("recommendation_tagged")]
    adapter_counts: Counter[str] = Counter(
        str(r.get("grade_system") or "unset") for r in rec_embeddable
    )
    rec_units_by_grade_system = {
        name: adapter_counts.get(name, 0)
        for name in ("idsa", "kdigo", "ssc", "esc", "generic")
    }
    for name, count in adapter_counts.items():
        if name not in rec_units_by_grade_system:
            rec_units_by_grade_system[name] = count
    grade_missing_rec = sum(
        1 for r in embeddable if r.get("grade_missing") and r.get("recommendation_tagged")
    )
    grade_missing_non_rec = sum(
        1
        for r in embeddable
        if r.get("grade_missing") and not r.get("recommendation_tagged")
    )
    non_evidence_counts = Counter(
        str(r.get("non_evidence_type") or "eligible") for r in embeddable
    )
    non_evidence_chunks = {
        name: non_evidence_counts.get(name, 0)
        for name in evidence_eligibility.NON_EVIDENCE_TYPES
    }
    non_evidence_total = sum(non_evidence_chunks.values())
    eligible_chunks = total - non_evidence_total

    def flag_count(name: str) -> int:
        return sum(
            1 for r in embeddable if bool((r.get("flags") or {}).get(name))
        )

    return {
        "chunk_count": total,
        "total_units": len(records),
        "parent_count": len(records) - total,
        "by_type": {
            "normal": sum(1 for r in embeddable if r["chunk_type"] == "normal"),
            "table": sum(1 for r in embeddable if r["chunk_type"] == "table"),
            "recommendation": sum(
                1 for r in embeddable if r["chunk_type"] == "recommendation"
            ),
        },
        "by_unit_type": dict(unit_type_counts),
        "over_limit_chunks": flag_count("overLimit"),
        "grade_missing_chunks": flag_count("gradeMissing"),
        "figure_adjacent_chunks": flag_count("figureAdjacent"),
        "heading_font_disagreement_chunks": flag_count("headingFontDisagreement"),
        "also_on_pages_chunks": sum(
            1 for r in embeddable if r.get("also_on_pages")
        ),
        "rec_with_grade": sum(
            1
            for r in embeddable
            if r.get("unit_type") == "rec" and r.get("recommendation_grade")
        ),
        "embedding_input_tokens": summarize_tokens(embed_tokens),
        "raw_text_tokens": summarize_tokens(raw_tokens),
        "embedding_truncated_chunks": len(truncated),
        "embedding_truncated_pct": _pct(len(truncated), total),
        "embedding_max_cut_tokens": max(cuts, default=0),
        "embedding_avg_cut_tokens_all": _avg(cuts),
        "embedding_avg_cut_tokens_truncated": _avg(truncated),
        "rerank_input_tokens": summarize_tokens(
            [int(r["rerank_tokens"]) for r in records]
        ),
        "rerank_max_chars": max(rerank_chars, default=0),
        "rerank_exceeds_tokens_chunks": over_tokens,
        "rerank_exceeds_tokens_pct": _pct(over_tokens, total),
        "rerank_exceeds_chars_chunks": over_chars,
        "rerank_exceeds_chars_pct": _pct(over_chars, total),
        "rerank_exceeds_either_chunks": over_either,
        "rerank_exceeds_either_pct": _pct(over_either, total),
        "section_missing_chunks": section_missing,
        "section_missing_pct": _pct(section_missing, total),
        "section_running_header_chunks": section_running,
        "section_running_header_pct": _pct(section_running, total),
        "section_sentence_like_chunks": section_sentence,
        "section_sentence_like_pct": _pct(section_sentence, total),
        "section_path_missing_chunks": section_path_missing,
        "section_path_missing_pct": _pct(section_path_missing, total),
        "rec_units_by_grade_system": rec_units_by_grade_system,
        "rec_units_without_grade": grade_missing_rec,
        "grade_missing_non_rec_units": grade_missing_non_rec,
        "embedding_over_limit_chunks": len(truncated),
        "embedding_over_limit_pct": _pct(len(truncated), total),
        "rerank_over_limit_chunks": over_either,
        "rerank_over_limit_pct": _pct(over_either, total),
        "non_evidence_chunks": non_evidence_chunks,
        "non_evidence_total": non_evidence_total,
        "non_evidence_pct": _pct(non_evidence_total, total),
        "evidence_eligible_chunks": eligible_chunks,
        "tiny_chunks": tiny,
        "tiny_pct": _pct(tiny, total),
        "huge_chunks": huge,
        "huge_pct": _pct(huge, total),
        "heading_only_chunks": heading_only,
        "heading_only_pct": _pct(heading_only, total),
        "duplicate_chunks": duplicate_chunks,
        "duplicate_pct": _pct(duplicate_chunks, total),
        "pages": page_den,
        "heading_like_lines": heading_like_lines,
        "headings_per_page": (
            round(heading_like_lines / page_den, 3) if page_den else None
        ),
        "font_heading_lines": font_heading_lines,
        "font_headings_per_page": (
            round(font_heading_lines / page_den, 3)
            if font_heading_lines is not None and page_den
            else None
        ),
        "recommendation_units_detected": rec_units_detected,
        "recommendation_phrase_lines": phrase_lines,
        "recommendation_phrase_lines_undetected": phrase_lines_undetected,
        "chunk_max_tokens": int(config.get("chunk_max_tokens", 500)),
    }


def _analyze_document(
    doc: DocumentAuditInput,
    *,
    embed_tokenizer: Any,
    rerank_tokenizer: Any,
    config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pages = sorted(doc.pages or [], key=lambda p: int(p.get("page") or 0))
    boilerplate_keys: set[str] = set()
    if pages:
        try:
            boilerplate_keys = chunker._detect_boilerplate(
                pages,
                band_ratio=float(
                    config.get(
                        "boilerplate_band_ratio",
                        chunker.BOILERPLATE_BAND_RATIO,
                    )
                ),
                min_pages=int(
                    config.get(
                        "boilerplate_min_pages",
                        chunker.BOILERPLATE_MIN_PAGES,
                    )
                ),
                page_ratio=float(
                    config.get(
                        "boilerplate_page_ratio",
                        chunker.BOILERPLATE_PAGE_RATIO,
                    )
                ),
            )
        except Exception:
            boilerplate_keys = set()
    include_header = bool(config.get("embedding_include_header", False))
    include_semantic = bool(config.get("semantic_in_vector", False))
    rerank_char_limit = int(config.get("rerank_char_limit", RERANK_CHAR_LIMIT))
    chunk_max_tokens = int(config.get("chunk_max_tokens", 500))
    records: list[dict[str, Any]] = []
    seen_text: set[str] = set()
    rec_units: set[tuple[int, str]] = set()
    tagged_text_by_page: dict[int, list[str]] = {}
    phrase_total = 0
    phrase_undetected = 0
    use_pages_for_phrases = bool(pages)
    page_count = int(doc.page_count or len(pages) or 0)
    page_signals = {
        int(page_rec.get("page") or 0): evidence_eligibility.analyze_page(
            str(page_rec.get("text") or "")
        )
        for page_rec in pages
    }

    for position, chunk in enumerate(doc.chunks):
        text = str(chunk.get("text") or "").strip()
        page = int(chunk.get("page") or 0)
        is_parent = chunk.get("unitType") == "parent"
        is_table = _chunk_is_table(chunk)
        rec_value = _chunk_recommendation(chunk)
        rec_tagged = rec_value is not None or chunk.get("unitType") == "rec"
        section_raw = chunk.get("section")
        section = " ".join(str(section_raw).split()) if section_raw is not None else ""
        section_missing = not section
        section_path_raw = chunk.get("sectionPath")
        if isinstance(section_path_raw, (list, tuple)):
            section_path = [str(part) for part in section_path_raw]
            section_path_missing = not any(part.strip() for part in section_path)
        else:
            section_path = []
            section_path_missing = section_missing
        grade_system = str(chunk.get("gradeSystem") or "").strip().lower()
        grade_missing = bool((chunk.get("flags") or {}).get("gradeMissing"))
        if is_parent:
            non_evidence_type: str | None = None
            non_evidence_rule: str | None = None
        else:
            non_evidence_type, non_evidence_rule = (
                evidence_eligibility.classify_unit(
                    text,
                    section=section_raw,
                    section_path=section_path or None,
                    page_signals=page_signals.get(page),
                    page_number=page or None,
                    page_count=page_count or None,
                    is_table=is_table,
                    return_reason=True,
                )
            )
        section_running = bool(section) and is_running_header_section(
            section, boilerplate_keys
        )
        section_sentence = bool(section) and is_sentence_like_section(section)
        if is_parent:
            # Parent context units are stored, not embedded or reranked.
            embed_tokens = 0
            raw_tokens = embed_tokenizer.count(text)
            cut_tokens = 0
            rerank_tokens = 0
            rerank_chars = 0
            rerank_over_tokens = False
            rerank_over_chars = False
        else:
            embed_input = chunker.embedding_input(
                chunk,
                include_header=include_header,
                include_semantic=include_semantic,
            )
            rerank_input = str(chunk.get("embeddingText") or "").strip()
            if not rerank_input:
                rerank_input = chunker.embedding_text(chunk)
            if not rerank_input:
                rerank_input = text
            embed_tokens = embed_tokenizer.count(embed_input)
            raw_tokens = embed_tokenizer.count(text)
            cut_tokens = max(0, embed_tokens - int(embed_tokenizer.max_seq_length))
            rerank_tokens = rerank_tokenizer.count(rerank_input)
            rerank_chars = len(rerank_input)
            rerank_over_tokens = rerank_tokens > int(rerank_tokenizer.max_seq_length)
            rerank_over_chars = rerank_chars > rerank_char_limit
        norm = chunker.normalize(text)
        duplicate = bool(norm) and norm in seen_text
        if norm and not is_parent:
            seen_text.add(norm)
        heading_only = (
            not is_parent
            and len(text) < HEADING_ONLY_MAX_CHARS
            and bool(text)
            and chunker.is_heading(text)
        )
        tiny = not is_parent and raw_tokens < TINY_TOKEN_THRESHOLD
        huge = not is_parent and embed_tokens > chunk_max_tokens
        if rec_tagged:
            rec_id = (
                str(rec_value)
                if rec_value is not None
                else f"unit-{chunk.get('chunkIndex', position)}"
            )
            rec_units.add((page, rec_id))
            tagged_text_by_page.setdefault(page, []).append(norm)
        if not use_pages_for_phrases:
            for line in text.splitlines():
                if not RECOMMENDATION_PHRASE_RE.search(line):
                    continue
                phrase_total += 1
                if not rec_tagged:
                    phrase_undetected += 1
        chunk_id = chunk.get("_id")
        if chunk_id is None:
            chunk_id = chunk.get("id")
        if chunk_id is None:
            chunk_id = chunk.get("chunkIndex", position)
        chunk_index = chunk.get("chunkIndex", position)
        records.append(
            {
                "document": doc.name,
                "document_id": doc.document_id,
                "page": page,
                "chunk_id": str(chunk_id),
                "chunk_index": chunk_index,
                "chunk_type": (
                    "parent"
                    if is_parent
                    else "table"
                    if is_table
                    else "recommendation"
                    if rec_tagged
                    else "normal"
                ),
                "unit_type": str(
                    chunk.get("unitType")
                    or (
                        "table"
                        if is_table
                        else "recommendation"
                        if rec_tagged
                        else "normal"
                    )
                ),
                "parent": is_parent,
                "flags": dict(chunk.get("flags") or {}),
                "also_on_pages": list(chunk.get("alsoOnPages") or []),
                "recommendation_grade": str(chunk.get("grade") or ""),
                "table": is_table,
                "recommendation_tagged": rec_tagged,
                "embedding_tokens": embed_tokens,
                "raw_tokens": raw_tokens,
                "cut_tokens": cut_tokens,
                "rerank_tokens": rerank_tokens,
                "rerank_chars": rerank_chars,
                "rerank_over_tokens": rerank_over_tokens,
                "rerank_over_chars": rerank_over_chars,
                "section_missing": section_missing,
                "section_running_header": section_running,
                "section_sentence_like": section_sentence,
                "section_path_missing": section_path_missing,
                "grade_system": grade_system,
                "grade_missing": grade_missing,
                "non_evidence_type": non_evidence_type,
                "non_evidence_rule": non_evidence_rule,
                "tiny": tiny,
                "huge": huge,
                "heading_only": heading_only,
                "duplicate": duplicate,
                "section": _safe_excerpt(section or "", 40),
                "excerpt": _safe_excerpt(text or rerank_input),
                "_norm_text": norm,
            }
        )

    if use_pages_for_phrases:
        tagged_join = {
            page_no: "\n".join(parts)
            for page_no, parts in tagged_text_by_page.items()
        }
        for page_rec in pages:
            page_no = int(page_rec.get("page") or 0)
            joined = tagged_join.get(page_no, "")
            for line in str(page_rec.get("text") or "").splitlines():
                if not RECOMMENDATION_PHRASE_RE.search(line):
                    continue
                phrase_total += 1
                norm_line = chunker.normalize(line)
                if not norm_line or norm_line not in joined:
                    phrase_undetected += 1

    heading_like_lines = _count_heading_like_lines(pages)
    page_den = len(pages) or int(doc.page_count or 0)
    duplicate_chunks = sum(1 for r in records if r["duplicate"])
    summary = _summarize_records(
        records,
        duplicate_chunks=duplicate_chunks,
        page_den=page_den,
        heading_like_lines=heading_like_lines,
        font_heading_lines=doc.font_heading_lines,
        phrase_lines=phrase_total,
        phrase_lines_undetected=phrase_undetected,
        rec_units_detected=len(rec_units),
        config=config,
    )
    summary["name"] = doc.name
    summary["document_id"] = doc.document_id
    summary["page_count"] = int(doc.page_count or page_den)
    summary["pages_with_text"] = len(pages)
    summary["phrase_detection_source"] = (
        "pages" if use_pages_for_phrases else "chunk_text_fallback"
    )
    return summary, records


def audit_documents(
    documents: list[DocumentAuditInput],
    *,
    embed_tokenizer: Any,
    rerank_tokenizer: Any,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Audit a list of in-memory documents and return a JSON-safe report."""
    doc_results: list[dict[str, Any]] = []
    all_records: list[dict[str, Any]] = []
    for doc in documents:
        summary, records = _analyze_document(
            doc,
            embed_tokenizer=embed_tokenizer,
            rerank_tokenizer=rerank_tokenizer,
            config=config,
        )
        doc_results.append(summary)
        all_records.extend(records)

    global_seen: set[str] = set()
    overall_duplicates = 0
    for record in all_records:
        norm = record["_norm_text"]
        if norm and norm in global_seen:
            overall_duplicates += 1
            record["duplicate_overall"] = True
        else:
            if norm:
                global_seen.add(norm)
            record["duplicate_overall"] = False

    page_den = sum(int(d["pages"]) for d in doc_results)
    heading_like = sum(int(d["heading_like_lines"]) for d in doc_results)
    font_values = [
        int(d["font_heading_lines"])
        for d in doc_results
        if d.get("font_heading_lines") is not None
    ]
    font_headings: int | None = sum(font_values) if font_values else None
    overall = _summarize_records(
        all_records,
        duplicate_chunks=overall_duplicates,
        page_den=page_den,
        heading_like_lines=heading_like,
        font_heading_lines=font_headings,
        phrase_lines=sum(int(d["recommendation_phrase_lines"]) for d in doc_results),
        phrase_lines_undetected=sum(
            int(d["recommendation_phrase_lines_undetected"]) for d in doc_results
        ),
        rec_units_detected=sum(
            int(d["recommendation_units_detected"]) for d in doc_results
        ),
        config=config,
    )

    rerank_max = int(rerank_tokenizer.max_seq_length)
    rerank_chars_limit = int(config.get("rerank_char_limit", RERANK_CHAR_LIMIT))

    def severity(record: dict[str, Any]) -> float:
        return (
            int(record["cut_tokens"]) * 10.0
            + max(0, int(record["rerank_tokens"]) - rerank_max) * 2.0
            + max(0, int(record["rerank_chars"]) - rerank_chars_limit) / 50.0
            + (3.0 if record["section_missing"] else 0.0)
            + (2.0 if record["section_running_header"] else 0.0)
            + (2.0 if record["section_sentence_like"] else 0.0)
            + (2.0 if record["tiny"] else 0.0)
            + (2.0 if record["heading_only"] else 0.0)
        )

    ranked = sorted(
        (record for record in all_records if not record.get("parent")),
        key=lambda r: (
            -severity(r),
            -int(r["cut_tokens"]),
            -int(r["embedding_tokens"]),
            str(r["document"]),
            int(r["page"]),
            str(r["chunk_index"]),
        ),
    )[:10]
    worst_examples: list[dict[str, Any]] = []
    for record in ranked:
        flags = [
            flag
            for flag, active in (
                (
                    f"embed_cut>{embed_tokenizer.max_seq_length}",
                    int(record["cut_tokens"]) > 0,
                ),
                (
                    f"rerank_tokens>{rerank_max}",
                    bool(record["rerank_over_tokens"]),
                ),
                (
                    f"rerank_chars>{rerank_chars_limit}",
                    bool(record["rerank_over_chars"]),
                ),
                ("section_missing", bool(record["section_missing"])),
                (
                    "section_running_header",
                    bool(record["section_running_header"]),
                ),
                (
                    "section_sentence_like",
                    bool(record["section_sentence_like"]),
                ),
                ("tiny", bool(record["tiny"])),
                ("huge", bool(record["huge"])),
                ("heading_only", bool(record["heading_only"])),
                ("duplicate", bool(record["duplicate"])),
            )
            if active
        ]
        worst_examples.append(
            {
                "document": record["document"],
                "document_id": record["document_id"],
                "page": record["page"],
                "chunk_id": record["chunk_id"],
                "chunk_index": record["chunk_index"],
                "chunk_type": record["chunk_type"],
                "embedding_tokens": record["embedding_tokens"],
                "cut_tokens": record["cut_tokens"],
                "rerank_tokens": record["rerank_tokens"],
                "rerank_chars": record["rerank_chars"],
                "section": record["section"],
                "flags": flags,
                "severity": round(severity(record), 2),
                "excerpt": record["excerpt"],
            }
        )

    chunker_strategy = str(
        config.get("chunker_strategy") or "page_bounded_v2"
    ).strip().lower()
    chunker_version = (
        chunker.CHUNKER_VERSION_V3
        if chunker_strategy in chunker.STRUCTURE_V3_STRATEGIES
        else chunker.CHUNKER_VERSION
    )
    config_out = {
        "embedding_model": embed_tokenizer.name,
        "embedding_tokenizer": embed_tokenizer.info(),
        "embedding_include_header": bool(
            config.get("embedding_include_header", False)
        ),
        "embedding_header_content": chunker.normalize_header_content(
            config.get("embedding_header_content", "basic")
        ),
        "semantic_in_vector": bool(config.get("semantic_in_vector", False)),
        "embedding_max_seq_length": int(embed_tokenizer.max_seq_length),
        "reranker_model": rerank_tokenizer.name,
        "reranker_tokenizer": rerank_tokenizer.info(),
        "reranker_max_length": rerank_max,
        "reranker_char_limit": rerank_chars_limit,
        "chunk_max_tokens": int(config.get("chunk_max_tokens", 500)),
        "chunk_structure_enabled": bool(
            config.get("chunk_structure_enabled", False)
        ),
        "chunker_strategy": chunker_strategy,
        "chunker_version": chunker_version,
        "chunk_target_tokens": int(config.get("chunk_target_tokens", 220)),
        "semantic_summaries_included": False,
    }
    return {
        "config": config_out,
        "definitions": DEFINITIONS,
        "documents": doc_results,
        "overall": overall,
        "worst_examples": worst_examples,
    }


def load_workspace_documents(
    workspace_id: str,
    *,
    mongo_uri: str | None = None,
    db_name: str | None = None,
    include_deleted: bool = False,
) -> list[DocumentAuditInput]:
    """Read a workspace's chunks and pages from MongoDB (read-only)."""
    from pymongo import MongoClient

    from app.core.config import get_settings

    settings = get_settings()
    client = MongoClient(
        mongo_uri or settings.mongodb_uri,
        serverSelectionTimeoutMS=int(settings.mongodb_timeout_ms),
    )
    try:
        db = client[db_name or settings.mongodb_db]
        doc_rows = list(db.documents.find({"workspaceId": workspace_id}))
        names = {
            str(doc.get("_id")): str(
                doc.get("fileName") or doc.get("title") or doc.get("_id")
            )
            for doc in doc_rows
        }
        page_counts = {
            str(doc.get("_id")): doc.get("pageCount") for doc in doc_rows
        }
        query: dict[str, Any] = {"workspaceId": workspace_id}
        if not include_deleted:
            query["status"] = {"$ne": "deleted"}
        chunk_rows = list(
            db.chunks.find(query, {"embedding": 0}).sort(
                [("documentId", 1), ("chunkIndex", 1)]
            )
        )
        chunks_by_doc: dict[str, list[dict[str, Any]]] = {}
        for chunk in chunk_rows:
            doc_id = str(chunk.get("documentId") or "")
            chunks_by_doc.setdefault(doc_id, []).append(chunk)
        if not chunks_by_doc:
            raise SystemExit(
                f"No chunks found for workspace {workspace_id} "
                f"in database {db_name or settings.mongodb_db}"
            )
        pages_by_doc: dict[str, list[dict[str, Any]]] = {}
        doc_ids = list(chunks_by_doc)
        page_rows = db.document_pages.find(
            {
                "workspaceId": workspace_id,
                "documentId": {"$in": doc_ids},
            }
        ).sort([("documentId", 1), ("page", 1)])
        for page in page_rows:
            doc_id = str(page.get("documentId") or "")
            pages_by_doc.setdefault(doc_id, []).append(page)
        inputs: list[DocumentAuditInput] = []
        for doc_id in sorted(
            chunks_by_doc, key=lambda key: names.get(key, key)
        ):
            inputs.append(
                DocumentAuditInput(
                    document_id=doc_id,
                    name=names.get(doc_id, doc_id),
                    chunks=chunks_by_doc[doc_id],
                    pages=pages_by_doc.get(doc_id, []),
                    font_heading_lines=None,
                    page_count=page_counts.get(doc_id),
                )
            )
        return inputs
    finally:
        client.close()


def _collect_pdf_paths(
    pdf_args: list[str] | None, pdf_dir: str | None
) -> list[Path]:
    paths: list[Path] = []
    for item in pdf_args or []:
        path = Path(item)
        if path.is_dir():
            paths.extend(sorted(path.rglob("*.pdf")))
        elif path.exists():
            paths.append(path)
        else:
            raise SystemExit(f"PDF path not found: {item}")
    if pdf_dir:
        directory = Path(pdf_dir)
        if not directory.is_dir():
            raise SystemExit(f"PDF directory not found: {pdf_dir}")
        paths.extend(sorted(directory.rglob("*.pdf")))
    seen: set[str] = set()
    unique: list[Path] = []
    for path in paths:
        key = str(path.resolve()).lower()
        if key not in seen:
            seen.add(key)
            unique.append(path)
    if not unique:
        raise SystemExit("No PDF files found")
    return sorted(unique, key=lambda p: str(p.resolve()).lower())


def _fmt_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}"


def _fmt_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _doc_label(name: str, width: int) -> str:
    if len(name) <= width:
        return name.ljust(width)
    return name[: max(1, width - 3)] + "..." if width > 3 else name[:width]


def format_report(result: dict[str, Any]) -> str:
    """Render the compact human-readable tables for the audit result."""
    cfg = result["config"]
    embed_info = cfg["embedding_tokenizer"]
    rerank_info = cfg["reranker_tokenizer"]
    lines: list[str] = []
    lines.append(
        f"Embedding: {cfg['embedding_model']} | max_seq_length="
        f"{cfg['embedding_max_seq_length']} ({embed_info.get('max_seq_length_source') or 'unknown'}) "
        f"| include_header={cfg['embedding_include_header']}"
        f" | header_content={cfg.get('embedding_header_content', 'basic')}"
        f" | semantic_in_vector={cfg.get('semantic_in_vector', False)}"
    )
    lines.append(
        f"Embed tokenizer: {embed_info['source']} | max_seq_length="
        f"{embed_info['max_seq_length']}"
    )
    lines.append(
        f"Rerank: {cfg['reranker_model']} | limit="
        f"{cfg['reranker_max_length']} tokens / {cfg['reranker_char_limit']} chars"
    )
    lines.append(
        f"Rerank tokenizer: {rerank_info['source']} | chunk_max_tokens="
        f"{cfg['chunk_max_tokens']} | chunker_version={cfg['chunker_version']}"
    )
    estimated_embed = bool(embed_info.get("counts_estimated"))
    estimated_rerank = bool(rerank_info.get("counts_estimated"))
    if estimated_embed or estimated_rerank:
        lines.append(
            "WARNING: TOKENIZER ESTIMATE IN USE (model download/load failed); "
            "token counts and truncation rates are approximate."
        )
        if estimated_embed:
            lines.append(f"  embed fallback: {embed_info['source']}")
        if estimated_rerank:
            lines.append(f"  rerank fallback: {rerank_info['source']}")
    lines.append("")

    docs = list(result["documents"])
    rows = [dict(doc, name=doc["name"]) for doc in docs]
    rows.append(dict(result["overall"], name="OVERALL"))
    width = max([24, *(len(r["name"]) for r in rows)])
    width = min(width, 38)

    lines.append("Chunks, token lengths, truncation and section quality")
    header1 = (
        f"{'document':<{width}} {'chunks':>6} {'N/T/R':>11} "
        f"{'tokMin':>6} {'tokP50':>6} {'tokP90':>6} {'tokMax':>6} "
        f"{'embed>%':>8} {'cutAll/Tr':>10} "
        f"{'rrTok%':>7} {'rrChr%':>7} {'rrAny%':>7} "
        f"{'secNone%':>8} {'secRun%':>7} {'secSnt%':>7}"
    )
    lines.append(header1)
    lines.append("-" * len(header1))
    for row in rows:
        tokens = row["embedding_input_tokens"]
        types = row["by_type"]
        type_str = (
            f"{types['normal']}/{types['table']}/{types['recommendation']}"
        )
        lines.append(
            f"{_doc_label(row['name'], width):<{width}} "
            f"{row['chunk_count']:>6} "
            f"{type_str:>11} "
            f"{tokens['min']:>6} {tokens['median']:>6} {tokens['p90']:>6} "
            f"{tokens['max']:>6} "
            f"{_fmt_pct(row['embedding_truncated_pct']):>8} "
            f"{row['embedding_avg_cut_tokens_all']:.1f}/"
            f"{row['embedding_avg_cut_tokens_truncated']:.1f} "
            f"{_fmt_pct(row['rerank_exceeds_tokens_pct']):>7} "
            f"{_fmt_pct(row['rerank_exceeds_chars_pct']):>7} "
            f"{_fmt_pct(row['rerank_exceeds_either_pct']):>7} "
            f"{_fmt_pct(row['section_missing_pct']):>8} "
            f"{_fmt_pct(row['section_running_header_pct']):>7} "
            f"{_fmt_pct(row['section_sentence_like_pct']):>7}"
        )
    lines.append("")
    structured = any(
        any(
            row.get("by_unit_type", {}).get(key, 0)
            for key in ("rec", "child", "parent", "merged")
        )
        for row in rows
    )
    if structured:
        lines.append("Structure-first units and QA flags (chunker v3)")
        header_s = (
            f"{'document':<{width}} {'rec':>5} {'child':>5} {'table':>5} "
            f"{'parent':>6} {'merged':>6} {'overLim':>7} {'gradeMiss':>9} "
            f"{'figAdj':>6} {'headFont':>8} {'alsoPgs':>7}"
        )
        lines.append(header_s)
        lines.append("-" * len(header_s))
        for row in rows:
            counts = row.get("by_unit_type", {})
            lines.append(
                f"{_doc_label(row['name'], width):<{width}} "
                f"{counts.get('rec', 0):>5} {counts.get('child', 0):>5} "
                f"{counts.get('table', 0):>5} {counts.get('parent', 0):>6} "
                f"{counts.get('merged', 0):>6} "
                f"{row.get('over_limit_chunks', 0):>7} "
                f"{row.get('grade_missing_chunks', 0):>9} "
                f"{row.get('figure_adjacent_chunks', 0):>6} "
                f"{row.get('heading_font_disagreement_chunks', 0):>8} "
                f"{row.get('also_on_pages_chunks', 0):>7}"
            )
        lines.append("")
    lines.append(
        "Quality, headings and recommendation detection "
        "(headings/page = heuristic vs font-size diagnostic)"
    )
    header2 = (
        f"{'document':<{width}} {'tiny<40':>7} {'huge':>5} {'headOnly':>8} "
        f"{'dup':>5} {'head/pg':>8} {'font/pg':>8} "
        f"{'recDet':>7} {'recPhr':>7} {'recMiss':>7}"
    )
    lines.append(header2)
    lines.append("-" * len(header2))
    for row in rows:
        lines.append(
            f"{_doc_label(row['name'], width):<{width}} "
            f"{row['tiny_chunks']:>7} {row['huge_chunks']:>5} "
            f"{row['heading_only_chunks']:>8} {row['duplicate_chunks']:>5} "
            f"{_fmt_rate(row['headings_per_page']):>8} "
            f"{_fmt_rate(row['font_headings_per_page']):>8} "
            f"{row['recommendation_units_detected']:>7} "
            f"{row['recommendation_phrase_lines']:>7} "
            f"{row['recommendation_phrase_lines_undetected']:>7}"
        )
    lines.append("")
    lines.append("Worst 10 examples (short excerpts only)")
    header3 = (
        f"{'#':>2} {'document':<24} {'page':>4} {'idx':>5} {'type':<14} "
        f"{'tok':>5} {'cut':>4} {'rrTok':>5} {'rrChr':>5} "
        f"{'section':<22} {'flags':<34} excerpt"
    )
    lines.append(header3)
    lines.append("-" * len(header3))
    for index, item in enumerate(result["worst_examples"], start=1):
        flags = ",".join(item["flags"]) or "-"
        lines.append(
            f"{index:>2} {_doc_label(item['document'], 24):<24} "
            f"{item['page']:>4} {str(item['chunk_index']):>5} "
            f"{item['chunk_type']:<14} {item['embedding_tokens']:>5} "
            f"{item['cut_tokens']:>4} {item['rerank_tokens']:>5} "
            f"{item['rerank_chars']:>5} "
            f"{_doc_label(item['section'] or '-', 22):<22} "
            f"{_doc_label(flags, 34):<34} {item['excerpt']}"
        )
    lines.append("")
    lines.append(
        "Task 2 audit rows: sectionPath, adapter coverage, limits and grade flags"
    )
    header4 = (
        f"{'document':<{width}} {'secPathNone%':>12} {'idsa':>5} {'kdigo':>5} "
        f"{'ssc':>5} {'esc':>5} {'gen':>5} {'unset':>5} "
        f"{'embOver':>7} {'rrOver%':>8} {'recNoGrade':>10} {'nonRecNoGrade':>13}"
    )
    lines.append(header4)
    lines.append("-" * len(header4))
    for row in rows:
        adapters = row.get("rec_units_by_grade_system", {})
        lines.append(
            f"{_doc_label(row['name'], width):<{width}} "
            f"{_fmt_pct(row.get('section_path_missing_pct')):>12} "
            f"{adapters.get('idsa', 0):>5} {adapters.get('kdigo', 0):>5} "
            f"{adapters.get('ssc', 0):>5} {adapters.get('esc', 0):>5} "
            f"{adapters.get('generic', 0):>5} "
            f"{adapters.get('unset', 0):>5} "
            f"{row.get('embedding_over_limit_chunks', 0):>7} "
            f"{_fmt_pct(row.get('rerank_over_limit_pct')):>8} "
            f"{row.get('rec_units_without_grade', 0):>10} "
            f"{row.get('grade_missing_non_rec_units', 0):>13}"
        )
    lines.append("")
    lines.append(
        "Non-evidence classifier counts (Task 2 audit only; no policy applied)"
    )
    header5 = (
        f"{'document':<{width}} {'eligible':>8} {'nonEv':>6} {'nonEv%':>7} "
        f"{'cover':>5} {'toc':>5} {'refs':>5} {'acks':>5} {'abbr':>5} {'index':>5}"
    )
    lines.append(header5)
    lines.append("-" * len(header5))
    for row in rows:
        counts = row.get("non_evidence_chunks", {})
        lines.append(
            f"{_doc_label(row['name'], width):<{width}} "
            f"{row.get('evidence_eligible_chunks', 0):>8} "
            f"{row.get('non_evidence_total', 0):>6} "
            f"{_fmt_pct(row.get('non_evidence_pct')):>7} "
            f"{counts.get('cover', 0):>5} {counts.get('toc', 0):>5} "
            f"{counts.get('references', 0):>5} "
            f"{counts.get('acknowledgements', 0):>5} "
            f"{counts.get('abbreviations', 0):>5} "
            f"{counts.get('index', 0):>5}"
        )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure chunk truncation, section quality and recommendation "
            "detection for a workspace or PDF corpus."
        )
    )
    parser.add_argument(
        "target",
        nargs="?",
        help="workspace id or PDF path (or use --workspace/--pdf/--pdf-dir)",
    )
    parser.add_argument("--workspace", help="workspace id to read chunks from MongoDB")
    parser.add_argument(
        "--pdf", action="append", default=[], help="PDF path (repeatable)"
    )
    parser.add_argument(
        "--pdf-dir", help="directory of PDFs to parse and chunk in memory"
    )
    parser.add_argument(
        "--json", dest="json_path", help="write the full JSON report to this path (or '-')"
    )
    parser.add_argument("--mongo-uri", help="override MONGODB_URI")
    parser.add_argument("--db", help="override MONGODB_DB")
    parser.add_argument(
        "--include-deleted",
        action="store_true",
        help="include status=deleted chunks in workspace mode",
    )
    parser.add_argument(
        "--chunk-structure",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="override CHUNK_STRUCTURE_ENABLED for PDF mode",
    )
    parser.add_argument(
        "--chunker-strategy",
        choices=["page_bounded_v2", "structure_v3"],
        default=None,
        help="override CHUNKER_STRATEGY for PDF mode",
    )
    parser.add_argument(
        "--embedding-header-content",
        choices=["basic", "structured"],
        default=None,
        help="override EMBEDDING_HEADER_CONTENT for PDF mode",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    if args.workspace and (args.pdf or args.pdf_dir):
        raise SystemExit("Use either --workspace or --pdf/--pdf-dir, not both")
    if args.target and (args.workspace or args.pdf or args.pdf_dir):
        raise SystemExit("Use a positional target or flags, not both")

    workspace_id: str | None = None
    pdf_paths: list[Path] = []
    if args.workspace:
        workspace_id = args.workspace
    elif args.pdf or args.pdf_dir:
        pdf_paths = _collect_pdf_paths(args.pdf, args.pdf_dir)
    elif args.target:
        target_path = Path(args.target)
        if target_path.exists():
            pdf_paths = _collect_pdf_paths([args.target], None)
        else:
            workspace_id = args.target
    else:
        raise SystemExit("Provide a workspace id or a PDF path (--pdf/--pdf-dir)")

    from app.core.config import get_settings

    settings = get_settings()
    structure_enabled = bool(
        getattr(settings, "chunk_structure_enabled", False)
    )
    if args.chunk_structure is not None:
        structure_enabled = bool(args.chunk_structure)
    rerank_char_limit = min(
        int(getattr(settings, "rerank_max_chars", RERANK_CHAR_LIMIT)),
        RERANK_CHAR_LIMIT,
    )
    chunker_strategy = str(
        getattr(settings, "chunker_strategy", "page_bounded_v2")
    )
    if args.chunker_strategy is not None:
        chunker_strategy = str(args.chunker_strategy)
    chunk_target_tokens = int(getattr(settings, "chunk_target_tokens", 220))
    header_content = chunker.normalize_header_content(
        getattr(settings, "embedding_header_content", "basic")
    )
    if args.embedding_header_content is not None:
        header_content = chunker.normalize_header_content(
            args.embedding_header_content
        )
    config = {
        "embedding_include_header": bool(settings.embedding_include_header),
        "embedding_header_content": header_content,
        "semantic_in_vector": bool(
            getattr(settings, "semantic_in_vector", False)
        ),
        "chunk_max_tokens": int(settings.chunk_max_tokens),
        "chunk_structure_enabled": structure_enabled,
        "chunker_strategy": chunker_strategy,
        "chunk_target_tokens": chunk_target_tokens,
        "rerank_char_limit": rerank_char_limit,
        "boilerplate_band_ratio": float(settings.chunk_boilerplate_band_ratio),
        "boilerplate_min_pages": int(settings.chunk_boilerplate_min_pages),
        "boilerplate_page_ratio": float(settings.chunk_boilerplate_page_ratio),
    }
    embed_tokenizer = load_embedding_tokenizer(settings.embedding_model)
    rerank_model = os.getenv("RERANK_MODEL", RERANK_MODEL_DEFAULT)
    rerank_tokenizer = load_reranker_tokenizer(
        rerank_model, fallback=embed_tokenizer
    )

    start = datetime.now(UTC)
    if workspace_id:
        inputs = load_workspace_documents(
            workspace_id,
            mongo_uri=args.mongo_uri,
            db_name=args.db,
            include_deleted=args.include_deleted,
        )
        mode = "workspace"
        source: dict[str, Any] = {"workspace_id": workspace_id}
    else:
        inputs = []
        for index, pdf_path in enumerate(pdf_paths, start=1):
            print(
                f"[parse] {index}/{len(pdf_paths)} {pdf_path.name}",
                file=sys.stderr,
                flush=True,
            )
            inputs.append(
                build_document_from_pdf(
                    pdf_path,
                    settings,
                    plan={
                        "structureEnabled": structure_enabled,
                        "chunkerStrategy": chunker_strategy,
                        "targetTokens": chunk_target_tokens,
                        "embeddingHeaderContent": header_content,
                    },
                    token_counter=embed_tokenizer,
                )
            )
        mode = "pdf"
        source = {"pdf_count": len(pdf_paths)}
    result = audit_documents(
        inputs,
        embed_tokenizer=embed_tokenizer,
        rerank_tokenizer=rerank_tokenizer,
        config=config,
    )
    result = {
        "generated_at": start.isoformat(),
        "mode": mode,
        "source": source,
        **result,
    }
    if args.json_path:
        payload = json.dumps(result, ensure_ascii=False, indent=2)
        if args.json_path == "-":
            sys.stdout.write(payload + "\n")
            return 0
        Path(args.json_path).write_text(payload + "\n", encoding="utf-8")
        print(f"[json] wrote {args.json_path}", file=sys.stderr)
    print(format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
