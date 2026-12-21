"""Tokenizer-only truncation check for embedder profiles on S2 units.

Downloads only tokenizers (never model weights) at each profile's pinned
revision, applies the profile's document prefix and counts tokens the same way
the inference server does before truncation.  Run this before any model
inference (Task E1/E2).

Usage:
    python scripts/check_embedder_truncation.py \
        --chunks-cache /path/to/icu_chunks_script_cache.json \
        --pages-json /path/to/icu_pages.json \
        --md docs/chunking/E1_TRUNCATION_CHECK.md \
        --json /path/to/e1_truncation.json
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
API_DIR = REPO_ROOT / "services" / "api"
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from app.rag import chunker, evidence_eligibility  # noqa: E402
from app.rag.embedder_profiles import (  # noqa: E402
    DEFAULT_EMBEDDER_ID,
    candidate_embedder_ids,
    get_embedder_profile,
)

DEFAULT_PROFILE_KEY = "structure_v3|target=220|header=basic|max=500"


def _percentile(sorted_values: list[int], fraction: float) -> int:
    if not sorted_values:
        return 0
    index = min(len(sorted_values) - 1, max(0, round(fraction * (len(sorted_values) - 1))))
    return int(sorted_values[index])


def load_units(
    chunks_cache: Path,
    profile_key: str,
    pages_json: Path | None,
) -> list[dict[str, Any]]:
    """Return non-parent S2 units with embedding input and eligibility."""
    cache = json.loads(chunks_cache.read_text(encoding="utf-8"))
    signals_by_doc: dict[str, dict[int, Any]] = {}
    page_counts: dict[str, int] = {}
    if pages_json is not None and pages_json.is_file():
        pages = json.loads(pages_json.read_text(encoding="utf-8"))
        for item in pages:
            document_id = str(item.get("documentId") or "")
            signals_by_doc[document_id] = {
                int(page.get("page") or 0): evidence_eligibility.analyze_page(
                    str(page.get("text") or "")
                )
                for page in item.get("pages") or []
            }
            page_counts[document_id] = int(item.get("pageCount") or 0)
    units: list[dict[str, Any]] = []
    for document_id in sorted(cache):
        chunks = cache[document_id].get(profile_key)
        if chunks is None:
            raise SystemExit(f"profile key {profile_key!r} missing for {document_id}")
        signals = signals_by_doc.get(document_id, {})
        page_count = page_counts.get(document_id)
        for index, chunk in enumerate(chunks):
            if str(chunk.get("unitType") or "") == "parent":
                continue
            text = chunker.embedding_input(
                chunk, include_header=False, include_semantic=False
            )
            unit_type = str(chunk.get("unitType") or "")
            non_evidence_type = evidence_eligibility.classify_unit(
                str(chunk.get("text") or "").strip(),
                section=str(chunk.get("section") or "") or None,
                section_path=[str(part) for part in (chunk.get("sectionPath") or [])]
                or None,
                page_signals=signals.get(int(chunk.get("page") or 0)),
                page_number=int(chunk.get("page") or 0) or None,
                page_count=page_count,
                is_table=unit_type == "table" or bool(chunk.get("table")),
            )
            units.append(
                {
                    "id": f"{document_id}#{index}",
                    "documentId": document_id,
                    "page": int(chunk.get("page") or 0),
                    "unitType": unit_type,
                    "embeddingInput": text,
                    "evidenceEligible": non_evidence_type is None,
                    "nonEvidenceType": non_evidence_type,
                }
            )
    return units


def check_profile(
    profile_id: str, units: list[dict[str, Any]]
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    profile = get_embedder_profile(profile_id)
    model = profile.document_model
    revision = profile.document_revision
    tokenizer = AutoTokenizer.from_pretrained(
        model, revision=revision, trust_remote_code=False
    )
    tokenizer.model_max_length = 10**9
    max_len = profile.document_max_seq_length
    effective_limit = max_len - 1 if profile.append_eos else max_len
    prefix = profile.prefix_for("document")
    prefix_tokens = (
        len(tokenizer(prefix, add_special_tokens=True)["input_ids"]) if prefix else 0
    )
    counts: list[int] = []
    over_all: list[dict[str, Any]] = []
    eligible_counts: list[int] = []
    over_eligible = 0
    for unit in units:
        text = prefix + unit["embeddingInput"]
        ids = tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
            padding=False,
            return_attention_mask=False,
        )["input_ids"]
        count = len(ids)
        counts.append(count)
        if unit["evidenceEligible"]:
            eligible_counts.append(count)
            if count > effective_limit:
                over_eligible += 1
        if count > effective_limit:
            over_all.append(
                {
                    "id": unit["id"],
                    "tokens": count,
                    "unitType": unit["unitType"],
                    "evidenceEligible": unit["evidenceEligible"],
                }
            )
    ordered = sorted(counts)
    eligible_ordered = sorted(eligible_counts)
    total = len(counts)
    over = len(over_all)
    over_all.sort(key=lambda item: item["tokens"], reverse=True)
    return {
        "id": profile.id,
        "status": profile.status,
        "loader": profile.loader,
        "pooling": profile.pooling,
        "documentModel": model,
        "documentRevision": revision,
        "maxLength": max_len,
        "effectiveLimit": effective_limit,
        "appendEos": profile.append_eos,
        "documentPrefix": prefix,
        "prefixTokens": prefix_tokens,
        "totalUnits": total,
        "truncatedUnits": over,
        "truncatedPct": round(100.0 * over / total, 2) if total else 0.0,
        "minTokens": ordered[0] if ordered else 0,
        "p50Tokens": _percentile(ordered, 0.50),
        "p90Tokens": _percentile(ordered, 0.90),
        "p95Tokens": _percentile(ordered, 0.95),
        "p99Tokens": _percentile(ordered, 0.99),
        "maxTokens": ordered[-1] if ordered else 0,
        "eligibleUnits": len(eligible_counts),
        "eligibleTruncatedUnits": over_eligible,
        "eligibleTruncatedPct": (
            round(100.0 * over_eligible / len(eligible_counts), 2)
            if eligible_counts
            else 0.0
        ),
        "eligibleMaxTokens": eligible_ordered[-1] if eligible_ordered else 0,
        "eligibleP99Tokens": _percentile(eligible_ordered, 0.99),
        "worstOverLimit": over_all[:10],
    }


def render_markdown(
    results: list[dict[str, Any]], units: list[dict[str, Any]], profile_key: str
) -> str:
    total = len(units)
    eligible = sum(1 for unit in units if unit["evidenceEligible"])
    lines = [
        "# E1 tokenizer-only truncation check (S2 embeddable units)",
        "",
        f"- Chunk profile: `{profile_key}`",
        f"- Units: {total} non-parent S2 embeddable units "
        f"({eligible} evidence-eligible under `NON_EVIDENCE_POLICY=exclude`)",
        "- Method: tokenizer files only at each pinned revision (no model weights); "
        "document prefix applied; `add_special_tokens=True`, no truncation, "
        "token count compared with the profile's document max length "
        "(BMRetriever counts against `max_length - 1` because the server "
        "appends EOS after truncation).",
        "",
        "| Profile | Status | Loader | Document model | Rev (8) | Limit | "
        "Truncated all | Truncated eligible | p50 | p95 | Max |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        lines.append(
            f"| `{result['id']}` | {result['status']} | {result['loader']} | "
            f"`{result['documentModel']}` | "
            f"`{result['documentRevision'][:8]}` | {result['maxLength']} | "
            f"{result['truncatedUnits']}/{result['totalUnits']} "
            f"({result['truncatedPct']:.2f}%) | "
            f"{result['eligibleTruncatedUnits']}/{result['eligibleUnits']} "
            f"({result['eligibleTruncatedPct']:.2f}%) | "
            f"{result['p50Tokens']} | {result['p95Tokens']} | "
            f"{result['maxTokens']} |"
        )
    lines.extend(["", "## Worst over-limit units", ""])
    for result in results:
        if not result["worstOverLimit"]:
            lines.append(f"- `{result['id']}`: none over limit")
            continue
        sample = ", ".join(
            f"`{item['id']}`={item['tokens']}"
            + ("" if item["evidenceEligible"] else " (non-evidence)")
            for item in result["worstOverLimit"][:5]
        )
        lines.append(
            f"- `{result['id']}` (limit {result['effectiveLimit']}): {sample}"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--chunks-cache",
        type=Path,
        default=Path(tempfile.gettempdir()) / "icu_chunks_script_cache.json",
    )
    parser.add_argument(
        "--pages-json",
        type=Path,
        default=Path(tempfile.gettempdir()) / "icu_pages.json",
    )
    parser.add_argument("--profile-key", default=DEFAULT_PROFILE_KEY)
    parser.add_argument(
        "--profiles",
        nargs="*",
        default=[DEFAULT_EMBEDDER_ID, *candidate_embedder_ids()],
    )
    parser.add_argument("--md", type=Path)
    parser.add_argument("--json", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    units = load_units(args.chunks_cache, args.profile_key, args.pages_json)
    results = [check_profile(profile_id, units) for profile_id in args.profiles]
    markdown = render_markdown(results, units, args.profile_key)
    print(markdown)
    if args.md:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text(markdown, encoding="utf-8")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(
                {
                    "profileKey": args.profile_key,
                    "totalUnits": len(units),
                    "eligibleUnits": sum(
                        1 for unit in units if unit["evidenceEligible"]
                    ),
                    "results": results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
