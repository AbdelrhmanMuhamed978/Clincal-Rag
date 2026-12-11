# Phase 0 behaviour changes

This document records the behaviour changes in commit **`fix: restore green
backend baseline and pre-existing test/type fixes`**. That commit also records
pre-existing, uncommitted feature work that was already present in the working
tree; see [Scope](#scope) for the boundary. The Phase 0 heading fix is covered
by `services/api/tests/test_chunker_phase0.py`.

## Scope

The working tree before Phase 0 already contained a large uncommitted chunking
and retrieval rewrite. `git show HEAD` therefore is **not** a valid "before"
baseline for the Phase 0 heading fix: it predates that rewrite. The chunker
comparison below reconstructs the exact pre-Phase-0 `is_heading` function and
holds the rest of the chunker constant. The reconstructed function is preserved
verbatim in the test helper so the comparison is reproducible.

The commit also records that pre-existing feature work (chunk recommendation
segmentation, table cleanup, context headers, MMR, semantic gate, PHI NER,
retention, Groq, OpenTelemetry, evaluation scripts). Those features were already
in the working tree; they are listed in the appendix, not re-reviewed here.

## Summary

| File | Function / symbol | Before | After | Why | Test |
|---|---|---|---|---|---|
| `services/api/app/rag/chunker.py` | `is_heading` | Any line with `<= 3` words and no numeric/table prefix was rejected as a running header, including `Hemodynamics`, `Antimicrobials` and `European Heart Journal`. | Short title-case lines are headings again. `Title`, `Contents`, `Table of Contents`, URLs, copyright lines, download notices and lone page numbers are explicitly rejected. | Restore section labels that the pre-existing rewrite suppressed; stop front-matter titles becoming sections. | `test_chunker_phase0.py::test_short_section_heading_changes_only_section`, `::test_running_header_changes_only_section`, `::test_title_and_toc_are_not_headings`, `::test_header_free_page_has_identical_text_and_hash` |
| `services/api/app/rag/pdf_repair.py` | `page_content` | `page.rect.width` raised `AttributeError` on lightweight/fake pages without `.rect`. | `getattr(page, "rect", None)` with a 612 pt letter-width fallback. | Column detection must not crash on pages that omit layout geometry. | `test_pdf_repair.py::test_page_content_handles_page_without_rect` (and the existing fake-page repair test) |
| `services/api/app/api/v1/auth.py` | module import | `from __future__ import annotations` made FastAPI/Pydantic treat `RegisterIn` as an unresolved forward reference during OpenAPI generation. | Future import removed; annotations are evaluated at import time. | `GET /openapi.json` must build; the contract test failed before this. | `test_contract.py::test_openapi_contract_paths` |
| `services/api/app/api/v1/assistant.py` | `chat` route | Streamed response annotation was treated as a response model; Pydantic failed on the forward reference. | `@router.post("/assistant/chat", response_model=None)` and no future import. | Streaming endpoints must not contribute a JSON response model to OpenAPI. | `test_contract.py::test_openapi_contract_paths` |
| `services/api/app/services/analysis.py` | imports / retrieval loop | Unsorted import block; loop variable named `docs` shadowed the repository module name. | Merged `phi, pipeline, query_expansion` import; renamed the local to `vector_docs`. | Ruff clean, no shadowing. No runtime behaviour change. | `ruff check app tests`; existing pipeline/retrieval tests |
| `services/api/app/services/files.py` | `aiofiles` import | Blanket `# type: ignore[import-untyped]`. | Real stubs via `types-aiofiles`; ignore removed. | Mypy clean without suppressing the import. | `mypy app`; file upload tests |
| `services/api/pyproject.toml` | dev/extras | No `types-aiofiles`; no `otel`/`phi` extras. | Added `types-aiofiles`, `otel` and `phi` extras. | Reproducible type checking and optional dependencies. | CI install step; mypy |
| `services/api/app/core/config.py` | `Settings` | See the settings table below. | See the settings table below. | Align defaults with the intended retrieval/safety posture and expose the new provider/retention fields. | `test_env_example.py` (Tier 1), `test_config_external_models.py`; existing provider/retention tests |

## Settings changes

These fields are part of the pre-existing feature work recorded in this commit,
not Phase 0 fixes. The table is included because they change runtime defaults.
Tier 1 values are guarded by `services/api/tests/test_env_example.py`; external
model parsing is covered by `test_config_external_models.py`. Feature tests for
retrieval, chunking, semantic gate, PHI, retention and providers are listed in
the appendix. The optional OTEL path is disabled by default and has no dedicated
test yet; that is an open item, not a tested Phase 0 change.

| Setting | Before | After | Effect |
|---|---|---|---|
| `llm_provider` | `colab` or `external` | `colab`, `external` or `groq` | Groq is a selectable generation provider. |
| `inference_mode` | absent | `hybrid` (`on_prem` blocks external providers) | Server-side PHI egress switch. |
| `hybrid_search_enabled` | `False` | `True` | Vector + text retrieval is on by default. |
| `rerank_max_chars` | `2000` | `4000` | Longer chunks are reranked instead of truncated. |
| `mmr_enabled` / `mmr_lambda` / `section_cap` | absent | `True` / `0.7` / `3` | Post-rerank diversity and section cap. |
| `chunk_context_headers` | absent | `True` | Embedding input carries document/section/page context. |
| `chunk_semantic_enabled` / `chunk_semantic_max_chunks` | absent | `True` / `120` | Optional per-chunk meaning/population summaries. |
| `semantic_gate_enabled` | absent | `True` | Reject-only second entailment gate. |
| `phi_ner_enabled` | absent | `False` | Optional Presidio PERSON detection. |
| `colab_llm_model` / `colab_context_window` / `colab_max_output` | absent | `Qwen/Qwen3-4B-Instruct-2507` / `8192` / `2048` | Local provider identity and limits. |
| `embedding_include_header` | absent | `False` | Vector input excludes the context header by default. |
| `groq_*` | absent | base URL, empty key, `openai/gpt-oss-120b`, model list, 90 s, 16000 tokens | Groq provider defaults. |
| `retention_*_days` | absent | `365` / `90` / `365` / `2555` | Run/job/conversation/audit retention. |
| `otel_*` | absent | disabled, `clinical-rag`, empty endpoint | Optional OpenTelemetry. |

`EXTERNAL_LLM_MODELS` is unchanged in code (`gpt-4.1-mini,gpt-4.1,gpt-4o-mini`)
and is now identical in `.env.example`. Empty means "keep the provider's
advertised order"; when the provider is unreachable, the static fallback is
`EXTERNAL_LLM_MODEL`. The canonical explanation lives in
`services/api/app/core/config.py`; `.env.example` points there.

## Chunker before/after

Samples use `chunk_pages(..., max_tokens=120, plan={"preserveTables": True,
"maxTokens": 120})`, which exercises the default `minTokens=80` merge path.

### Header-free page with formatted headings

Every line is classified identically before and after the fix, so the chunk text
and hash are identical:

```text
text:    "# Hemodynamics\nIn adults ... 65 mmHg.\n# Antimicrobials\n..."
section: "Hemodynamics"
sha256:  c6f3c3f2cec5e9368bff49603d9bd1e1552d02a05b32413033861ee39735ee6d
```

### Header-free page with a short section label (`Hemodynamics`)

```text
before: text "Hemodynamics\nIn adults ..."  section null      hash 03bb7d7e...
after:  text "Hemodynamics\nIn adults ..."  section "Hemodynamics" hash 03bb7d7e...
```

Only `section` changes. Text and `contentHash` are identical.

### Page with a running header (`European Heart Journal`)

```text
before: text "European Heart Journal\nIn adults ..."  section null                    hash 038da8d3...
after:  text "European Heart Journal\nIn adults ..."  section "European Heart Journal" hash 038da8d3...
```

Only `section` changes in this sample. However, on a multi-page PDF a repeated
running header can now **overwrite a real section label** with the journal name
for later pages. That is a metadata/retrieval-quality risk, not a text change.

### Front matter (`Title`)

`Title` was rejected before by the broad short-line rule and remains rejected
now; the explicit `Title`/`Contents` check is what preserves that behaviour
after the rule was narrowed. This stops the prose-only-table path from inventing
a `Title` section; chunk text and hashes for the tested sample are unchanged.

## Indexing impact and safe migration

- Tested samples: chunk text and `contentHash` are unchanged. No text-level
  invalidation was observed for the Phase 0 heading fix.
- Section metadata can change for short headings and running headers. Section is
  part of `context_header` when `CHUNK_CONTEXT_HEADERS=true`, so **re-indexing
  those chunks would change their embeddings**, even though `contentHash` is the
  same. Running headers can also replace a legitimate section label.
- Already-indexed chunks remain verbatim and citable; do not rewrite them in
  place and do not reindex automatically.

If a reindex is desired later, the safe sequence is: add a `chunkerVersion` to
chunk documents, generate new chunks beside the old ones, re-embed with the new
context header, run the retrieval eval against the gold set, and switch the
`indexStatus` atomically only after the comparison. Keep the old chunks until
the new ones are verified. **This migration has not been run.**

## Appendix: pre-existing work recorded in the same commit

The backend commit also records the uncommitted work that was already in the
working tree: recommendation-aware chunking and table cleanup, cross-page
continuation merging, context headers and semantic summaries, hybrid retrieval,
MMR/section caps, query expansion, semantic gate, PHI redaction/NER, retention,
Groq/external provider support, evaluation scripts and the corresponding tests.
Those features are not Phase 0 behaviour changes and were not re-reviewed here;
they are included because the Phase 0 fixes were entangled with them and HEAD
could not run the current suite without them.
