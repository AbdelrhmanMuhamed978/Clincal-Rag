# Scripts

- `live_test.py` — repeatable end-to-end live test: auth → workspace → PDF upload →
  parse/chunk → review → index → vector retrieval → verified answer → tenant isolation.
  Run with the API venv:

  ```powershell
  .\services\api\.venv\Scripts\python.exe scripts\live_test.py
  .\services\api\.venv\Scripts\python.exe scripts\live_test.py --full-case
  ```

  See `docs/LIVE_TEST.md`.

- `chunk_audit.py` — measure current chunks (read-only): embedder/reranker
  truncation, missing/bad sections, heading counts, recommendation detection
  gaps, tiny/huge/heading-only/duplicate chunks, and worst-10 examples. Works on
  a workspace (`--workspace <workspaceId>`, reads MongoDB) or PDFs
  (`--pdf path` / `--pdf-dir dir`, parses and chunks in memory). Writes JSON with
  `--json report.json` and prints the tables; `--json -` prints JSON only.

  ```powershell
  .\services\api\.venv\Scripts\python.exe scripts\chunk_audit.py --workspace <workspaceId>
  .\services\api\.venv\Scripts\python.exe scripts\chunk_audit.py --pdf path\to\guideline.pdf --json report.json
  ```

- `dev_fake_inference.py` — **development-only** deterministic stub implementing the
  Colab `/embed`, `/rerank`, `/generate` contract plus an OpenAI-compatible
  `/v1/chat/completions`. Use it only to test plumbing without a GPU. It is not a
  clinical model.

  ```powershell
  $env:INFERENCE_TOKEN="local-test-token"
  .\services\api\.venv\Scripts\python.exe scripts\dev_fake_inference.py
  ```

- `reindex.py` — mark chunks as `not_indexed` after changing the embedding model.
  Then trigger `POST /api/v1/workspaces/{workspaceId}/documents/{documentId}/index`.

Seed rules are applied automatically when a workspace is created. To seed an
existing workspace manually:

```powershell
cd services/api
.venv/Scripts/python -m app.bootstrap.seed_rules <workspaceId>
```
