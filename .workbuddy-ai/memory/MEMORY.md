# Project memory — Clinical RAG Platform

## Owner goal (stated 2026-12-25)
- Target deployment: everything ON-PREM (UI, API, workers, DB/vector+text search, PDF parsing, embeddings, reranker) EXCEPT the LLM, which will be an external API key.
- Open to external providers for other parts ONLY if clearly better than local/Colab AND free or very low cost (privacy for patient data still governs).
- Hardware on this Windows PC: RTX 3050 Laptop 4 GB VRAM, Python 3.13 installed (no 3.12 on PATH), 15.7 GB RAM, Docker Desktop installed (daemon off — local model server runs natively in Python, no Docker needed).
- Local retrieval server for testing: venv `D:/clinical-rag-platform/.venvs/inference` (torch 2.9.1+cu128, sentence-transformers 4.1.0, transformers 4.57.6, hub 0.36.2). Run via Temp launcher `C:/Users/abdom/AppData/Local/Temp/crag-local-tests/run_local_server.py` on `127.0.0.1:8100` with token from `token.txt` in that dir. `services/inference/server.py` has broken CrossEncoder kwargs (`activation_fn`+`automodel_args` never coexist) — needs repo fix before running without wrapper.

## Hard rules from user agent instructions
- Never import `legacy/`. Research prototype, synthetic/de-identified data only until validated.
- Never push, run migrations, `--apply`, delete data, or run test split without `--final` + explicit user approval.
- Never lower verifier thresholds (MIN_QUOTE_MATCH >= 0.88) or edit tests to make them pass; 12 strict xfails pin verifier gaps (P0-2/P0-3/P0-6).
- Never print `.env` secrets, API keys, or tunnel URLs.
