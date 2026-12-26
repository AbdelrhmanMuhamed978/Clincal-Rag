# STATE — Clinical RAG Platform

_Last updated: 2026-12-26 (RAG focus phase). Update at the end of every phase._

## Current phase

**RAG focus: core RAG accuracy & efficiency** — plan in `RAG_FOCUS_PLAN.md`.
Working rules: temporary research mode (verifier OFF, semantic gate skipped, composer
audit bypassed, rate limiting OFF, auto-verify email ON); tests are never edited; dev
split only for choices; nothing deleted.

## Done

| Item | What | Where |
|---|---|---|
| W0 | Research-mode switches: `VERIFIER_ENABLED=false` bypass in `pipeline._checked_entry` (shows LLM `rec` instead of quote, empty checks), semantic gate call skipped, composer audit bypassed (`_unfiltered_composer_answer`), `Limiter(enabled=False)`, `AUTO_VERIFY_EMAIL=true` | commit `9e1be56` |
| F1 | Inference server builds `CrossEncoder` with signature-aware kwargs (ST 4.x `activation_fn`+`model_kwargs`, ST 3.x `default_activation_function`+`automodel_args`) | `services/inference/server.py` |
| F2 | Query embeddings use `mode="query"`; `embedder_id` / `reranker_id` sent from API and bake-off harness | `analysis.py`, `indexing.py`, `chunk_bakeoff.py` |
| F3 | Embedding hash includes profile id + revision + dim; `reindex.py` resets model fields | `indexing.py`, `embedder_profiles.py`, `scripts/reindex.py` |
| F4 | Vector index is recreated when `numDimensions` changes | `app/db/indexes.py` |
| F5 | Defaults aligned with C4: `structure_v3`, header `basic`, target 220, max 500, parent expansion off | `config.py`, `.env.example` |
| Env | Docker stack rebuilt from current code on a fresh DB; api/worker reach the host-native GPU inference server (`host.docker.internal:8100`, token = `LOCAL_INFERENCE_TOKEN`) | `infra/docker-compose.yml` (commit `f10f056`) |
| Seed | 6 gold guidelines uploaded/parsed/chunked/indexed into workspace **ICU Guideline Corpus** (`b4978b4154054841a9393fd38e5feac8`): 690 pages, 4,113 chunks, 3,355 indexed | fresh `clinical_rag` DB |
| W1 | Parsing audit on the 6 gold PDFs: 0 empty pages, 0 loss/duplication pages, 69 symbol + 964 ligature + 2,838 hyphen repairs, 188 tables; dev gold snippets 71/82 in repaired page text vs 57/82 raw | `docs/chunking/W1_PARSING_AUDIT.md` |

## In progress

| Item | What | Where |
|---|---|---|
| W4 / E3 | Reranker bake-off + threshold calibration + E4 decision, dev split, local GPU server: 3 embedders (`pubmedbert_msmarco`, `bge_large_en_v1_5`, `qwen3_embedding_0_6b`) × 4 rerankers (`bge_reranker_large`, `medcpt_cross_encoder`, `bge_reranker_v2_m3`, `none`), structured header | outputs in Temp `crag-local-tests/e3-results/` until reviewed |

## Next

1. **W4/E3** — finish the 12-pair matrix, review calibration sweep + E4 decision, write `docs/chunking/E3_RERANKER_RESULTS.md` (+ JSON).
2. **W3** — embedder decision with real query mode (pre-rerank numbers come from the E3 `none` rows): adopt `bge_large_en_v1_5` (1024-d → needs F3/F4 + full re-embed) or stay on PubMedBERT 768-d; E5 for qwen3 only if CI still too wide.
3. **W2** — confirm chunking config on dev (S0 vs S2, header, parent expansion, semantic) if still needed after W3/W4.
4. **W5** — fusion / context assembly tuning (hybrid vs vector, RRF k, caps, MMR, topK, min_rerank, parent expansion, query expansion).
5. **W6** — end-to-end answer accuracy with verifier OFF (quick, optionally moderate) — needs the external LLM (owner will provide MedGemma endpoint/key; Groq free tier is rate-limited at 8k TPM).
6. **W7** — efficiency report (per-stage timings, VRAM, context tokens, $/question).

## Decisions

- `docs/chunking/DECISION.md` — C4 chunker choice, E4 pre-registered embedder/reranker adoption rules (written before E3).
- `RAG_FOCUS_PLAN.md` §4 — D1 (a): deterministic verifier + semantic gate off, composer audit off; D2 (a): show LLM `rec`; D3: F1–F5 approved; D4: LLM key later; D5: 6 gold PDFs + dev split; D6: dev split accepted as provisional (reviewer 0/114).

## Open risks / notes

- Research mode is ON in `.env` (`VERIFIER_ENABLED=false`, limiter off, auto-verify): with `VERIFIER_ENABLED=true` the suite is 517 passed / 12 xfailed; in research mode 13 safety tests are red **by design**.
- Groq free tier (8k TPM): document profiling/LLM chunking plan can hit 429 — falls back, non-fatal. Not suitable for W6 volume.
- KDIGO AKI 2026 is a public-review **draft** PDF but is uploaded as `guidelineStatus=final` in the test workspace so it is retrievable in dev evaluations (same corpus as the gold set).
- The local GPU inference server runs as a host process on `127.0.0.1:8100` (not a compose service); the compose `gpu` profile (vLLM) is not viable on the 4 GB RTX 3050. Docker DNS had one transient failure resolving `api.groq.com`; retry worked.
- `docs/STATE.md` was missing before this update; `independent-reviewer` skill is still absent.

## Run book (current test environment)

```bash
# 1) local GPU inference server (host, 127.0.0.1:8100)
INFERENCE_TOKEN=<LOCAL_INFERENCE_TOKEN> USE_VLLM=false PORT=8100 \
  HF_HOME=D:/clinical-rag-platform/.cache/huggingface \
  D:/clinical-rag-platform/.venvs/inference/Scripts/python.exe services/inference/server.py

# 2) Docker stack (mongo + redis + api + worker + web + mailpit, fresh DB)
docker compose -f infra/docker-compose.yml --env-file .env up -d --build
docker compose -f infra/docker-compose.yml --env-file .env run --rm bootstrap

# 3) live test (register → upload → chunk → index → ask → tenant check)
python scripts/live_test.py --base-url http://localhost:8000/api/v1
```

URLs: web `http://localhost:5173`, API `http://localhost:8000/docs`, health
`http://localhost:8000/health`, Mailpit `http://localhost:8025`.
