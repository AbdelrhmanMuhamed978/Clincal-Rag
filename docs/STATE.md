# STATE — Clinical RAG Platform

_Last updated: 2026-12-26 (RAG focus phase, E3 complete). Update at the end of every phase._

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
| W4 / E3 | Reranker bake-off + calibration + E4 decision (dev, local GPU): 12 pairs complete. **No new reranker adopted**; `bge_reranker_large` stays (dev threshold 0.41, plateau 0.05–0.76). Post-rerank R@10 89.0 / MRR 0.727 for all embedders; pre-rerank RRF R@10: pubmedbert 86.3, bge_large 91.8, qwen3 95.9 (table 63.2 / 78.9 / 94.7). Paired CI: bge_large +5.48 pp (hw 4.79 → passes), qwen3 +9.59 pp (hw 7.53 > 6 → E5 required) | `docs/chunking/E3_RERANKER_RESULTS.md` (+ appendix, JSON, paired CIs); DECISION.md E3 outcome |
| Fix | Inference server `seq_classification` reranker kept `token_type_ids` (MedCPT ranking was broken: R@10 23.3 → 86.3); notebook synced | commit `b9a04e6` |
| Fix | `reranker_bakeoff.py --reranker-profile none` KeyError (RRF baseline) | commit `a9ea884` |

## In progress

| Item | What | Where |
|---|---|---|
| — | none running; waiting on owner decisions (see Next) | — |

## Next

1. **Owner decision on retrieval config** (see `DECISION.md` E3 outcome): keep pubmedbert + bge_reranker_large (R@10 89.0); or adopt `bge_large_en_v1_5` (eligible; 1024-d re-embed, no post-rerank gain yet); or evaluate RRF-order retrieval with a stronger embedder + a replacement OOC gate; or add reranker candidates outside the E3 matrix.
2. **W3** — E5 synthetic screening for `qwen3_embedding_0_6b` (CI half-width 7.53 pp > 6 pp) if qwen3 is to stay a candidate; decide `bge_large_en_v1_5` adoption (F3/F4 ready, needs full re-embed).
3. **W2** — confirm chunking config on dev (S0 vs S2, header, parent expansion, semantic) — not started; C4 decision still stands.
4. **W5** — fusion / context assembly tuning (hybrid vs vector, RRF k, caps, MMR, topK, min_rerank, parent expansion, query expansion).
5. **W6** — end-to-end answer accuracy with verifier OFF (quick, optionally moderate) — needs the external LLM (owner will provide a MedGemma OpenAI-compatible endpoint/key; Groq free tier is rate-limited at 8k TPM).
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
