# STATE — Clinical RAG Platform

_Last updated: 2026-12-26 (Exp A/B docs committed; Exp B parked; live latency benchmark + E5 plan in progress). Update at the end of every phase._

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
| Exp A | Qwen3 raw RRF order + decoupled OOC gate & blending (CPU cached replay, dev, 0 server requests): max-rerank gate 0.15 → R@10 95.9 / table 94.7 / MRR 0.7362 / 0 OOC / 0% false-reject / AIC 90.41; no-reranker Qwen3 cosine floor 0.61 and BM25+cosine 0.49 also 0 OOC / 0% false-reject (BM25 alone 5.5% false-reject); best A2a weighted RRF w=0.6 k=20, K=20 + bge gate: R@5 87.7 / R@10 95.9 / MRR 0.7368 / table 89.5 / AIC 94.52 / final R@10 93.15, est. p95 464 ms; pure bge K=20 R@10 91.8 | `docs/chunking/EXP_A_QWEN3_ORDER.md`, `exp_a_results.json` |
| Exp B | `Qwen/Qwen3-Reranker-0.6B` isolated eval (AutoModelForCausalLM FP16, max_length 1536, official prefix/suffix/yes-no softmax, clinical instruction, batch 4, sqlite cache, server models unloaded): 11,839 pairs, peak alloc 2,816 MB; standalone K=160 R@10 94.5 / MRR 0.663 / table 84.2 / 0 OOC at thr 0.63 / p95 40.6 s; best budget blend (A2a w=0.6 k=20, K=30) R@5 90.4 / R@10 97.3 / MRR 0.7134 / table 94.7 / AIC 93.15 / final R@10 93.15 / 0 OOC / 0% false-reject / est. p95 8.59 s | `docs/chunking/EXP_B_QWEN3_RERANKER.md`, `exp_b_results.json` |
| E5 prep | E5 rules + `data/real-eval` 40-PDF audit (40 docs, 3,369 pages, 12,936 chunks, 20 assistant-drafted silver cases, 7 overlap current 6-PDF corpus) + sample-size math: minimum +49 answerable dev questions for paired CI half-width <6 pp (current 7.53 pp); practical target +60–75 answerable + ~6–8 OOC; human-review needs ~10–19 h | `docs/chunking/E5_PREP_QUESTION_SET.md` |
| Compare | Unified Experiment A+B config table (24 rows) with R@5/R@10/MRR/table/OOC/false-reject/AIC/p95/VRAM and caveats | `docs/chunking/EXP_A_B_CONFIG_COMPARISON.md`, `exp_ab_comparison_table.md` |
| Owner decision | **Exp B parked** (no `server.py` integration): ~3.96 GB co-resident VRAM and ~8.6 s p95 on 4 GB RTX 3050 for a 1–2 question lead on 73 dev questions; keep as future bigger-GPU/quantized option; strong OOC margin (0.2673 vs 0.9917 at thr 0.63) noted. `DECISION.md` stays provisional until E5 finishes | `EXP_B_QWEN3_RERANKER.md`, `EXP_A_B_CONFIG_COMPARISON.md` |

## In progress

| Item | What | Where |
|---|---|---|
| Live latency benchmark | Benchmark live (not estimated) latency on the running inference server for the two Exp A finalists: (1) Qwen3 raw RRF + top-5 bge max-rerank gate (0.15), (2) Qwen3 + bge weighted RRF w=0.6 k=20 K=20 + gate (0.15); also record exact OOC-max vs answerable-min margins for bge gate 0.15 and Qwen3 cosine floor 0.61 | Temp `exp_a_live_latency.py` / `exp_a_live_latency.json` (results to summarize in `docs/chunking/`) |
| E5 plan | Draft E5 plan: add ~60 dev-only questions (incl. ~8 harder in-domain-sounding OOC) on the existing 6 PDFs, tagged `source=synthetic`; skip 40-PDF `data/real-eval`; keep 34-question test split untouched; `DECISION.md` provisional until E5 finishes | `docs/chunking/E5_PLAN.md` (draft) |

## Next

1. **Owner review of live latency + gate margins**, then choose Exp A finalist: (a) Qwen3 raw RRF + top-5 bge max-rerank gate, (b) Qwen3 + bge weighted RRF w=0.6 k=20 K=20 + gate, (c) no-reranker Qwen3 cosine floor gate, or (d) keep current bge baseline. Exp B (`Qwen3-Reranker-0.6B`) is parked for a bigger GPU/quantized future; do not integrate into `server.py` now.
2. **W3 / E5** — execute the E5 plan: generate/validate ~60 dev-only synthetic questions (incl. ~8 harder in-domain-sounding OOC) on the existing 6 PDFs, tagged `source=synthetic`, keep test split untouched; re-run paired bootstrap (target half-width <6 pp); keep `DECISION.md` provisional until E5 completes. Decide `bge_large_en_v1_5` adoption (F3/F4 ready, needs full re-embed).
3. **W2** — confirm chunking config on dev (S0 vs S2, header, parent expansion, semantic) — not started; C4 decision still stands.
4. **W5** — fusion / context assembly tuning (hybrid vs vector, RRF k, caps, MMR, topK, min_rerank, parent expansion, query expansion).
5. **W6** — end-to-end answer accuracy with verifier OFF (quick, optionally moderate) — needs the external LLM (owner will provide a MedGemma OpenAI-compatible endpoint/key; Groq free tier is rate-limited at 8k TPM).
6. **W7** — efficiency report (per-stage timings, VRAM, context tokens, $/question).

## Decisions

- `docs/chunking/DECISION.md` — C4 chunker choice, E4 pre-registered embedder/reranker adoption rules (written before E3). **No E5/Exp A/B outcome appended yet — waiting for owner review.**
- `docs/chunking/EXP_A_QWEN3_ORDER.md`, `EXP_B_QWEN3_RERANKER.md`, `EXP_A_B_CONFIG_COMPARISON.md`, `E5_PREP_QUESTION_SET.md` — Experiment A/B results and E5 preparation (uncommitted, dev split only).
- `RAG_FOCUS_PLAN.md` §4 — D1 (a): deterministic verifier + semantic gate off, composer audit off; D2 (a): show LLM `rec`; D3: F1–F5 approved; D4: LLM key later; D5: 6 gold PDFs + dev split; D6: dev split accepted as provisional (reviewer 0/114).

## Open risks / notes

- Research mode is ON in `.env` (`VERIFIER_ENABLED=false`, limiter off, auto-verify): with `VERIFIER_ENABLED=true` the suite is 517 passed / 12 xfailed; in research mode 13 safety tests are red **by design**.
- Groq free tier (8k TPM): document profiling/LLM chunking plan can hit 429 — falls back, non-fatal. Not suitable for W6 volume.
- KDIGO AKI 2026 is a public-review **draft** PDF but is uploaded as `guidelineStatus=final` in the test workspace so it is retrievable in dev evaluations (same corpus as the gold set).
- The local GPU inference server runs as a host process on `127.0.0.1:8100` (not a compose service); the compose `gpu` profile (vLLM) is not viable on the 4 GB RTX 3050. Docker DNS had one transient failure resolving `api.groq.com`; retry worked. It was restarted after Experiment B; server models are lazy-loaded.
- Experiment A/B thresholds are dev-calibrated on only 7 OOC questions with narrow margins (e.g., cosine floor 0.5801 vs 0.6244; Qwen3-Reranker 0.2673 vs 0.9917); do not deploy without E5 expansion and test-split confirmation (`--final` + owner approval). Latency for Exp A K<160/top-5 gate and Exp B K<160 is estimated from measured per-pair timings, not independently re-timed.
- Qwen3-Reranker-0.6B is **parked / not integrated** into `services/inference/server.py` (isolated `AutoModelForCausalLM` script in Temp; ST stays 4.1.0). Its measured peak 2,816 MB is with server models unloaded; co-residency with Qwen3 embedder (~1,146 MB) is ~3.96 GB and tight/not viable on the 4 GB RTX 3050 (fits 16 GB T4 budget). K=160 p95 40.6 s exceeds the 12 s budget; K=30 est. 8.59 s. Keep as future bigger-GPU/quantized option; strong OOC margin (0.2673 vs 0.9917 at thr 0.63) noted.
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
