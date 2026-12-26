# STATE — Clinical RAG Platform

_Last updated: 2026-12-26 (E5 executed: dev expanded to 153 with 73 synthetic questions; gates recalibrated; pending owner winner choice; DECISION provisional). Update at the end of every phase._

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
| Live latency | Exp A finalists benchmarked live on the running server (Qwen3 embedder + bge reranker loaded, HTTP /embed + /rerank, dev 80): finalist 1 (Qwen3 raw RRF + top-5 bge max-rerank gate 0.15) total p95 678 ms (embed 290, retrieval 20, rerank 346, post 88), 0/7 OOC, 0/73 false-reject; finalist 2 (weighted RRF w=0.6 k=20 K=20 + gate) total p95 1,452 ms (embed 317, retrieval 21, rerank 1,157, post 8), 0/7 OOC, 0/73 false-reject; live peak VRAM 2,218 MB. Gate margins: bge top-5 OOC max 0.0487671 (OOC-10) vs answerable min 0.24220563 (SSC-17), gap 0.1934, thr 0.15 mid-gap (robust); cosine floor OOC max 0.5800634 (OOC-08) vs answerable min 0.62438512 (SSC-17), gap 0.0443, thr 0.61 only 0.0144 below answerable min (brittle) | `docs/chunking/EXP_A_LIVE_LATENCY.md`, `exp_a_live_latency.json` |
| E5 plan | Drafted `E5_PLAN.md`: add ~60 dev-only synthetic questions (52 answerable + 8 harder in-domain-sounding OOC) on existing 6 PDFs, tagged `source=synthetic`; skip 40-PDF `data/real-eval`; keep 34-question test split frozen; expected n=125 answerable (half-width ~5.9 pp), top-up rule if still >6 pp; validation + human spot-check + gate recalibration protocol | `docs/chunking/E5_PLAN.md` |
| E5 executed | Added **65 synthetic answerable + 8 harder OOC = 73** dev-only questions on 6 PDFs (`source=synthetic`, `split=dev`); dev = **153** (138 answerable, 15 OOC), test 34 unchanged, `validate_gold` ok; 18/65 answerables echo-flagged. Paired CI qwen3 vs pubmedbert R@10: original 80 +9.59 pp hw 7.53; synthetic 73 +4.62 pp hw 5.38; **combined 153 +7.25 pp CI [+2.90,+12.32], hw 4.71 pp < 6.0 (target met)**. Old bge gate 0.15 now accepts 4/15 OOC; recalibrated top-5 gate **0.80** (OOC max 0.7846 E5-O01, answerable min 0.2422 SSC-17, gap −0.542, false-reject 2.9% 4/138) / top-20 gate **0.91** (false-reject 5.1%). Cosine floor breaks: old 0.61 accepts E5-O01 0.6275 and rejects 3 answerables; gap −0.052. Combined 153 with top-5 gate 0.80: F1 R@10 97.10/MRR .7983/AIC 92.75/final 91.30; F2 R@10 97.83/MRR .8122/AIC 94.20/final 92.75, same table 93.1/OOC 0/false-reject 2.9%; live p95 F1 678 ms vs F2 1,452 ms | `docs/chunking/E5_RESULTS.md`, `e5_results.json`, `e5_validation.json`, updated `docs/chunking/bakeoff_gold.json` |

## In progress

| Item | What | Where |
|---|---|---|
| Owner winner choice | E5 is executed and both finalists are evaluated side-by-side on combined 153 with the bge top-5 gate recalibrated to 0.80; waiting for owner to pick F1 (faster, table 94.7 on original, AIC 92.75/final 91.30 on combined) vs F2 (R@10 97.83, MRR .8122, AIC 94.20/final 92.75 on combined; ~2.1× slower) before any `DECISION.md` update or production config change | `E5_RESULTS.md`, `e5_results.json` |

## Next

1. **Owner picks the winner** on expanded dev (153): Finalist 1 raw RRF + top-5 bge gate 0.80 vs Finalist 2 weighted RRF w=0.6 k=20 K=20 + top-5 bge gate 0.80; F2 leads combined R@5/R@10/MRR/AIC/final at equal table/OOC/false-reject, F1 is ~2.1× faster and keeps original-80 table edge. Exp B (`Qwen3-Reranker-0.6B`) remains parked for a bigger GPU/quantized future.
2. **W3 / E5 follow-up** — E5 screening target met (combined paired CI half-width 4.71 pp < 6.0), but synthetic set is easier for both embedders (pubmed R@10 93.85 vs 86.30 original) and 18/65 answerables are echo-flagged; plan human-reviewed confirmation + frozen test-split `--final` report after owner winner choice. `DECISION.md` stays provisional until then. Decide `bge_large_en_v1_5` adoption (F3/F4 ready, needs full re-embed).
3. **W2** — confirm chunking config on dev (S0 vs S2, header, parent expansion, semantic) — not started; C4 decision still stands.
4. **W5** — fusion / context assembly tuning (hybrid vs vector, RRF k, caps, MMR, topK, min_rerank, parent expansion, query expansion).
5. **W6** — end-to-end answer accuracy with verifier OFF (quick, optionally moderate) — needs the external LLM (owner will provide a MedGemma OpenAI-compatible endpoint/key; Groq free tier is rate-limited at 8k TPM).
6. **W7** — efficiency report (per-stage timings, VRAM, context tokens, $/question).

## Decisions

- `docs/chunking/DECISION.md` — C4 chunker choice, E4 pre-registered embedder/reranker adoption rules (written before E3). **No E5/Exp A/B outcome appended yet — waiting for owner review.**
- `docs/chunking/EXP_A_QWEN3_ORDER.md`, `EXP_B_QWEN3_RERANKER.md`, `EXP_A_B_CONFIG_COMPARISON.md`, `E5_PREP_QUESTION_SET.md` — Experiment A/B results and E5 preparation (committed `d3bc121`, dev split only).
- `docs/chunking/EXP_A_LIVE_LATENCY.md`, `exp_a_live_latency.json`, `E5_PLAN.md` — live latency benchmark, exact gate margins, and E5 draft plan (committed `9522964`; `DECISION.md` still provisional).
- `docs/chunking/E5_RESULTS.md`, `e5_results.json`, `e5_validation.json` + expanded `docs/chunking/bakeoff_gold.json` — E5 execution results (73 synthetic dev questions; test split unchanged; `DECISION.md` still provisional pending owner winner choice).
- `RAG_FOCUS_PLAN.md` §4 — D1 (a): deterministic verifier + semantic gate off, composer audit off; D2 (a): show LLM `rec`; D3: F1–F5 approved; D4: LLM key later; D5: 6 gold PDFs + dev split; D6: dev split accepted as provisional (reviewer 0/114).

## Open risks / notes

- Research mode is ON in `.env` (`VERIFIER_ENABLED=false`, limiter off, auto-verify): with `VERIFIER_ENABLED=true` the suite is 517 passed / 12 xfailed; in research mode 13 safety tests are red **by design**.
- Groq free tier (8k TPM): document profiling/LLM chunking plan can hit 429 — falls back, non-fatal. Not suitable for W6 volume.
- KDIGO AKI 2026 is a public-review **draft** PDF but is uploaded as `guidelineStatus=final` in the test workspace so it is retrievable in dev evaluations (same corpus as the gold set).
- The local GPU inference server runs as a host process on `127.0.0.1:8100` (not a compose service); the compose `gpu` profile (vLLM) is not viable on the 4 GB RTX 3050. Docker DNS had one transient failure resolving `api.groq.com`; retry worked. It was restarted after Experiment B; server models are lazy-loaded.
- E5 expanded dev with 73 synthetic questions (65 answerable + 8 harder OOC): synthetic items are easier for both embedders (pubmed R@10 93.85 vs 86.30 original) and 18/65 answerables are echo-flagged; reviewer field remains empty (no clinician review yet). Combined dev (153) is for E5 screening only; human-reviewed confirmation and frozen test-split reporting still required. Old bge gate 0.15 now falsely accepts 4/15 OOC; recalibrated top-5 gate 0.80 costs 4/138 (2.9%) answerable false-rejects; top-20 gate 0.91 costs 7/138 (5.1%); cosine floor class gap is inverted (−0.052). `DECISION.md` stays provisional until owner picks winner and human confirmation is planned.
- Experiment A/B thresholds are dev-calibrated on only 7 OOC questions with narrow margins; do not deploy without E5 expansion and test-split confirmation (`--final` + owner approval). Exact live margins: bge gate 0.15 gap 0.1934 (OOC max 0.0487671, answerable min 0.24220563 — robust-ish, thr mid-gap); Qwen3 cosine floor 0.61 gap 0.0443 (OOC max 0.5800634, answerable min 0.62438512 — brittle, thr only 0.0144 below answerable min). Exp A live p95: finalist 1 678 ms, finalist 2 1,452 ms (both within 12 s budget); live peak VRAM 2,218 MB with Qwen3 embedder + bge reranker loaded (lower than E3's reported 3,461 MB cumulative peak).
- Temp server launcher note: do **not** monkeypatch `CrossEncoder.__init__` around server.py — the wrapper hides `activation_fn` from server.py's F1 `inspect.signature` check and causes double sigmoid (live OOC scores ~0.5, double latency). Launch server.py directly (or import without wrapper); live scores then match E3 cached scores.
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
