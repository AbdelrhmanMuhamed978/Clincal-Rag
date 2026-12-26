# STATE — Clinical RAG Platform

_Last updated: 2026-12-26 (DECISION locked; F2-F5 + table header fix + Finalist 2 wiring done; 6-PDF corpus migrated to Qwen3 1024-d; smoke test passed; W6 gray-zone test 3/4 OOC abstained, E5-O01 failed). Update at the end of every phase._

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
| Verification + rec draft | Echo-free paired CI (drop 18 echo IDs): non-echo combined 120 qwen3 96.67 vs pubmed 88.33, +8.33 pp CI [+3.33,+14.17], hw **5.42 pp < 6.0** (echo 18 both 100%); non-echo synthetic 47 hw 7.45. E5-O01 top-3 are all VAP/HAP empiric-antibiotic chunks (0.9002/0.8486/0.7846); SSC/VAP have 0 febrile/neutropenia/chemotherapy/ANC hits (only 5 immunosuppress + 2/1 neutrophil mentions). Exact bge top-5: AKI-25 [0.2738656,0.7608284,0.66006283,0.76664324,0.7890712]; E5-A14 [0.3381864,0.00641316,0.18653921,0.00019411,0.05203782]. Isolated Qwen3-Reranker 19 queries × top-5 (95 pairs, 12.8 s, peak 1,958.7 MB): E5-O04 0.0159 and 13 other OOC ≤0.0759 vs four bge false-rejects 0.9946–0.9980; E5-O01 0.9399 (near-boundary, gap ~0.05 to answerables; no overlap with four but hardest OOC for both rerankers). Recommendation draft: **Finalist 2 (qwen3 + bge weighted RRF w=0.6 k=20 K=20) with top-5 Stage 1 gate (pass 0.80)**; 3-zone gray-zone option: hard reject <0.15 (11/15 OOC, 0/138 ans), gray 0.15–0.80 (4/15 OOC incl E5-O01 0.7846, E5-O04 0.658; 4/138 ans incl MEN-03 0.654, AKI-25 0.789, E5-A14 0.338, SSC-17 0.242), pass ≥0.80 (134/138 ans, 0 OOC); table-row header prepending targeted fix for SSC-17; no migrations applied | `docs/chunking/E5_VERIFICATION_AND_RECOMMENDATION.md`, `exp_b_margin_results.json` |
| Migration code | F2 (`6543a23`), F3 (`e050710`), F4 (`cebda80`), F5 (`51c4eb3`/`31dccf3`), table-row header prepending (`bfd04e8`), Finalist 2 weighted RRF + 3-zone top-5 gate wiring (`6b4529f`), strengthened gray-zone prompt (`0caf1f4`). Full suite passes except the intentional E5 dev-ratio invariant (`153/187=0.818` vs test 0.65–0.75); 12 xfails unchanged; tests not edited | commits above |
| Live migration | Re-chunked + re-indexed 6-PDF ICU Guideline Corpus via API: `chunks_vector` READY 1024-d; 3,370 evidence chunks indexed with `embeddingDim=1024`, profile `qwen3_embedding_0_6b`, model `Qwen/Qwen3-Embedding-0.6B`; 5,749 accepted total (1,075 non-evidence excluded + 1,304 parents not embedded); 112 tableContext chunks; 6/6 docs indexed; test split untouched. Smoke test on sepsis fluid question: gate pass 0.9959/0.9986, 5 items, answer crystalloids + 30 mL/kg | `docs/chunking/MIGRATION_W6_RESULTS.md` |
| Table fix check | SSC-17 live gate score 0.2422→0.7192 and answer 2.1 L correct; 29 table items offline top-5 rerank: 12 changed, 3 improved (SSC-17 0.2422→0.8205, E5-A10, E5-A11), 3 small regressions (PE-14 0.994→0.9866, AKI-26 0.9607→0.9534, SPAN-13 0.9816→0.9643; all >0.95), 23 same | `MIGRATION_W6_RESULTS.md` |
| W6 gray-zone test | Groq `openai/gpt-oss-120b` quick on 8 gray items: valid 4/4 answered (SSC-17 2.1 L, E5-A14 7–8 French, MEN-03 vancomycin+ceftriaxone/cefotaxime, AKI-25 C2 2–2.9×); OOC 3/4 abstained (E5-O04, E5-O06, E5-O07), **E5-O01 failed** (answered VAP/HAP empiric regimen; gate gray, facet scores 0.393/0.901) despite strengthened prompt. Deterministic scope guard recommended before MedGemma | `MIGRATION_W6_RESULTS.md`, `w6_gray_results.json`, `w6_rerun_results.json` |

## In progress

| Item | What | Where |
|---|---|---|
| W6 gray-zone guard | W6 test passed 4/4 valid answers and 3/4 OOC abstentions but **E5-O01 failed** (LLM reused VAP/HAP sources for febrile neutropenia). Add a deterministic gray-zone scope/population-exclusion guard (force abstain/not_covered when question condition terms are absent from all retrieved sources) and retest with Groq/MedGemma; MedGemma endpoint not provided yet | `MIGRATION_W6_RESULTS.md` |

## Next

1. **Fix E5-O01 gray-zone abstention** — deterministic scope guard before generation; re-run W6 8-item test; then repeat with MedGemma when owner provides the endpoint/key. Keep gray-zone thresholds/valid answers unchanged.
2. **Resolve intentional test invariant** — `test_split_assignment_is_deterministic_and_matches_committed_gold` expects dev ratio 0.65–0.75 but E5 added 73 dev-only synthetic questions (153/187=0.818); owner/test-owner should decide how to encode E5 dev-only batch in the test (tests were not edited).
3. **Final validation & follow-ups** — human-reviewed confirmation + frozen 34-question test split `--final` report; decide `bge_large_en_v1_5` adoption; W2/W5/W7; keep `Qwen3-Reranker-0.6B` parked as Phase 2.
3. **W2** — confirm chunking config on dev (S0 vs S2, header, parent expansion, semantic) — not started; C4 decision still stands.
4. **W5** — fusion / context assembly tuning (hybrid vs vector, RRF k, caps, MMR, topK, min_rerank, parent expansion, query expansion).
5. **W6** — end-to-end answer accuracy with verifier OFF (quick, optionally moderate) — needs the external LLM (owner will provide a MedGemma OpenAI-compatible endpoint/key; Groq free tier is rate-limited at 8k TPM).
6. **W7** — efficiency report (per-stage timings, VRAM, context tokens, $/question).

## Decisions

- `docs/chunking/DECISION.md` — C4 chunker choice, E4 rules, E3 outcome, **locked final retrieval decision (2026-12-26): Finalist 2 (`qwen3_embedding_0_6b` 1024-d + `bge_reranker_large` weighted RRF w=0.6 k=20 K=20) with 3-zone top-5 Stage 1 bge gate (<0.15 hard reject / 0.15–0.80 gray zone with strict abstention prompt + caution flag / ≥0.80 pass); `Qwen3-Reranker-0.6B` parked as Phase 2; 34-question test split frozen until final evaluation.**
- `docs/chunking/EXP_A_QWEN3_ORDER.md`, `EXP_B_QWEN3_RERANKER.md`, `EXP_A_B_CONFIG_COMPARISON.md`, `E5_PREP_QUESTION_SET.md` — Experiment A/B results and E5 preparation (committed `d3bc121`, dev split only).
- `docs/chunking/EXP_A_LIVE_LATENCY.md`, `exp_a_live_latency.json`, `E5_PLAN.md` — live latency benchmark, exact gate margins, and E5 draft plan (committed `9522964`; `DECISION.md` still provisional).
- `docs/chunking/E5_RESULTS.md`, `e5_results.json`, `e5_validation.json` + expanded `docs/chunking/bakeoff_gold.json` — E5 execution results (73 synthetic dev questions; test split unchanged; committed `55625b4`; `DECISION.md` still provisional).
- `docs/chunking/E5_VERIFICATION_AND_RECOMMENDATION.md`, `exp_b_margin_results.json` — echo-free CI, E5-O01 spot-check, isolated Qwen3-Reranker 19-query margin check, recommendation draft (Finalist 2 + top-5 gate 0.80, 3-zone gray zone, SSC-17 table-header fix); owner approved and DECISION locked (`e47a9ea`).
- `docs/chunking/MIGRATION_W6_RESULTS.md`, `w6_gray_results.json`, `w6_rerun_results.json` — F2-F5/table-fix/wiring commits, live 1024-d migration + smoke test, table regression check, W6 gray-zone test (E5-O01 failure).
- `RAG_FOCUS_PLAN.md` §4 — D1 (a): deterministic verifier + semantic gate off, composer audit off; D2 (a): show LLM `rec`; D3: F1–F5 approved; D4: LLM key later; D5: 6 gold PDFs + dev split; D6: dev split accepted as provisional (reviewer 0/114).

## Open risks / notes

- Research mode is ON in `.env` (`VERIFIER_ENABLED=false`, limiter off, auto-verify): with `VERIFIER_ENABLED=true` the suite is 517 passed / 12 xfailed; in research mode 13 safety tests are red **by design**.
- Groq free tier (8k TPM): document profiling/LLM chunking plan can hit 429 — falls back, non-fatal. Not suitable for W6 volume.
- KDIGO AKI 2026 is a public-review **draft** PDF but is uploaded as `guidelineStatus=final` in the test workspace so it is retrievable in dev evaluations (same corpus as the gold set).
- The local GPU inference server runs as a host process on `127.0.0.1:8100` (not a compose service); the compose `gpu` profile (vLLM) is not viable on the 4 GB RTX 3050. Docker DNS had one transient failure resolving `api.groq.com`; retry worked. It was restarted after Experiment B; server models are lazy-loaded.
- E5 expanded dev with 73 synthetic questions (65 answerable + 8 harder OOC): synthetic items are easier for both embedders (pubmed R@10 93.85 vs 86.30 original) and 18/65 answerables are echo-flagged; echo-free combined CI still holds (5.42 pp < 6.0) but non-echo synthetic alone is 7.45 pp. Reviewer field remains empty (no clinician review yet). Combined dev (153) is for E5 screening only; human-reviewed confirmation and frozen test-split reporting still required. Old bge gate 0.15 now falsely accepts 4/15 OOC; recalibrated top-5 gate 0.80 costs 4/138 (2.9%) answerable false-rejects; top-20 gate 0.91 costs 7/138 (5.1%); cosine floor class gap is inverted (−0.052). Gray-zone thresholds are draft; `E5-O01` (febrile neutropenia) is the hardest OOC for both bge (0.7846) and Qwen3-Reranker (0.9399, narrow ~0.05 margin vs answerables); `DECISION.md` stays provisional until owner approves recommendation.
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
