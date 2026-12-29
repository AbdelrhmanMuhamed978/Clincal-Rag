# Inference service

Stateless model service used by the FastAPI backend: **embeddings + reranking only**
(no LLM, no vLLM in the default image). Text generation goes to the External LLM provider.

```text
GET  /health
POST /embed      { "texts": ["..."], "mode": "query|document", "embedder_id": "..." }
                 -> { vectors, model, revision, dim, embedder_id, mode, peak_vram_mb }
POST /rerank     { "query": "...", "documents": [...], "reranker_id": "..." }
                 -> { scores, model, revision, reranker_id, score_activation, peak_vram_mb }
POST /unload     { "kind": "embedder|reranker|all", "id": "..." } -> { unloaded, loaded }
POST /generate   { "prompt": "...", "max_new_tokens": 500 }       -> { text, model }
```

All endpoints require:

```text
X-Inference-Token: <INFERENCE_TOKEN>
```

Embedding and reranking profiles live in the single canonical registry
`services/api/app/rag/embedder_profiles.py`. The server imports that file
directly (in the repo: `../api`; in the Docker image: `/app/api`, copied at
build time). Never copy the registry into `services/inference`.

Server behavior:

- Models load lazily on the first request that names them. `MAX_LOADED_MODELS`
  (default 2) bounds how many embedder/reranker entries stay resident; the
  least-recently-used entry is evicted. `/unload` frees models explicitly.
- `/embed` and `/rerank` accept an optional profile id. Without one the
  baseline profile (`pubmedbert_msmarco`, `bge_reranker_large`) is used.
  Candidate profiles load only when requested by id (live setup requests
  `qwen3_embedding_0_6b` 1024-d and `bge_reranker_large`).
- `GET /health` never loads a model. It reports the active profiles, every
  registered profile with its revision and `loaded` flag, `loaded_models`,
  `max_loaded_models`, `peak_vram_mb` and `vram_allocated_mb`.
- Weights must be safetensors. Repositories that only publish pickle weights
  are refused (HTTP 403) unless the profile is on `PICKLE_WEIGHT_ALLOWLIST`.
  `trust_remote_code` is false for every profile; no candidate requires it.
- Rerank inputs are clipped to `RERANK_MAX_CHARS` (default 2000) before
  scoring. Scores are returned already activated according to the profile's
  `score_activation`; the response names the activation.
- `/generate` requires vLLM (`USE_VLLM=true` + the `Dockerfile.vllm` image). The
  default image does not install vLLM, so `/generate` is unavailable there —
  generation is handled by the External LLM provider.

## Docker GPU container (recommended)

The GPU overlay `infra/docker-compose.gpu.yml` adds one `inference` service
(embedder + reranker only, `gpus: all`, `USE_VLLM=false`) and points
`api`/`worker` at `http://inference:8000`:

```bash
docker compose --env-file .env -f infra/docker-compose.yml \
  -f infra/docker-compose.gpu.yml up -d --build
```

- Image: `services/inference/Dockerfile` (`pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime`
  + `sentence-transformers==4.1.0`, `transformers==4.57.6`).
- Token: the container's `INFERENCE_TOKEN` is set from `LOCAL_INFERENCE_TOKEN`
  (same value `api`/`worker` use as `COLAB_TOKEN`).
- Cache: named Docker volume `model_cache` by default; set `HF_CACHE_DIR=<host path>`
  in `.env` to bind-mount an existing Hugging Face cache instead.
- Port `127.0.0.1:8100` is published for diagnostics; healthcheck calls
  `GET /health` with the token.
- Build standalone from the repository root:
  `docker build -f services/inference/Dockerfile -t clinical-rag-inference .`

## Host-native GPU server (alternative)

Run `server.py` with a CUDA Python venv and `USE_VLLM=false`:

```powershell
$env:INFERENCE_TOKEN = "<same value as LOCAL_INFERENCE_TOKEN>"
$env:USE_VLLM = "false"
$env:PORT = "8100"
$env:HF_HOME = "<your Hugging Face cache folder>"
python services\inference\server.py
```

Then start the base stack (without the GPU overlay): containers reach it at
`host.docker.internal:8100`. On a 4 GB GPU do not enable vLLM and never run the
host server and the container at the same time.

## Colab (remote GPU alternative)

1. Upload/clone the repository to `/content/clinical-rag-platform`.
2. Open `ClinicalRAG_Inference.ipynb`.
3. Set a strong `INFERENCE_TOKEN`.
4. Run the cells. The notebook installs dependencies, loads the models, starts
   uvicorn on `127.0.0.1:8000` and prints a Cloudflare tunnel URL.
5. Put the URL/token in `.env`: `COLAB_DOCKER_BASE_URL=https://your-tunnel.trycloudflare.com`
   (containers) or `COLAB_BASE_URL` (host-run API) with matching
   `LOCAL_INFERENCE_TOKEN` / `COLAB_TOKEN`.

## Legacy vLLM image (optional local /generate)

`services/inference/Dockerfile.vllm` keeps the previous `vllm/vllm-openai` image
for optional local generation (`USE_VLLM=true`, `POST /generate`). It is not used
by the GPU overlay and is not needed on a 4 GB GPU.

## Models

| Role | Live profile | Default |
|---|---|---|
| Embeddings | `qwen3_embedding_0_6b` (1024-d) | `pritamdeka/S-PubMedBert-MS-MARCO` (768 dims) |
| Reranker | `bge_reranker_large` (calibrated 0.30) | `BAAI/bge-reranker-large` |
| Generation | External LLM provider | `Qwen/Qwen3-4B-Instruct-2507` (vLLM image only) |

The baseline ids are `pubmedbert_msmarco` and `bge_reranker_large` (both
`status="active"`). Candidate embedders (BGE-large-en-v1.5, MedEmbed-large,
MedCPT query/article encoders, BGE-M3, Qwen3-Embedding-0.6B, BMRetriever-410M)
and candidate rerankers (MedCPT-Cross-Encoder, BGE-reranker-v2-m3) are
`status="candidate"` and only load when named by id.

Changing the embedding model requires a new vector index and re-embedding all
chunks. Run `python scripts/pin_model_revision.py <profile_id>` (dry run by
default, `--write` to update the registry) before using a candidate.
