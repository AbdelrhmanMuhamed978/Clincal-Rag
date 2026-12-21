> **Legacy:** this folder is not the active inference runtime. The active
> embed/rerank server is `services/Untitled11_enhanced.ipynb` (which writes the canonical
> `embedder_profiles.py` and `services/inference/server.py` into `/content`).

# Inference service

Stateless model service used by the FastAPI backend.

```text
GET  /health
POST /embed      { "texts": ["..."], "mode": "query|document", "embedder_id": "..." }
                 -> { vectors, model, revision, dim, embedder_id, mode, peak_vram_mb }
POST /rerank     { "query": "...", "documents": ["..."], "reranker_id": "..." }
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

Server behavior (Task E1):

- Models load lazily on the first request that names them. `MAX_LOADED_MODELS`
  (default 2) bounds how many embedder/reranker entries stay resident; the
  least-recently-used entry is evicted. `/unload` frees models explicitly.
- `/embed` and `/rerank` accept an optional profile id. Without one the
  active baseline profile (`pubmedbert_msmarco`, `bge_reranker_large`) is used.
  Candidate profiles load only when requested by id.
- `GET /health` never loads a model. It reports the active profiles, every
  registered profile with its revision and `loaded` flag, `loaded_models`,
  `max_loaded_models`, `peak_vram_mb` and `vram_allocated_mb`.
- Weights must be safetensors. Repositories that only publish pickle weights
  are refused (HTTP 403) unless the profile is on `PICKLE_WEIGHT_ALLOWLIST`.
  `trust_remote_code` is false for every profile; no candidate requires it.
- Rerank inputs are clipped to `RERANK_MAX_CHARS` (default 2000) before
  scoring. Scores are returned already activated according to the profile's
  `score_activation`; the response names the activation.

## Colab (default)

1. Upload/clone the repository to `/content/clinical-rag-platform`.
2. Open `ClinicalRAG_Inference.ipynb`.
3. Set a strong `INFERENCE_TOKEN`.
4. Run the cells. The notebook:
   - installs dependencies
   - loads Qwen3-4B via vLLM, PubMedBERT and BGE
   - starts `uvicorn services.inference.server:app` on `127.0.0.1:8000`
   - prints a Cloudflare tunnel URL
5. Put the URL/token in the backend `.env`:

```env
LLM_PROVIDER=colab
COLAB_BASE_URL=https://your-tunnel.trycloudflare.com
COLAB_TOKEN=the-same-token
```

## GPU host

```powershell
docker compose -f infra/docker-compose.yml --env-file .env --profile gpu up --build
```

The compose build context is the repository root so the image copies
`services/api/app/rag/embedder_profiles.py` to `/app/api/...`. A standalone
build from the repository root:

```powershell
docker build -f services/inference/Dockerfile -t clinical-rag-inference .
```

Then set:

```env
COLAB_BASE_URL=http://inference:8000
COLAB_TOKEN=the-same-INFERENCE_TOKEN
USE_VLLM=true
```

## CPU / Ollama

```env
USE_VLLM=false
OLLAMA_BASE_URL=http://host.docker.internal:11434
OLLAMA_MODEL=qwen3:4b
```

Embeddings and reranking run through sentence-transformers; generation is forwarded to Ollama.

## Models

| Role | Default |
|---|---|
| Generation | `Qwen/Qwen3-4B-Instruct-2507` |
| Embeddings | `pritamdeka/S-PubMedBert-MS-MARCO` (768 dims) |
| Reranker | `BAAI/bge-reranker-large` |

The baseline ids are `pubmedbert_msmarco` and `bge_reranker_large` (both
`status="active"`). Candidate embedders (BGE-large-en-v1.5, MedEmbed-large,
MedCPT query/article encoders, BGE-M3, Qwen3-Embedding-0.6B, BMRetriever-410M)
and candidate rerankers (MedCPT-Cross-Encoder, BGE-reranker-v2-m3) are
`status="candidate"` and only load when named by id.

Changing the embedding model requires a new vector index and re-embedding all
chunks. Run `python scripts/pin_model_revision.py <profile_id>` (dry run by
default, `--write` to update the registry) before using a candidate.
