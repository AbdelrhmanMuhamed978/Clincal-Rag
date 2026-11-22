# Inference service

Stateless model service used by the FastAPI backend.

```text
GET  /health
POST /embed      { "texts": ["..."] }                         -> { vectors, model, dim }
POST /rerank     { "query": "...", "documents": ["..."] }      -> { scores, model }
POST /generate   { "prompt": "...", "max_new_tokens": 500 }    -> { text, model }
```

All endpoints require:

```text
X-Inference-Token: <INFERENCE_TOKEN>
```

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

Changing the embedding model requires a new vector index and re-embedding all chunks.
