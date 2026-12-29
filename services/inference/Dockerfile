# Lightweight GPU image: embedder + reranker only (no vLLM, no local LLM).
# Text generation stays on the External LLM provider.
#
# Build context is the repository root so the image copies the single
# canonical profile registry from services/api/app/rag/embedder_profiles.py.
#   docker build -f services/inference/Dockerfile -t clinical-rag-inference .
# Or through the GPU compose overlay:
#   docker compose --env-file .env -f infra/docker-compose.yml \
#     -f infra/docker-compose.gpu.yml up -d --build inference
#
# The old vLLM-based image (optional local /generate) is kept as Dockerfile.vllm.
FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/root/.cache/huggingface \
    USE_VLLM=false

WORKDIR /app

RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir \
        "fastapi>=0.115,<1" \
        "uvicorn[standard]>=0.34,<1" \
        "pydantic>=2.10,<3" \
        "httpx>=0.28,<1" \
        "transformers==4.57.6" \
        "sentence-transformers==4.1.0"

COPY services/inference/server.py /app/server.py
COPY services/api/app/rag/embedder_profiles.py /app/api/app/rag/embedder_profiles.py

EXPOSE 8000

ENTRYPOINT []
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
