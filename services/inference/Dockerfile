# GPU image. vLLM provides CUDA/PyTorch; sentence-transformers is added for
# sentence-transformers profiles and CrossEncoder rerankers. For CPU-only
# generation set USE_VLLM=false and OLLAMA_BASE_URL to a host Ollama instance.
#
# Build context is the repository root so the image can copy the single
# canonical profile registry from services/api/app/rag/embedder_profiles.py
# (no duplicate copy lives under services/inference). Build with:
#   docker build -f services/inference/Dockerfile -t clinical-rag-inference .
FROM vllm/vllm-openai:latest

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN python -m pip install --no-cache-dir fastapi "uvicorn[standard]" "sentence-transformers>=3.3,<6" "httpx>=0.28,<1"

COPY services/inference/server.py /app/server.py
COPY services/api/app/rag/embedder_profiles.py /app/api/app/rag/embedder_profiles.py

EXPOSE 8000

ENTRYPOINT []
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
