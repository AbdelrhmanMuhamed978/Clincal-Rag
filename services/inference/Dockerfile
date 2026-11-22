# GPU image. vLLM provides CUDA/PyTorch; sentence-transformers is added for
# PubMedBERT and the BGE reranker. For CPU-only generation set
# USE_VLLM=false and OLLAMA_BASE_URL to a host Ollama instance.
FROM vllm/vllm-openai:latest

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN python -m pip install --no-cache-dir fastapi "uvicorn[standard]" "sentence-transformers>=3.3,<6" "httpx>=0.28,<1"

COPY server.py /app/server.py

EXPOSE 8000

ENTRYPOINT []
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
