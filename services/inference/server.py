"""Stateless inference server for Colab or a GPU host.

Endpoints:
  GET  /health
  POST /embed
  POST /rerank
  POST /generate

It deliberately contains no MongoDB, PDF, chunking or business logic.
"""
from __future__ import annotations

import asyncio
import hmac
import os
import threading
import uuid
from typing import Any

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

INFERENCE_TOKEN = os.getenv("INFERENCE_TOKEN", "change-me")
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "pritamdeka/S-PubMedBert-MS-MARCO"
)
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-large")
USE_VLLM = os.getenv("USE_VLLM", "true").lower() == "true"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b")
MAX_BATCH = int(os.getenv("MAX_BATCH", "64"))

app = FastAPI(title="Clinical RAG Inference", version="2.0.0")

_lock = threading.Lock()
_embedder: Any = None
_reranker: Any = None
_engine: Any = None
_tokenizer: Any = None


def require_token(x_inference_token: str | None = Header(default=None, alias="X-Inference-Token")) -> None:
    if not hmac.compare_digest(x_inference_token or "", INFERENCE_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid inference token")


def _device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _load_embedder():
    global _embedder
    if _embedder is None:
        with _lock:
            if _embedder is None:
                from sentence_transformers import SentenceTransformer

                _embedder = SentenceTransformer(EMBEDDING_MODEL, device=_device())
    return _embedder


def _load_reranker():
    global _reranker
    if _reranker is None:
        with _lock:
            if _reranker is None:
                from sentence_transformers import CrossEncoder

                _reranker = CrossEncoder(RERANK_MODEL, device=_device(), max_length=512)
    return _reranker


def _load_vllm():
    global _engine, _tokenizer
    if _engine is None:
        with _lock:
            if _engine is None:
                from transformers import AutoTokenizer
                from vllm.engine.arg_utils import AsyncEngineArgs
                from vllm.engine.async_llm_engine import AsyncLLMEngine

                _tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
                engine_args = AsyncEngineArgs(
                    model=LLM_MODEL,
                    tensor_parallel_size=1,
                    gpu_memory_utilization=float(os.getenv("GPU_MEMORY_UTILIZATION", "0.60")),
                    max_model_len=int(os.getenv("MAX_MODEL_LEN", "8192")),
                    max_num_seqs=8,
                    dtype="half",
                    enforce_eager=True,
                    trust_remote_code=True,
                )
                _engine = AsyncLLMEngine.from_engine_args(engine_args)
    return _engine, _tokenizer


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1)


class EmbedResponse(BaseModel):
    vectors: list[list[float]]
    model: str
    dim: int


class RerankRequest(BaseModel):
    query: str
    documents: list[str] = Field(min_length=1)


class RerankResponse(BaseModel):
    scores: list[float]
    model: str


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 500
    temperature: float = 0.0
    repetition_penalty: float = 1.0


class GenerateResponse(BaseModel):
    text: str
    model: str


@app.get("/health", dependencies=[Depends(require_token)])
async def health() -> dict[str, Any]:
    return {
        "ok": True,
        "llm_model": LLM_MODEL,
        "embedding_model": EMBEDDING_MODEL,
        "reranker_model": RERANK_MODEL,
        "device": _device(),
        "use_vllm": USE_VLLM,
        "ollama": bool(OLLAMA_BASE_URL),
        "loaded": {
            "embedder": _embedder is not None,
            "reranker": _reranker is not None,
            "engine": _engine is not None,
        },
    }


@app.post("/embed", response_model=EmbedResponse, dependencies=[Depends(require_token)])
async def embed(request: EmbedRequest) -> EmbedResponse:
    if len(request.texts) > MAX_BATCH:
        raise HTTPException(status_code=400, detail=f"At most {MAX_BATCH} texts per request")
    model = _load_embedder()
    vectors = await asyncio.to_thread(
        model.encode,
        request.texts,
        normalize_embeddings=True,
        batch_size=16,
    )
    return EmbedResponse(
        vectors=[list(map(float, vector)) for vector in vectors],
        model=EMBEDDING_MODEL,
        dim=len(vectors[0]) if len(vectors) else 0,
    )


@app.post("/rerank", response_model=RerankResponse, dependencies=[Depends(require_token)])
async def rerank(request: RerankRequest) -> RerankResponse:
    if len(request.documents) > MAX_BATCH:
        raise HTTPException(status_code=400, detail=f"At most {MAX_BATCH} documents per request")
    model = _load_reranker()
    pairs = [(request.query, document[:2000]) for document in request.documents]
    raw_scores = await asyncio.to_thread(model.predict, pairs, batch_size=8)
    scores = [float(score) for score in raw_scores]
    if scores and (min(scores) < 0 or max(scores) > 1):
        import math

        scores = [1 / (1 + math.exp(-score)) for score in scores]
    return RerankResponse(scores=scores, model=RERANK_MODEL)


async def _generate_ollama(request: GenerateRequest) -> str:
    async with httpx.AsyncClient(timeout=120) as client:
        response = await client.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": request.prompt,
                "stream": False,
                "options": {
                    "num_predict": request.max_new_tokens,
                    "temperature": request.temperature,
                },
            },
        )
        response.raise_for_status()
        return (response.json().get("response") or "").strip()


async def _generate_vllm(request: GenerateRequest) -> str:
    from vllm.sampling_params import SamplingParams

    engine, tokenizer = _load_vllm()
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": request.prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    sampling = SamplingParams(
        max_tokens=min(request.max_new_tokens, 1500),
        temperature=request.temperature,
        top_p=0.95,
        repetition_penalty=request.repetition_penalty,
    )
    final = None
    async for output in engine.generate(prompt, sampling, str(uuid.uuid4())):
        final = output
    return (final.outputs[0].text if final else "").strip()


@app.post("/generate", response_model=GenerateResponse, dependencies=[Depends(require_token)])
async def generate(request: GenerateRequest) -> GenerateResponse:
    try:
        if OLLAMA_BASE_URL:
            text = await _generate_ollama(request)
        elif USE_VLLM:
            text = await _generate_vllm(request)
        else:
            raise HTTPException(
                status_code=503,
                detail="No generation backend configured. Set USE_VLLM=true or OLLAMA_BASE_URL.",
            )
        if not text:
            raise HTTPException(status_code=502, detail="Model returned an empty generation")
        return GenerateResponse(text=text, model=OLLAMA_MODEL if OLLAMA_BASE_URL else LLM_MODEL)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Generation failed: {exc}") from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", "8000")))
