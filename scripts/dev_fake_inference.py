"""Development-only deterministic inference stub for the live plumbing test.

NOT part of the product and NOT suitable for clinical use. It emulates the
Colab contract so the full parse -> chunk -> index -> retrieve -> draft ->
verify path can be tested without a GPU.

Run:
    python scripts/dev_fake_inference.py
or:
    uvicorn scripts.dev_fake_inference:app --host 0.0.0.0 --port 8100

Set INFERENCE_TOKEN in the environment to match COLAB_TOKEN in `.env`.
"""
from __future__ import annotations

import hashlib
import hmac
import math
import os
import re
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

TOKEN = os.getenv("INFERENCE_TOKEN", "local-test-token")
DIM = 768

app = FastAPI(title="Fake inference for live plumbing test")


def auth(x_inference_token: str | None = Header(default=None, alias="X-Inference-Token")) -> None:
    if not hmac.compare_digest(x_inference_token or "", TOKEN):
        raise HTTPException(status_code=401, detail="Invalid inference token")


class EmbedIn(BaseModel):
    texts: list[str] = Field(min_length=1)


class RerankIn(BaseModel):
    query: str
    documents: list[str] = Field(min_length=1)


class GenerateIn(BaseModel):
    prompt: str
    max_new_tokens: int = 500
    temperature: float = 0.0
    repetition_penalty: float = 1.0


class ChatIn(BaseModel):
    model: str
    messages: list[dict[str, Any]]
    temperature: float = 0.0
    max_tokens: int = 500


def _vector(text: str) -> list[float]:
    values = [0.0] * DIM
    for token in re.findall(r"[a-z0-9]{3,}", text.lower()):
        # Prefix hashing gives a crude stem match (vasopressor/vasopressors).
        key = token[:6]
        index = int(hashlib.md5(key.encode()).hexdigest(), 16) % DIM
        values[index] += 1.0
    norm = math.sqrt(sum(v * v for v in values))
    if norm:
        values = [v / norm for v in values]
    return values


def _first_source_sentence(prompt: str) -> str | None:
    match = re.search(
        r"\[S1\][^\n]*\n(.*?)(?:\n\[S2\]|\n\nList up to|\Z)",
        prompt,
        re.DOTALL,
    )
    if not match:
        return None
    lines = [line.strip() for line in match.group(1).splitlines() if line.strip()]
    while lines and (len(lines[0].split()) <= 4 or lines[0].endswith(":")):
        lines.pop(0)
    text = re.sub(r"\s+", " ", " ".join(lines)).strip()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    candidates = [s for s in sentences if len(s.split()) >= 6 and "SOURCE:" not in s]
    return candidates[0] if candidates else (sentences[0] if sentences else None)


def answer_for(prompt: str) -> str:
    if "Output ONLY JSON" in prompt and "problems" in prompt:
        return (
            '{"problems":[{"title":"Septic shock and hypotension",'
            '"query":"vasopressors and fluid resuscitation in septic shock"}]}'
        )
    if "Rewrite the clinician's message" in prompt:
        match = re.search(r"Message:\s*(.+)", prompt, re.DOTALL)
        if match:
            return match.group(1).strip().splitlines()[0][:200]
        return "vasopressors and fluid resuscitation in septic shock"
    sentence = _first_source_sentence(prompt)
    if not sentence:
        return "NOT_FOUND"
    # Whole sentence is both recommendation and quote: maximally verifiable.
    return (
        "SOURCE: S1\n"
        f"RECOMMENDATION: {sentence}\n"
        f"QUOTE: {sentence}"
    )


@app.get("/health", dependencies=[Depends(auth)])
async def health() -> dict[str, Any]:
    return {
        "ok": True,
        "llm_model": "fake-qwen3-for-plumbing-test",
        "embedding_model": "fake-hashing-768",
        "reranker_model": "fake-reranker",
        "device": "cpu",
        "fake": True,
    }


@app.post("/embed", dependencies=[Depends(auth)])
async def embed(body: EmbedIn) -> dict[str, Any]:
    return {
        "vectors": [_vector(text) for text in body.texts],
        "model": "fake-hashing-768",
        "dim": DIM,
    }


@app.post("/rerank", dependencies=[Depends(auth)])
async def rerank(body: RerankIn) -> dict[str, Any]:
    # Deterministic, above threshold; ordering remains the vector-search order.
    return {"scores": [0.95 for _ in body.documents], "model": "fake-reranker"}


@app.post("/generate", dependencies=[Depends(auth)])
async def generate(body: GenerateIn) -> dict[str, Any]:
    return {"text": answer_for(body.prompt), "model": "fake-qwen3-for-plumbing-test"}


@app.post("/v1/chat/completions")
async def chat(body: ChatIn) -> dict[str, Any]:
    prompt = "\n".join(str(m.get("content", "")) for m in body.messages)
    return {
        "id": "chatcmpl-fake",
        "object": "chat.completion",
        "model": body.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": answer_for(prompt)},
                "finish_reason": "stop",
            }
        ],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8100)
