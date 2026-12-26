"""Stateless inference server for Colab or a GPU host.

Endpoints:
  GET  /health
  POST /embed
  POST /rerank
  POST /unload
  POST /generate

It deliberately contains no MongoDB, PDF, chunking or business logic.
Embedding and reranking profiles come from ``app.rag.embedder_profiles``
(copied into the image from the API tree at build time; single source).
Models load lazily on first use, at most ``MAX_LOADED_MODELS`` are kept in
memory (LRU eviction), and weights are safetensors-only unless the profile is
on the explicit pickle allowlist in the registry.
"""
from __future__ import annotations

import asyncio
import gc
import hmac
import math
import os
import sys
import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

_HERE = Path(__file__).resolve().parent
# Repo layout: services/inference/server.py -> services/api.
# Image layout: /app/server.py -> /app/api (copied from the same canonical file).
_API_DIR = next(
    (
        candidate
        for candidate in (_HERE / "api", _HERE.parent / "api")
        if (candidate / "app" / "rag" / "embedder_profiles.py").is_file()
    ),
    _HERE.parent / "api",
)
if _API_DIR.is_dir() and str(_API_DIR) not in sys.path:
    sys.path.insert(0, str(_API_DIR))

from app.rag.embedder_profiles import (  # noqa: E402
    DEFAULT_EMBEDDER_ID,
    DEFAULT_RERANKER_ID,
    EMBEDDER_PROFILES,
    PICKLE_WEIGHT_ALLOWLIST,
    RERANKER_PROFILES,
    TRUST_REMOTE_CODE_ALLOWLIST,
    EmbedderProfile,
    RerankerProfile,
    apply_embedding_prefix,
    format_rerank_input,
)

INFERENCE_TOKEN = os.getenv("INFERENCE_TOKEN", "change-me")
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
USE_VLLM = os.getenv("USE_VLLM", "true").lower() == "true"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b")
MAX_BATCH = int(os.getenv("MAX_BATCH", "64"))
MAX_MODEL_LEN = int(os.getenv("MAX_MODEL_LEN", "8192"))
MAX_NEW_TOKENS_CAP = int(os.getenv("MAX_NEW_TOKENS_CAP", "2048"))
MAX_LOADED_MODELS = max(1, int(os.getenv("MAX_LOADED_MODELS", "2")))
RERANK_MAX_CHARS = int(os.getenv("RERANK_MAX_CHARS", "2000"))
EMBED_BATCH_SIZE = max(1, int(os.getenv("EMBED_BATCH_SIZE", "16")))

app = FastAPI(title="Clinical RAG Inference", version="3.0.0")

_state_lock = threading.RLock()
_loaded_models: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
_file_cache: dict[tuple[str, str], list[str]] = {}
_peak_vram_mb = 0.0

_vllm_lock = threading.Lock()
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


# ---------------------------------------------------------------------------
# VRAM reporting
# ---------------------------------------------------------------------------


def _reset_peak_vram() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        return


def _read_peak_vram_mb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return round(float(torch.cuda.max_memory_allocated()) / (1024 * 1024), 2)
    except Exception:
        pass
    return 0.0


def _read_allocated_vram_mb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return round(float(torch.cuda.memory_allocated()) / (1024 * 1024), 2)
    except Exception:
        pass
    return 0.0


def _record_peak(value: float) -> float:
    global _peak_vram_mb
    with _state_lock:
        if value > _peak_vram_mb:
            _peak_vram_mb = value
    return value


# ---------------------------------------------------------------------------
# Weight safety
# ---------------------------------------------------------------------------


def weights_use_safetensors(
    profile_id: str, files: list[str], *, allowlist: frozenset[str] = PICKLE_WEIGHT_ALLOWLIST
) -> bool:
    """Return True when safetensors weights exist; refuse unallowlisted pickle.

    ``files`` is the repository file listing.  If any ``.safetensors`` file is
    present, loading with safetensors is required.  Otherwise the profile must
    be on the explicit allowlist; pure-pickle profiles return False so the
    loader is told not to require safetensors.
    """
    lower = [name.lower() for name in files]
    if any(name.endswith(".safetensors") for name in lower):
        return True
    pickle_files = [
        name
        for name in lower
        if name.endswith((".bin", ".pt", ".pth", ".ckpt"))
    ]
    if not pickle_files:
        raise HTTPException(
            status_code=502,
            detail=f"No model weights found for profile {profile_id}",
        )
    if profile_id not in allowlist:
        raise HTTPException(
            status_code=403,
            detail=(
                f"Refusing pickle weights for profile {profile_id}; only "
                "safetensors are allowed unless the profile is on the explicit "
                "allowlist"
            ),
        )
    return False


def check_trust_remote_code(profile: EmbedderProfile | RerankerProfile) -> None:
    if profile.trust_remote_code and profile.id not in TRUST_REMOTE_CODE_ALLOWLIST:
        raise HTTPException(
            status_code=403,
            detail=(
                f"Profile {profile.id} requires trust_remote_code, which is not "
                "allowed unless the profile is on the explicit allowlist"
            ),
        )


def _model_files(model_id: str, revision: str) -> list[str]:
    key = (model_id, revision)
    with _state_lock:
        cached = _file_cache.get(key)
    if cached is not None:
        return cached
    local = Path(model_id)
    if local.is_dir():
        files = [
            str(path.relative_to(local)).replace("\\", "/")
            for path in local.rglob("*")
            if path.is_file()
        ]
    else:
        from huggingface_hub import HfApi

        info = HfApi().model_info(repo_id=model_id, revision=revision)
        files = [str(s.rfilename) for s in (info.siblings or [])]
    with _state_lock:
        _file_cache[key] = files
    return files


def _weights_for(profile_id: str, model_id: str, revision: str) -> bool:
    return weights_use_safetensors(profile_id, _model_files(model_id, revision))


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------


def _torch_dtype(dtype: str, device: str) -> Any:
    import torch

    if device != "cuda":
        return torch.float32
    return {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }[dtype]


def _build_embedder(
    profile: EmbedderProfile,
    mode: str,
    device: str,
    use_safetensors: bool,
) -> dict[str, Any]:
    model_name = profile.model_for(mode)
    revision = profile.revision_for(mode)
    torch_dtype = _torch_dtype(profile.dtype, device)
    if profile.loader == "sentence_transformers":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(
            model_name,
            device=device,
            revision=revision,
            trust_remote_code=profile.trust_remote_code,
            model_kwargs={
                "torch_dtype": torch_dtype,
                "use_safetensors": use_safetensors,
            },
            tokenizer_kwargs={"padding_side": profile.padding_side},
        )
        return {"model": model}
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        revision=revision,
        padding_side=profile.padding_side,
        trust_remote_code=profile.trust_remote_code,
    )
    model = AutoModel.from_pretrained(
        model_name,
        revision=revision,
        torch_dtype=torch_dtype,
        use_safetensors=use_safetensors,
        trust_remote_code=profile.trust_remote_code,
    )
    model.to(device)
    model.eval()
    return {"model": model, "tokenizer": tokenizer}


def _build_reranker(
    profile: RerankerProfile, device: str, use_safetensors: bool
) -> dict[str, Any]:
    torch_dtype = _torch_dtype(profile.dtype, device)
    if profile.loader == "cross_encoder":
        import inspect

        import torch
        from sentence_transformers import CrossEncoder

        # sentence-transformers 4.x takes activation_fn + model_kwargs, while
        # 3.x takes default_activation_function + automodel_args. Build the
        # kwargs from the installed signature so either release loads the model.
        params = inspect.signature(CrossEncoder.__init__).parameters
        kwargs: dict[str, Any] = {
            "device": device,
            "revision": profile.revision,
            "max_length": profile.max_length,
            "trust_remote_code": profile.trust_remote_code,
        }
        if "activation_fn" in params:
            kwargs["activation_fn"] = torch.nn.Identity()
        elif "default_activation_function" in params:
            kwargs["default_activation_function"] = torch.nn.Identity()
        model_args = {
            "torch_dtype": torch_dtype,
            "use_safetensors": use_safetensors,
        }
        if "model_kwargs" in params:
            kwargs["model_kwargs"] = model_args
        elif "automodel_args" in params:
            kwargs["automodel_args"] = model_args
        model = CrossEncoder(profile.model, **kwargs)
        return {"model": model}
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        profile.model,
        revision=profile.revision,
        trust_remote_code=profile.trust_remote_code,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        profile.model,
        revision=profile.revision,
        torch_dtype=torch_dtype,
        use_safetensors=use_safetensors,
        trust_remote_code=profile.trust_remote_code,
    )
    model.to(device)
    model.eval()
    return {"model": model, "tokenizer": tokenizer}


def _release_entry(entry: dict[str, Any]) -> None:
    entry.pop("model", None)
    entry.pop("tokenizer", None)
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _evict_for_capacity() -> None:
    while len(_loaded_models) >= MAX_LOADED_MODELS:
        _, entry = _loaded_models.popitem(last=False)
        _release_entry(entry)


def _embedder_key(profile: EmbedderProfile, mode: str) -> tuple[str, str]:
    suffix = f"{profile.id}:{mode}" if profile.asymmetric else profile.id
    return ("embedder", suffix)


def _ensure_embedder(profile: EmbedderProfile, mode: str) -> dict[str, Any]:
    key = _embedder_key(profile, mode)
    with _state_lock:
        entry = _loaded_models.get(key)
        if entry is not None:
            _loaded_models.move_to_end(key)
            return entry
        check_trust_remote_code(profile)
        model_name = profile.model_for(mode)
        revision = profile.revision_for(mode)
        use_safetensors = _weights_for(profile.id, model_name, revision)
        _evict_for_capacity()
        built = _build_embedder(profile, mode, _device(), use_safetensors)
        entry = {
            "kind": "embedder",
            "id": profile.id,
            "mode": mode if profile.asymmetric else None,
            "profile": profile,
            "lock": threading.Lock(),
            **built,
        }
        _loaded_models[key] = entry
        return entry


def _ensure_reranker(profile: RerankerProfile) -> dict[str, Any]:
    key = ("reranker", profile.id)
    with _state_lock:
        entry = _loaded_models.get(key)
        if entry is not None:
            _loaded_models.move_to_end(key)
            return entry
        check_trust_remote_code(profile)
        use_safetensors = _weights_for(profile.id, profile.model, profile.revision)
        _evict_for_capacity()
        built = _build_reranker(profile, _device(), use_safetensors)
        entry = {
            "kind": "reranker",
            "id": profile.id,
            "mode": None,
            "profile": profile,
            "lock": threading.Lock(),
            **built,
        }
        _loaded_models[key] = entry
        return entry


# ---------------------------------------------------------------------------
# Encoding / scoring
# ---------------------------------------------------------------------------


def _tokenize_with_eos(tokenizer: Any, batch: list[str], max_len: int) -> dict[str, Any]:
    """BMRetriever card: tokenize to max_len-1, append EOS, then pad."""
    import torch

    rows: list[list[int]] = []
    limit = max(1, max_len - 1)
    eos = int(tokenizer.eos_token_id)
    for text in batch:
        ids = tokenizer.encode(text, truncation=True, max_length=limit)
        rows.append(list(ids) + [eos])
    width = max(len(row) for row in rows)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos)
    input_ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    attention = torch.zeros((len(rows), width), dtype=torch.long)
    for index, row in enumerate(rows):
        input_ids[index, : len(row)] = torch.tensor(row, dtype=torch.long)
        attention[index, : len(row)] = 1
    return {"input_ids": input_ids, "attention_mask": attention}


def _pool_hidden(pooling: str, hidden: Any, mask: Any) -> Any:
    import torch

    if pooling == "cls":
        return hidden[:, 0]
    if pooling == "mean":
        weights = mask.unsqueeze(-1).to(hidden.dtype)
        summed = (hidden * weights).sum(dim=1)
        counts = weights.sum(dim=1).clamp(min=1e-9)
        return summed / counts
    if pooling == "last_token":
        # Documented Qwen3 / BMRetriever last-token pooling.
        left_padding = bool((mask[:, -1].sum() == mask.shape[0]).item())
        if left_padding:
            return hidden[:, -1]
        lengths = mask.sum(dim=1) - 1
        indices = torch.arange(hidden.shape[0], device=hidden.device)
        return hidden[indices, lengths]
    raise ValueError(f"Unsupported pooling: {pooling}")


def _encode_transformers(
    profile: EmbedderProfile,
    mode: str,
    entry: dict[str, Any],
    inputs: list[str],
) -> list[list[float]]:
    import torch

    tokenizer = entry["tokenizer"]
    model = entry["model"]
    device = _device()
    max_len = profile.max_length_for(mode)
    results: list[list[float]] = []
    for start in range(0, len(inputs), EMBED_BATCH_SIZE):
        batch = inputs[start : start + EMBED_BATCH_SIZE]
        if profile.append_eos:
            encoded = _tokenize_with_eos(tokenizer, batch, max_len)
        else:
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
        encoded = {
            key: value.to(device)
            for key, value in encoded.items()
            if key in ("input_ids", "attention_mask")
        }
        with torch.no_grad():
            hidden = model(**encoded).last_hidden_state
        pooled = _pool_hidden(profile.pooling, hidden, encoded["attention_mask"])
        if profile.normalize:
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        results.extend(pooled.detach().to("cpu").float().tolist())
    return results


def _encode_embedder(
    profile: EmbedderProfile,
    mode: str,
    entry: dict[str, Any],
    texts: list[str],
) -> list[list[float]]:
    inputs = [apply_embedding_prefix(profile, mode, text) for text in texts]
    if profile.loader == "sentence_transformers":
        model = entry["model"]
        with entry["lock"]:
            model.max_seq_length = profile.max_length_for(mode)
            vectors = model.encode(
                inputs,
                normalize_embeddings=profile.normalize,
                batch_size=EMBED_BATCH_SIZE,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return [[float(value) for value in vector] for vector in vectors]
    with entry["lock"]:
        return _encode_transformers(profile, mode, entry, inputs)


def _activate_scores(scores: list[float], activation: str) -> list[float]:
    if activation == "none":
        return [float(score) for score in scores]
    if activation == "sigmoid":
        result: list[float] = []
        for score in scores:
            value = float(score)
            if value >= 0:
                result.append(1.0 / (1.0 + math.exp(-value)))
            else:
                exp_value = math.exp(value)
                result.append(exp_value / (1.0 + exp_value))
        return result
    raise ValueError(f"Unsupported score activation: {activation}")


def _score_reranker(
    profile: RerankerProfile,
    entry: dict[str, Any],
    query: str,
    documents: list[str],
) -> list[float]:
    clipped = [document[:RERANK_MAX_CHARS] for document in documents]
    formatted = [format_rerank_input(profile, query, doc) for doc in clipped]
    if profile.loader == "cross_encoder":
        pairs = [item for item in formatted if isinstance(item, tuple)]
        raw = entry["model"].predict(
            pairs,
            batch_size=profile.batch_size,
            show_progress_bar=False,
        )
        return _activate_scores([float(score) for score in raw], profile.score_activation)
    import torch

    tokenizer = entry["tokenizer"]
    model = entry["model"]
    device = _device()
    scores: list[float] = []
    with entry["lock"]:
        for start in range(0, len(formatted), profile.batch_size):
            batch = formatted[start : start + profile.batch_size]
            if all(isinstance(item, tuple) for item in batch):
                queries = [item[0] for item in batch]  # type: ignore[index]
                docs = [item[1] for item in batch]  # type: ignore[index]
                encoded = tokenizer(
                    queries,
                    docs,
                    padding=True,
                    truncation=True,
                    max_length=profile.max_length,
                    return_tensors="pt",
                )
            else:
                encoded = tokenizer(
                    [str(item) for item in batch],
                    padding=True,
                    truncation=True,
                    max_length=profile.max_length,
                    return_tensors="pt",
                )
            encoded = {
                key: value.to(device)
                for key, value in encoded.items()
                if key in ("input_ids", "attention_mask", "token_type_ids")
            }
            with torch.no_grad():
                logits = model(**encoded).logits
            column = logits[:, 0] if logits.shape[-1] == 1 else logits[:, -1]
            scores.extend(float(value) for value in column.detach().to("cpu").tolist())
    return _activate_scores(scores, profile.score_activation)


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1)
    mode: Literal["query", "document"] = "document"
    embedder_id: str | None = None


class EmbedResponse(BaseModel):
    vectors: list[list[float]]
    model: str
    revision: str
    dim: int
    embedder_id: str
    mode: str
    peak_vram_mb: float = 0.0


class RerankRequest(BaseModel):
    query: str
    documents: list[str] = Field(min_length=1)
    reranker_id: str | None = None


class RerankResponse(BaseModel):
    scores: list[float]
    model: str
    revision: str
    reranker_id: str
    score_activation: str
    peak_vram_mb: float = 0.0


class UnloadRequest(BaseModel):
    kind: Literal["embedder", "reranker", "all"] = "all"
    id: str | None = None


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 500
    temperature: float = 0.0
    repetition_penalty: float = 1.0


class GenerateResponse(BaseModel):
    text: str
    model: str
    usage: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Profile resolution and state summary
# ---------------------------------------------------------------------------


def _resolve_embedder(embedder_id: str | None) -> EmbedderProfile:
    key = embedder_id or DEFAULT_EMBEDDER_ID
    profile = EMBEDDER_PROFILES.get(key)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"Unknown embedder profile: {key}")
    return profile


def _resolve_reranker(reranker_id: str | None) -> RerankerProfile:
    key = reranker_id or DEFAULT_RERANKER_ID
    profile = RERANKER_PROFILES.get(key)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"Unknown reranker profile: {key}")
    return profile


def _loaded_keys() -> set[tuple[str, str]]:
    with _state_lock:
        return set(_loaded_models.keys())


def _loaded_summary() -> list[dict[str, Any]]:
    with _state_lock:
        entries = list(_loaded_models.values())
    summary: list[dict[str, Any]] = []
    for entry in entries:
        profile = entry["profile"]
        if entry["kind"] == "embedder":
            mode = entry["mode"] or "document"
            model = profile.model_for(mode)
            revision = profile.revision_for(mode)
        else:
            model = profile.model
            revision = profile.revision
        summary.append(
            {
                "kind": entry["kind"],
                "id": entry["id"],
                "mode": entry["mode"],
                "model": model,
                "revision": revision,
            }
        )
    return summary


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


def _reported_llm_model() -> str:
    """Name the generation backend that is actually active.

    When generation is disabled (USE_VLLM=false and no Ollama URL), the
    embed/rerank server does not serve an LLM; the backend uses its external
    provider, so reporting the vLLM default model would be misleading.
    """
    if OLLAMA_BASE_URL:
        return OLLAMA_MODEL
    if USE_VLLM:
        return LLM_MODEL
    return "external"


@app.get("/health", dependencies=[Depends(require_token)])
async def health() -> dict[str, Any]:
    baseline_embedder = EMBEDDER_PROFILES[DEFAULT_EMBEDDER_ID]
    baseline_reranker = RERANKER_PROFILES[DEFAULT_RERANKER_ID]
    keys = _loaded_keys()
    loaded_embedders = {
        profile_id
        for kind, key in keys
        if kind == "embedder"
        for profile_id in EMBEDDER_PROFILES
        if key == profile_id or key.startswith(f"{profile_id}:")
    }
    loaded_rerankers = {key for kind, key in keys if kind == "reranker"}
    return {
        "ok": True,
        "llm_model": _reported_llm_model(),
        "embedding_model": baseline_embedder.query_model,
        "reranker_model": baseline_reranker.model,
        "device": _device(),
        "use_vllm": USE_VLLM,
        "ollama": bool(OLLAMA_BASE_URL),
        "max_model_len": MAX_MODEL_LEN,
        "max_new_tokens": MAX_NEW_TOKENS_CAP,
        "max_loaded_models": MAX_LOADED_MODELS,
        "active": {
            "embedder": DEFAULT_EMBEDDER_ID,
            "reranker": DEFAULT_RERANKER_ID,
        },
        "loaded": {
            "embedder": bool(loaded_embedders),
            "reranker": bool(loaded_rerankers),
            "engine": _engine is not None,
        },
        "loaded_models": _loaded_summary(),
        "embedders": {
            profile_id: {
                **profile.info(),
                "loaded": profile_id in loaded_embedders,
            }
            for profile_id, profile in EMBEDDER_PROFILES.items()
        },
        "rerankers": {
            profile_id: {
                **profile.info(),
                "loaded": profile_id in loaded_rerankers,
            }
            for profile_id, profile in RERANKER_PROFILES.items()
        },
        "peak_vram_mb": round(_peak_vram_mb, 2),
        "vram_allocated_mb": _read_allocated_vram_mb(),
    }


@app.post("/embed", response_model=EmbedResponse, dependencies=[Depends(require_token)])
async def embed(request: EmbedRequest) -> EmbedResponse:
    if len(request.texts) > MAX_BATCH:
        raise HTTPException(status_code=400, detail=f"At most {MAX_BATCH} texts per request")
    profile = _resolve_embedder(request.embedder_id)
    try:
        entry = await asyncio.to_thread(_ensure_embedder, profile, request.mode)
        _reset_peak_vram()
        vectors = await asyncio.to_thread(
            _encode_embedder, profile, request.mode, entry, request.texts
        )
        peak = _record_peak(_read_peak_vram_mb())
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Embedding failed for profile {profile.id}: {exc}",
        ) from exc
    if len(vectors) != len(request.texts):
        raise HTTPException(status_code=502, detail="Embedding count mismatch")
    if any(len(vector) != profile.dimension for vector in vectors):
        raise HTTPException(
            status_code=502,
            detail=(
                f"Embedding dimension mismatch for profile {profile.id}: "
                f"expected {profile.dimension}"
            ),
        )
    return EmbedResponse(
        vectors=[[float(value) for value in vector] for vector in vectors],
        model=profile.model_for(request.mode),
        revision=profile.revision_for(request.mode),
        dim=profile.dimension,
        embedder_id=profile.id,
        mode=request.mode,
        peak_vram_mb=peak,
    )


@app.post("/rerank", response_model=RerankResponse, dependencies=[Depends(require_token)])
async def rerank(request: RerankRequest) -> RerankResponse:
    if len(request.documents) > MAX_BATCH:
        raise HTTPException(
            status_code=400, detail=f"At most {MAX_BATCH} documents per request"
        )
    profile = _resolve_reranker(request.reranker_id)
    try:
        entry = await asyncio.to_thread(_ensure_reranker, profile)
        _reset_peak_vram()
        scores = await asyncio.to_thread(
            _score_reranker, profile, entry, request.query, request.documents
        )
        peak = _record_peak(_read_peak_vram_mb())
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Rerank failed for profile {profile.id}: {exc}",
        ) from exc
    if len(scores) != len(request.documents):
        raise HTTPException(status_code=502, detail="Rerank score count mismatch")
    return RerankResponse(
        scores=scores,
        model=profile.model,
        revision=profile.revision,
        reranker_id=profile.id,
        score_activation=profile.score_activation,
        peak_vram_mb=peak,
    )


@app.post("/unload", dependencies=[Depends(require_token)])
async def unload(request: UnloadRequest) -> dict[str, Any]:
    unloaded: list[dict[str, Any]] = []
    with _state_lock:
        keys = [
            key
            for key, entry in _loaded_models.items()
            if (request.kind == "all" or entry["kind"] == request.kind)
            and (request.id is None or entry["id"] == request.id)
        ]
        for key in keys:
            entry = _loaded_models.pop(key)
            unloaded.append(
                {"kind": entry["kind"], "id": entry["id"], "mode": entry["mode"]}
            )
            _release_entry(entry)
    return {"unloaded": unloaded, "loaded": _loaded_summary()}


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def _load_vllm():
    global _engine, _tokenizer
    if _engine is None:
        with _vllm_lock:
            if _engine is None:
                from transformers import AutoTokenizer
                from vllm.engine.arg_utils import AsyncEngineArgs
                from vllm.engine.async_llm_engine import AsyncLLMEngine

                _tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
                engine_args = AsyncEngineArgs(
                    model=LLM_MODEL,
                    tensor_parallel_size=1,
                    gpu_memory_utilization=float(os.getenv("GPU_MEMORY_UTILIZATION", "0.8")),
                    max_model_len=MAX_MODEL_LEN,
                    max_num_seqs=8,
                    dtype="half",
                    enforce_eager=True,
                    trust_remote_code=True,
                )
                _engine = AsyncLLMEngine.from_engine_args(engine_args)
    return _engine, _tokenizer


async def _generate_ollama(request: GenerateRequest) -> tuple[str, dict[str, Any]]:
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
        data = response.json()
        return (data.get("response") or "").strip(), {
            "prompt_tokens": data.get("prompt_eval_count"),
            "completion_tokens": data.get("eval_count"),
            "source": "ollama",
        }


async def _generate_vllm(request: GenerateRequest) -> tuple[str, dict[str, Any]]:
    from vllm.sampling_params import SamplingParams

    engine, tokenizer = _load_vllm()
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": request.prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    sampling = SamplingParams(
        max_tokens=min(request.max_new_tokens, MAX_NEW_TOKENS_CAP),
        temperature=request.temperature,
        top_p=0.95,
        repetition_penalty=request.repetition_penalty,
    )
    final = None
    async for output in engine.generate(prompt, sampling, str(uuid.uuid4())):
        final = output
    text = (final.outputs[0].text if final else "").strip()
    usage: dict[str, Any] = {"source": "vllm"}
    try:
        usage["prompt_tokens"] = len(tokenizer.encode(prompt))
        usage["completion_tokens"] = len(
            tokenizer.encode(text, add_special_tokens=False)
        )
    except Exception:
        pass
    return text, usage


def _fill_usage(
    usage: dict[str, Any], prompt: str, text: str
) -> dict[str, Any]:
    """Ensure every response reports token counts, estimating when needed."""
    if not usage.get("prompt_tokens"):
        usage["prompt_tokens"] = max(1, len(prompt) // 4)
        usage.setdefault("source", "estimated")
    if not usage.get("completion_tokens"):
        usage["completion_tokens"] = max(1, len(text) // 4)
        usage.setdefault("source", "estimated")
    usage["total_tokens"] = int(usage["prompt_tokens"]) + int(
        usage["completion_tokens"]
    )
    return usage


@app.post("/generate", response_model=GenerateResponse, dependencies=[Depends(require_token)])
async def generate(request: GenerateRequest) -> GenerateResponse:
    try:
        if OLLAMA_BASE_URL:
            text, usage = await _generate_ollama(request)
        elif USE_VLLM:
            text, usage = await _generate_vllm(request)
        else:
            raise HTTPException(
                status_code=503,
                detail="No generation backend configured. Set USE_VLLM=true or OLLAMA_BASE_URL.",
            )
        if not text:
            raise HTTPException(status_code=502, detail="Model returned an empty generation")
        return GenerateResponse(
            text=text,
            model=OLLAMA_MODEL if OLLAMA_BASE_URL else LLM_MODEL,
            usage=_fill_usage(usage, request.prompt, text),
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Generation failed: {exc}") from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", "8000")))
