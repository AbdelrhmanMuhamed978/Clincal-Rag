"""Config loader for the Python pipeline."""
import json, os
from typing import Any, Dict, Optional

DEFAULTS = {
    "prompts": {"plan": None, "answer": None, "rewrite": None},
    "retrieval": {"minRerank": 0.30, "topK": 8, "maxChunks": 8, "queriesPerProblem": 2},
    "chunking": {"maxTokens": 400},
    "safety": {"verifierLocked": True, "minQuoteMatch": 0.88},
}

_current: Dict[str, Any] = dict(DEFAULTS)


def load_from_dict(cfg: Optional[Dict[str, Any]]):
    global _current
    if not cfg:
        return _current
    merged = json.loads(json.dumps(DEFAULTS))
    for k, v in cfg.items():
        if isinstance(v, dict) and k in merged and isinstance(merged[k], dict):
            merged[k].update(v)
        else:
            merged[k] = v
    _current = merged
    return _current


def load_from_env():
    p = os.getenv("CONFIG_PATH")
    if p and os.path.exists(p):
        with open(p) as f:
            load_from_dict(json.load(f))
    return _current


def get(key: str, default=None):
    cur = _current
    for part in key.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return default
    return default


def prompt(name: str, fallback: str) -> str:
    v = get(f"prompts.{name}")
    return v if v else fallback
