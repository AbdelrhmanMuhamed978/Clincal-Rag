"""Guard against drift between .env.example and application settings.

`.env.example` is the operator-facing configuration reference. A key that the
API does not read is a trap, and a setting that is absent from the example is
easy to miss during deployment. The comparison is exact: every Settings field
must be documented, and every documented key must map to Settings unless it is
consumed by the Compose stack or the inference server.

Tier 1 keys are safety- or retrieval-critical: their example value must equal
the code default. An intentional deployment override is allowed only when the
line carries an inline ``# deploy-override: <reason>`` marker. Tier 2 keys only
have to exist; their value is a deployment choice.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from app.core.config import Settings

REPO_ROOT = Path(__file__).resolve().parents[3]
ENV_EXAMPLE = REPO_ROOT / ".env.example"

# Consumed by infra/docker-compose.yml or services/inference, not by Settings.
INFRA_ONLY_KEYS = {
    "COLAB_DOCKER_BASE_URL",
    "GPU_MEMORY_UTILIZATION",
    "HF_CACHE_DIR",
    "INFERENCE_TOKEN",
    "LOCAL_INFERENCE_TOKEN",
    "MAX_LOADED_MODELS",
    "MAX_MODEL_LEN",
    "MONGO_ROOT_PASSWORD",
    "MONGO_ROOT_USERNAME",
    "USE_VLLM",
}

# Safety and retrieval values that must not drift silently. Retention keys are
# added below so a new RETENTION_* setting becomes Tier 1 automatically.
TIER1_KEYS = {
    "ACCESS_TOKEN_MINUTES",
    "HYBRID_SEARCH_ENABLED",
    "INFERENCE_MODE",
    "MIN_QUOTE_MATCH",
    "MIN_RERANK",
    "NON_EVIDENCE_POLICY",
    "PHI_REDACTION_ENABLED",
    "REFRESH_TOKEN_DAYS",
    "SEMANTIC_GATE_ENABLED",
    "VERIFIER_LOCKED",
} | {
    name.upper()
    for name in Settings.model_fields
    if name.startswith("retention_")
}

_KEY_RE = re.compile(r"^(?P<key>[A-Z][A-Z0-9_]*)=(?P<value>.*)$")
_OVERRIDE_RE = re.compile(r"\s+#\s*deploy-override:\s*(?P<reason>.*?)\s*$")


@dataclass(frozen=True)
class EnvEntry:
    key: str
    value: str
    line_number: int
    override_marker: bool = False
    override_reason: str | None = None


def parse_env_text(text: str) -> dict[str, EnvEntry]:
    """Parse upper-case KEY=VALUE lines and optional deploy-override markers."""
    entries: dict[str, EnvEntry] = {}
    duplicates: list[str] = []
    for line_number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _KEY_RE.match(line)
        if not match:
            continue
        key = match.group("key")
        value = match.group("value")
        override_marker = False
        override_reason: str | None = None
        override = _OVERRIDE_RE.search(value)
        if override:
            override_marker = True
            value = value[: override.start()].strip()
            override_reason = override.group("reason").strip() or None
        if key in entries:
            duplicates.append(key)
        entries[key] = EnvEntry(
            key=key,
            value=value,
            line_number=line_number,
            override_marker=override_marker,
            override_reason=override_reason,
        )
    if duplicates:
        raise ValueError(f"duplicate keys in .env.example: {sorted(set(duplicates))}")
    return entries


def _default_matches(default: object, actual: str) -> bool:
    """Compare an env string to a field default without formatting noise."""
    if isinstance(default, bool):
        return actual.lower() == str(default).lower()
    if isinstance(default, int):
        try:
            return int(actual) == default
        except ValueError:
            return False
    if isinstance(default, float):
        try:
            return float(actual) == default
        except ValueError:
            return False
    return actual == str(default)


def validate(entries: dict[str, EnvEntry]) -> list[str]:
    """Return every Tier 1/Tier 2 problem in one pass."""
    fields = Settings.model_fields
    documented = set(entries)
    settings_keys = {name.upper() for name in fields}
    expected = settings_keys | INFRA_ONLY_KEYS
    errors: list[str] = []

    for missing in sorted(settings_keys - documented):
        errors.append(f"missing Settings key: {missing}")
    for unknown in sorted(documented - expected):
        errors.append(f"unknown key: {unknown}")

    for key, entry in sorted(entries.items()):
        if entry.override_marker and not entry.override_reason:
            errors.append(
                f"{key}:{entry.line_number}: '# deploy-override:' needs a reason"
            )
            continue
        if entry.override_reason:
            continue
        if key not in TIER1_KEYS or key.lower() not in fields:
            continue
        if key == "MIN_RERANK" and fields["min_rerank"].default is None:
            # Profile-derived default: the example documents the baseline
            # reranker profile's calibrated_min_score.
            from app.rag.embedder_profiles import (
                DEFAULT_RERANKER_ID,
                get_reranker_profile,
            )

            default = get_reranker_profile(DEFAULT_RERANKER_ID).calibrated_min_score
        else:
            default = fields[key.lower()].default
        if not _default_matches(default, entry.value):
            errors.append(
                f"{key}:{entry.line_number}: value {entry.value!r} != code default "
                f"{default!r}; add '# deploy-override: <reason>' only if intentional"
            )
    return errors


def _load() -> dict[str, EnvEntry]:
    return parse_env_text(ENV_EXAMPLE.read_text(encoding="utf-8"))


def test_env_example_passes_all_tiers() -> None:
    assert validate(_load()) == []


def test_all_retention_keys_are_tier1() -> None:
    assert {
        "RETENTION_RUNS_DAYS",
        "RETENTION_JOBS_DAYS",
        "RETENTION_CONVERSATIONS_DAYS",
        "RETENTION_AUDIT_DAYS",
    } <= TIER1_KEYS


def test_tier1_mismatch_is_rejected() -> None:
    entries = _load()
    entries["VERIFIER_LOCKED"] = replace(entries["VERIFIER_LOCKED"], value="false")
    errors = validate(entries)
    assert any("VERIFIER_LOCKED" in error for error in errors)


def test_tier1_override_marker_allows_intentional_mismatch() -> None:
    entries = _load()
    entries["HYBRID_SEARCH_ENABLED"] = replace(
        entries["HYBRID_SEARCH_ENABLED"],
        value="false",
        override_marker=True,
        override_reason="CPU-only deployment",
    )
    assert validate(entries) == []


def test_override_marker_requires_a_reason() -> None:
    entries = _load()
    entries["MIN_RERANK"] = replace(
        entries["MIN_RERANK"],
        value="0.90",
        override_marker=True,
        override_reason=None,
    )
    errors = validate(entries)
    assert any("needs a reason" in error for error in errors)


def test_tier2_value_is_free() -> None:
    entries = _load()
    entries["TOP_K"] = replace(entries["TOP_K"], value="99")
    assert validate(entries) == []


def test_missing_and_unknown_keys_are_reported() -> None:
    entries = _load()
    del entries["TOP_K"]
    entries["NOT_SETTING"] = EnvEntry(
        key="NOT_SETTING", value="1", line_number=999
    )
    errors = validate(entries)
    assert any("missing Settings key: TOP_K" in error for error in errors)
    assert any("unknown key: NOT_SETTING" in error for error in errors)


def test_duplicate_keys_are_reported() -> None:
    with pytest.raises(ValueError, match="duplicate keys"):
        parse_env_text("TOP_K=1\nTOP_K=2\n")


def test_env_example_has_no_hardcoded_model_fallback_keys() -> None:
    entries = _load()
    for key in ("EXTERNAL_LLM_MODEL", "EXTERNAL_LLM_MODELS", "GROQ_MODEL", "GROQ_MODELS"):
        assert key not in entries
