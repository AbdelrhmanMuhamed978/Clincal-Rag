"""Pin Hugging Face model revisions in the profile registry.

Resolves the current commit hash of a profile's model repository and writes
it into ``services/api/app/rag/embedder_profiles.py`` (dry-run by default).

Usage:
    python scripts/pin_model_revision.py bge_large_en_v1_5
    python scripts/pin_model_revision.py bge_large_en_v1_5 --write
    python scripts/pin_model_revision.py --all-candidates --write
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
API_DIR = REPO_ROOT / "services" / "api"
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from app.rag.embedder_profiles import (  # noqa: E402
    EMBEDDER_PROFILES,
    RERANKER_PROFILES,
)

PROFILE_FILE = API_DIR / "app" / "rag" / "embedder_profiles.py"
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_BLOCK_RE = re.compile(
    r'(?ms)^    "[^"]+": (?:EmbedderProfile|RerankerProfile)\(\n.*?^    \),'
)


def fetch_hf_revision(repo_id: str) -> str:
    url = f"https://huggingface.co/api/models/{repo_id}"
    request = urllib.request.Request(
        url, headers={"User-Agent": "clinical-rag-pin-model-revision"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        data = json.load(response)
    sha = str(data.get("sha") or "")
    if not _SHA_RE.match(sha):
        raise ValueError(f"unexpected revision for {repo_id}: {sha!r}")
    return sha


def _profile_block(text: str, profile_id: str) -> str:
    for match in _BLOCK_RE.finditer(text):
        block = match.group(0)
        if f'id="{profile_id}"' in block:
            return block
    raise KeyError(f"profile block not found: {profile_id}")


def _replace_literal(block: str, field: str, value: str) -> str:
    pattern = re.compile(rf'({re.escape(field)}=")[^"]*(")')
    updated, count = pattern.subn(rf"\g<1>{value}\g<2>", block)
    if count != 1:
        raise ValueError(f"expected exactly one {field}= literal, found {count}")
    return updated


def resolve_profile(
    profile_id: str, *, fetcher: Callable[[str], str] = fetch_hf_revision
) -> dict[str, Any]:
    if profile_id in EMBEDDER_PROFILES:
        profile = EMBEDDER_PROFILES[profile_id]
        kind = "embedder"
        models = {
            "query": (profile.query_model, profile.query_revision),
            "document": (profile.document_model, profile.document_revision),
        }
    elif profile_id in RERANKER_PROFILES:
        profile = RERANKER_PROFILES[profile_id]
        kind = "reranker"
        models = {"rerank": (profile.model, profile.revision)}
    else:
        raise KeyError(f"unknown profile: {profile_id}")
    resolved: dict[str, str] = {}
    cache: dict[str, str] = {}
    updates: dict[str, str] = {}
    current_revisions: dict[str, str] = {}
    for role, (model, current) in models.items():
        if model not in cache:
            cache[model] = fetcher(model)
        resolved[model] = cache[model]
        if kind == "embedder":
            field = f"{role}_revision"
            updates[field] = cache[model]
            current_revisions[field] = current
        else:
            updates["revision"] = cache[model]
            current_revisions["revision"] = current
    return {
        "id": profile_id,
        "kind": kind,
        "models": sorted(resolved),
        "resolved": resolved,
        "updates": updates,
        "changed": {
            key: value
            for key, value in updates.items()
            if value != current_revisions.get(key)
        },
    }


def update_file_text(text: str, resolution: dict[str, Any]) -> tuple[str, bool]:
    profile_id = resolution["id"]
    block = _profile_block(text, profile_id)
    updated_block = block
    for field, value in resolution["updates"].items():
        updated_block = _replace_literal(updated_block, field, value)
    if updated_block == block:
        return text, False
    return text.replace(block, updated_block, 1), True


def run_pin(
    profile_ids: list[str],
    *,
    write: bool = False,
    path: Path = PROFILE_FILE,
    fetcher: Callable[[str], str] = fetch_hf_revision,
    out: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    results: list[dict[str, Any]] = []
    for profile_id in profile_ids:
        resolution = resolve_profile(profile_id, fetcher=fetcher)
        new_text, changed = update_file_text(text, resolution)
        text = new_text
        resolution["fileChanged"] = changed
        resolution["written"] = False
        if write and changed:
            resolution["written"] = True
        results.append(resolution)
        out(f"{profile_id} ({resolution['kind']}):")
        for model, revision in resolution["resolved"].items():
            out(f"  {model} -> {revision}")
        out(
            "  "
            + (
                "written to profile"
                if resolution["written"]
                else "would update profile (dry run; pass --write)"
                if changed
                else "already pinned"
            )
        )
    if write and any(item["written"] for item in results):
        path.write_text(text, encoding="utf-8")
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", nargs="?", help="profile id to pin")
    parser.add_argument(
        "--all-candidates",
        action="store_true",
        help="resolve every profile with status='candidate'",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="write resolved revisions into embedder_profiles.py",
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=PROFILE_FILE,
        help="profile registry path (default: canonical registry)",
    )
    args = parser.parse_args(argv)
    if not args.profile and not args.all_candidates:
        parser.error("provide a profile id or --all-candidates")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.all_candidates:
        ids = sorted(
            profile.id
            for profile in (
                list(EMBEDDER_PROFILES.values())
                + list(RERANKER_PROFILES.values())
            )
            if profile.status == "candidate"
        )
    else:
        ids = [args.profile]
    try:
        run_pin(ids, write=args.write, path=args.file)
    except KeyError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
