"""The active Colab inference notebook must embed the canonical server files.

`services/Untitled11_enhanced.ipynb` is the inference runtime the user actually runs
(embed/rerank on Colab; generation is a separate MedGemma OpenAI-compatible
endpoint).  It writes the profile registry and the server into /content.  These
tests assert the notebook copies are byte-identical to the canonical repo files
and that the generated /content layout imports cleanly.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
NOTEBOOK = ROOT / "services" / "Untitled11_enhanced.ipynb"
REGISTRY = ROOT / "services" / "api" / "app" / "rag" / "embedder_profiles.py"
SERVER = ROOT / "services" / "inference" / "server.py"


def _writefile_cells() -> dict[str, str]:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for cell in nb["cells"]:
        source = "".join(cell.get("source", []))
        if not source.startswith("%%writefile "):
            continue
        first, _, body = source.partition("\n")
        out[first.split(None, 1)[1].strip()] = body
    return out


def test_notebook_embeds_the_canonical_registry_and_server() -> None:
    cells = _writefile_cells()
    assert cells["/content/api/app/rag/embedder_profiles.py"] == REGISTRY.read_text(
        encoding="utf-8"
    )
    assert cells["/content/inference_server.py"] == SERVER.read_text(encoding="utf-8")


def test_notebook_start_cell_uses_profile_env_and_new_payloads() -> None:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    sources = ["".join(cell.get("source", [])) for cell in nb["cells"]]
    start = next(source for source in sources if "uvicorn inference_server" in source)
    assert "MAX_LOADED_MODELS" in start
    assert '"USE_VLLM": "false"' in start
    assert '"mode": "document"' in start
    assert '"mode": "query"' in start
    assert "/health" in start


def test_generated_colab_layout_imports_the_server(tmp_path: Path) -> None:
    cells = _writefile_cells()
    registry_path = tmp_path / "api" / "app" / "rag" / "embedder_profiles.py"
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(
        cells["/content/api/app/rag/embedder_profiles.py"], encoding="utf-8"
    )
    (tmp_path / "inference_server.py").write_text(
        cells["/content/inference_server.py"], encoding="utf-8"
    )
    script = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(tmp_path)!r})\n"
        "import inference_server as s\n"
        "print(json.dumps({"
        "'api': str(s._API_DIR), "
        "'embedder': s._resolve_embedder(None).id, "
        "'reranker': s._resolve_reranker(None).id}))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert Path(payload["api"]) == tmp_path / "api"
    assert payload["embedder"] == "pubmedbert_msmarco"
    assert payload["reranker"] == "bge_reranker_large"
