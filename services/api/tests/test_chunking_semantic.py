import asyncio

from app.services import chunking


def test_clean_population_accepts_plain_values():
    assert chunking._clean_population("  adults,  severe   ") == "adults, severe"
    assert chunking._clean_population("children (2-12 y)") == "children (2-12 y)"
    assert chunking._clean_population("") == ""
    assert chunking._clean_population(None) == ""


def test_clean_population_rejects_noise():
    assert chunking._clean_population("x" * 100) == ""
    assert chunking._clean_population('{"adults": true}') == ""
    assert chunking._clean_population("adults\nchildren") == "adults children"


class _FakeInference:
    def __init__(self, reply):
        self.reply = reply

    async def generate(self, **kwargs):
        self.kwargs = kwargs
        return self.reply


def _run_semantics(monkeypatch, reply):
    async def fake_aux(_db, _workspace_id, _inference):
        return "groq", "openai/gpt-oss-120b"

    monkeypatch.setattr(chunking, "resolve_aux_provider", fake_aux)
    chunks = [{"text": "one"}, {"text": "two"}]
    inference = _FakeInference(reply)
    done = asyncio.run(
        chunking._semantic_summaries(
            None,
            document={"_id": "doc-1", "workspaceId": "ws-1"},
            inference=inference,
            chunks=chunks,
            limit=10,
            progress=None,
        )
    )
    return chunks, done, inference


def test_semantic_summaries_fill_semantic_and_population(monkeypatch):
    reply = (
        '{"summaries": ['
        '{"index": 1, "semantic": "Adults with cIAI get ceftriaxone.", "population": "adults"},'
        '{"index": 2, "semantic": "Pediatric dosing differs.", "population": "{bad}"}'
        "]}"
    )
    chunks, done, inference = _run_semantics(monkeypatch, reply)

    assert done == 2
    assert chunks[0]["semantic"] == "Adults with cIAI get ceftriaxone."
    assert chunks[0]["population"] == "adults"
    assert chunks[1]["semantic"] == "Pediatric dosing differs."
    assert "population" not in chunks[1]
    assert inference.kwargs["provider"] == "groq"
    assert inference.kwargs["model"] == "openai/gpt-oss-120b"


def test_semantic_summaries_survive_bad_json(monkeypatch):
    chunks, done, _ = _run_semantics(monkeypatch, "not json at all")
    assert done == 0
    assert all("semantic" not in chunk for chunk in chunks)


def test_carry_fields_prefers_fresh_and_fills_empty():
    previous = {
        "status": "accepted",
        "strength": "A-II",
        "population": "adults",
        "semantic": "old meaning",
        "reviewedBy": "admin",
        "reviewedAt": "2026-11-27",
        "indexStatus": "not_indexed",
    }
    current = {"strength": "B-III", "population": "", "semantic": ""}
    carried = chunking._carry_fields(
        previous, current, embedding_model="m", embedding_hash="h"
    )
    assert carried["status"] == "accepted"
    assert carried["reviewedBy"] == "admin"
    assert "strength" not in carried
    assert carried["population"] == "adults"
    assert carried["semantic"] == "old meaning"

    fresh = {"strength": "B-III", "population": "pediatric", "semantic": "new meaning"}
    carried = chunking._carry_fields(
        previous, fresh, embedding_model="m", embedding_hash="h"
    )
    assert "population" not in carried
    assert "semantic" not in carried
    assert "strength" not in carried