import asyncio
import json
import re
from types import SimpleNamespace

from app.services import chunk_semantics, chunking
from app.services.inference import InferenceError


def test_clean_population_accepts_plain_values():
    assert chunk_semantics._clean_population("  adults,  severe   ") == "adults, severe"
    assert chunk_semantics._clean_population("children (2-12 y)") == "children (2-12 y)"
    assert chunk_semantics._clean_population("") == ""
    assert chunk_semantics._clean_population(None) == ""


def test_clean_population_rejects_noise():
    assert chunk_semantics._clean_population("x" * 100) == ""
    assert chunk_semantics._clean_population('{"adults": true}') == ""
    assert chunk_semantics._clean_population("adults\nchildren") == "adults children"


def test_parse_summaries_is_keyed_by_chunk_id_and_bounds_values():
    raw = json.dumps(
        {
            "summaries": {
                "c01": {
                    "semantic": " ".join(f"word{i}" for i in range(40)),
                    "population": "adults",
                },
                "c02": {"semantic": "Pediatric dosing differs.", "population": "{bad}"},
                "unknown": {"semantic": "Should be ignored.", "population": "adults"},
                "c03": {"semantic": "", "population": "adults"},
            }
        }
    )
    parsed = chunk_semantics.parse_summaries(raw, {"c01", "c02", "c03"})
    assert set(parsed) == {"c01", "c02"}
    assert len(parsed["c01"]["semantic"].split()) == 30
    assert parsed["c01"]["population"] == "adults"
    assert parsed["c02"]["semantic"] == "Pediatric dosing differs."
    assert parsed["c02"]["population"] == ""


def _chunk(cid, **extra):
    chunk = {
        "_id": cid,
        "text": f"Verbatim passage {cid}: Piperacillin 4.5 g IV q6h.",
        "evidenceEligible": True,
        "unitType": "rec",
        "status": "pending",
        "semantic": "",
        "population": "",
        "semanticStatus": "pending",
    }
    chunk.update(extra)
    return chunk


class _AutoInference:
    """Replies for every chunkId found in the prompt (optionally dropping IDs)."""

    def __init__(self, drop_ids=(), errors=()):
        self.drop_ids = set(drop_ids)
        self.errors = list(errors)
        self.calls = []
        self.kwargs = None

    async def generate(self, **kwargs):
        self.kwargs = kwargs
        self.calls.append(kwargs)
        if self.errors:
            raise self.errors.pop(0)
        prompt = kwargs["prompt"]
        ids = re.findall(r"^\[([^\]]+)\]", prompt, re.M)
        summaries = {
            cid: {
                "semantic": f"Meaning for {cid}.",
                "population": "adults" if cid.endswith("1") else "",
            }
            for cid in ids
            if cid not in self.drop_ids
        }
        return json.dumps({"summaries": summaries})


def _run_enrich(monkeypatch, chunks, inference, batch_size=12, sleep_fn=None):
    updates = []

    async def fake_eligible(_db, _ws, _doc):
        return chunks

    async def fake_update(
        _db,
        *,
        workspace_id,
        chunk_id,
        status,
        semantic=None,
        population=None,
        error=None,
    ):
        fields = {"semanticStatus": status, "semanticError": error}
        if semantic is not None:
            fields["semantic"] = semantic
        if population:
            fields["population"] = population
        target = next(c for c in chunks if c["_id"] == chunk_id)
        target.update(fields)
        updates.append({"chunk_id": chunk_id, "status": status, "error": error})

    async def fake_aux(_db, _ws, _inference):
        return "groq", "openai/gpt-oss-120b"

    async def fake_sleep(_seconds):
        return None

    monkeypatch.setattr(chunk_semantics, "_sleep", sleep_fn or fake_sleep)
    monkeypatch.setattr(chunk_semantics.content, "semantic_eligible_chunks", fake_eligible)
    monkeypatch.setattr(chunk_semantics.content, "update_chunk_semantics", fake_update)
    monkeypatch.setattr(chunk_semantics, "resolve_aux_provider", fake_aux)
    monkeypatch.setattr(
        chunk_semantics,
        "get_settings",
        lambda: SimpleNamespace(semantic_batch_size=batch_size),
    )
    summary = asyncio.run(
        chunk_semantics.enrich_document(
            None,
            document={"_id": "doc-1", "workspaceId": "ws-1"},
            inference=inference,
        )
    )
    return summary, updates


def test_enrich_document_batches_by_chunk_id_and_preserves_text(monkeypatch):
    chunks = [_chunk(f"c{i:02d}") for i in range(1, 26)]
    original_texts = {c["_id"]: c["text"] for c in chunks}
    inference = _AutoInference()
    summary, _ = _run_enrich(monkeypatch, chunks, inference, batch_size=12)

    assert summary["total"] == 25
    assert summary["done"] == 25
    assert summary["failed"] == 0
    assert summary["batches"] == 3
    assert len(inference.calls) == 3
    assert [len(re.findall(r"^\[([^\]]+)\]", call["prompt"], re.M)) for call in inference.calls] == [12, 12, 1]
    for chunk in chunks:
        assert chunk["text"] == original_texts[chunk["_id"]]
        assert chunk["semantic"] == f"Meaning for {chunk['_id']}."
        assert chunk["semanticStatus"] == "done"
        assert chunk["semanticError"] is None
    assert chunks[0]["population"] == "adults"
    assert chunks[1]["population"] == ""
    assert inference.kwargs["provider"] == "groq"
    assert inference.kwargs["model"] == "openai/gpt-oss-120b"
    assert "chunkId" in inference.kwargs["prompt"]


def test_enrich_document_skips_parent_and_non_evidence(monkeypatch):
    chunks = [
        _chunk("c01"),
        _chunk("c02", unitType="parent", evidenceEligible=True),
        _chunk("c03", evidenceEligible=False),
        _chunk("c04", status="rejected"),
        _chunk("c05"),
        _chunk("c06", semanticStatus="done", semantic="Already done."),
    ]
    inference = _AutoInference()
    summary, _ = _run_enrich(monkeypatch, chunks, inference, batch_size=12)

    assert summary["total"] == 2
    assert summary["done"] == 2
    assert summary["skipped"] == 4
    assert chunks[0]["semanticStatus"] == "done"
    assert chunks[4]["semanticStatus"] == "done"
    assert chunks[1]["semantic"] == ""
    assert chunks[2]["semantic"] == ""
    assert chunks[3]["semantic"] == ""
    assert chunks[5]["semantic"] == "Already done."
    assert len(inference.calls) == 1
    prompt_ids = set(re.findall(r"^\[([^\]]+)\]", inference.calls[0]["prompt"], re.M))
    assert prompt_ids == {"c01", "c05"}


def test_simulated_429_retries_with_capped_retry_after(monkeypatch):
    chunks = [_chunk("c01"), _chunk("c02"), _chunk("c03")]
    inference = _AutoInference(
        errors=[InferenceError("Groq returned HTTP 429: rate limited; retry-after: 999")]
    )
    delays = []

    async def capture_sleep(seconds):
        delays.append(seconds)

    summary, _ = _run_enrich(
        monkeypatch, chunks, inference, batch_size=12, sleep_fn=capture_sleep
    )

    assert summary["done"] == 3
    assert summary["failed"] == 0
    assert len(inference.calls) == 2
    assert delays
    assert max(delays) <= chunk_semantics.MAX_BACKOFF_SECONDS
    assert all(chunk["semanticStatus"] == "done" for chunk in chunks)


def test_missing_chunk_ids_retry_only_the_missing_ids(monkeypatch):
    chunks = [_chunk("c01"), _chunk("c02"), _chunk("c03")]
    inference = _AutoInference(drop_ids={"c03"})
    # First call drops c03; second call (retry) returns all ids in its prompt.
    original_generate = inference.generate

    async def first_drop_then_ok(**kwargs):
        if not inference.calls:
            inference.drop_ids = {"c03"}
        else:
            inference.drop_ids = set()
        return await original_generate(**kwargs)

    inference.generate = first_drop_then_ok
    summary, _ = _run_enrich(monkeypatch, chunks, inference, batch_size=12)

    assert summary["done"] == 3
    assert summary["failed"] == 0
    assert len(inference.calls) == 2
    retry_ids = set(re.findall(r"^\[([^\]]+)\]", inference.calls[1]["prompt"], re.M))
    assert retry_ids == {"c03"}
    assert all(chunk["semanticStatus"] == "done" for chunk in chunks)


def test_persistent_provider_failure_marks_failed_without_raising(monkeypatch):
    chunks = [_chunk("c01"), _chunk("c02")]
    inference = _AutoInference(
        errors=[InferenceError("Groq returned HTTP 503: unavailable")] * 4
    )
    summary, updates = _run_enrich(monkeypatch, chunks, inference, batch_size=12)

    assert summary["total"] == 2
    assert summary["done"] == 0
    assert summary["failed"] == 2
    assert all(chunk["semanticStatus"] == "failed" for chunk in chunks)
    assert all(chunk["text"].startswith("Verbatim passage") for chunk in chunks)
    assert all(update["error"] for update in updates if update["status"] == "failed")


def test_carry_fields_preserves_done_semantic_status():
    previous = {
        "status": "accepted",
        "semantic": "old meaning",
        "semanticStatus": "done",
        "population": "adults",
        "indexStatus": "not_indexed",
    }
    current = {"semantic": "", "population": "", "semanticStatus": "pending"}
    carried = chunking._carry_fields(
        previous, current, embedding_model="m", embedding_hash="h"
    )
    assert carried["semantic"] == "old meaning"
    assert carried["semanticStatus"] == "done"

    fresh = {"semantic": "new meaning", "population": "pediatric", "semanticStatus": "pending"}
    carried = chunking._carry_fields(
        previous, fresh, embedding_model="m", embedding_hash="h"
    )
    assert "semantic" not in carried
    assert "semanticStatus" not in carried


def test_maybe_enqueue_semantic_only_runs_inside_real_worker(monkeypatch):
    from app.workers import tasks

    calls = []

    async def fake_enqueue(*args, **kwargs):
        calls.append(kwargs)
        return {"_id": "job-sem"}

    monkeypatch.setattr(tasks.jobs, "enqueue", fake_enqueue)
    monkeypatch.setattr(
        tasks, "get_settings", lambda: SimpleNamespace(chunk_semantic_enabled=True)
    )
    ctx = {"db": object(), "inference": object()}
    asyncio.run(
        tasks._maybe_enqueue_semantic(
            ctx, workspace_id="ws-1", document_id="doc-1"
        )
    )
    assert calls == []

    ctx["redis"] = object()
    asyncio.run(
        tasks._maybe_enqueue_semantic(
            ctx, workspace_id="ws-1", document_id="doc-1"
        )
    )
    assert len(calls) == 1
    assert calls[0]["job_type"] == "semantic"
    assert calls[0]["function"] == "semantic_chunk_task"
    assert calls[0]["payload"] == {"documentId": "doc-1"}


def test_backoff_honours_retry_after_and_caps_rate_limit():
    assert chunk_semantics._retry_after_seconds("retry-after: 999") == 999.0
    assert chunk_semantics._retry_after_seconds("Please try again in 2m") == 120.0
    assert chunk_semantics._retry_after_seconds("Please try again in 750ms") == 0.75
    first = chunk_semantics._backoff_delay(0, "Groq returned HTTP 429: rate limit")
    assert chunk_semantics.RATE_LIMIT_BASE_SECONDS <= first <= chunk_semantics.MAX_BACKOFF_SECONDS
    later = chunk_semantics._backoff_delay(3, "Groq returned HTTP 429: rate limit")
    assert later <= chunk_semantics.MAX_BACKOFF_SECONDS
    capped = chunk_semantics._backoff_delay(0, "retry-after: 999")
    assert capped <= chunk_semantics.MAX_BACKOFF_SECONDS
