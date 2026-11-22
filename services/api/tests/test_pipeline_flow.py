import asyncio

from app.rag import pipeline

CHUNK = (
    "In adults with septic shock, we recommend norepinephrine as the first-line agent over dopamine."
)
ANSWER = (
    "SOURCE: S1\n"
    "RECOMMENDATION: Norepinephrine is recommended as the first-line agent in adults with septic shock.\n"
    "QUOTE: we recommend norepinephrine as the first-line agent"
)


class FakeBackend:
    async def retrieve(self, query: str):
        return {
            "context": CHUNK,
            "chunks": [
                {
                    "chunk_id": "c1",
                    "society": "SCCM",
                    "year": "2026",
                    "status": "final",
                    "section": "Shock",
                    "page": "3",
                    "strength": "strong",
                    "text": CHUNK,
                    "rerank_score": 0.91,
                }
            ],
        }

    async def generate(self, prompt: str, max_new_tokens: int = 400) -> str:
        if "Rewrite the clinician's message" in prompt:
            return "norepinephrine septic shock first line"
        return ANSWER


def test_single_question_flow_returns_verified_citation():
    async def run():
        events = []

        async def emit(message: str) -> None:
            events.append(message)

        return await pipeline.analyze("vasopressors in septic shock", FakeBackend(), emit), events

    result, events = asyncio.run(run())
    assert events
    assert len(result["problems"]) == 1
    problem = result["problems"][0]
    assert problem["status"] == "ok"
    assert len(problem["items"]) == 1
    assert problem["items"][0]["citation"]["label"].startswith("SCCM 2026")
    assert problem["items"][0]["citation"]["page"] == "3"
    assert result["not_covered"] == []
