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
    assert result["summary"]
    assert result["summary_source"] == "fallback"


def test_approved_plan_skips_llm_planning_and_uses_exact_queries():
    prompts: list[str] = []

    class Backend(FakeBackend):
        async def generate(self, prompt: str, max_new_tokens: int = 400) -> str:
            prompts.append(prompt)
            return await super().generate(prompt, max_new_tokens)

    async def run():
        async def emit(message: str) -> None:
            return None

        return await pipeline.analyze(
            "vasopressors in septic shock",
            Backend(),
            emit,
            approved_plan=[
                {
                    "title": "Septic shock",
                    "queries": ["approved query one", "approved query two"],
                }
            ],
        )

    result = asyncio.run(run())
    assert result["plan_source"] == "doctor_approved"
    assert len(result["plan"]) == 1
    assert result["plan"][0]["title"] == "Septic shock"
    assert result["plan"][0]["queries"] == ["approved query one", "approved query two"]
    assert not any("Rewrite the clinician's message" in prompt for prompt in prompts)
    assert result["problems"][0]["status"] == "ok"


def test_approved_plan_empty_raises():
    async def run():
        async def emit(message: str) -> None:
            return None

        return await pipeline.analyze(
            "vasopressors in septic shock",
            FakeBackend(),
            emit,
            approved_plan=[{"title": "Empty", "queries": ["   "]}],
        )

    try:
        asyncio.run(run())
    except ValueError as exc:
        assert "approved search plan" in str(exc).lower()
    else:
        raise AssertionError("empty approved plan must raise")


def test_lookup_question_skips_composer_and_shows_verified_quote():
    prompts = []

    class Backend(FakeBackend):
        async def generate(self, prompt: str, max_new_tokens: int = 400) -> str:
            prompts.append(prompt)
            return await super().generate(prompt, max_new_tokens)

    async def run():
        async def emit(message: str) -> None:
            return None

        return await pipeline.analyze(
            "What is the first-line vasopressor for septic shock?",
            Backend(),
            emit,
        )

    result = asyncio.run(run())
    assert result["answerMode"] == "lookup"
    assert result["answer"]["mode"] == "lookup"
    assert result["answer"]["source"] == "fallback"
    assert "we recommend norepinephrine as the first-line agent" in result["answer"]["bottomLine"]
    assert not any("structured answer" in prompt for prompt in prompts)


def test_rerank_failure_marks_result_degraded():
    class DegradedBackend(FakeBackend):
        async def retrieve(self, query: str):
            data = await super().retrieve(query)
            data["degraded"] = True
            data["rerankFailed"] = True
            return data

    async def run():
        async def emit(message: str) -> None:
            return None

        return await pipeline.analyze("vasopressors in septic shock", DegradedBackend(), emit)

    result = asyncio.run(run())
    assert result["degraded"] is True
    assert result["rerankFailed"] is True
    assert any("reranker" in warning for warning in result["warnings"])


def test_short_title_keeps_the_end_of_a_long_question():
    question = (
        "When should antiretroviral therapy be started in a newly diagnosed adult with HIV?"
    )
    title = pipeline.short_title(question)
    assert title.endswith("HIV?")
    assert "HIV" in title


def test_negated_infection_does_not_add_sepsis_rule():
    text = (
        "A 28-year-old woman newly diagnosed with HIV presents to an outpatient clinic. "
        "She feels completely well and has no symptoms or physical signs of opportunistic "
        "infections (WHO clinical stage 1)."
    )
    titles = [p["title"] for p in pipeline.rule_problems(text, [])]
    assert "Antimicrobial therapy in sepsis" not in titles


def test_positive_infection_still_adds_antimicrobial_rule():
    text = "A 70-year-old man presents with fever, hypotension and sepsis."
    titles = [p["title"] for p in pipeline.rule_problems(text, [])]
    assert "Antimicrobial therapy in sepsis" in titles


def test_plan_falls_back_to_the_question_when_llm_is_empty():
    class EmptyBackend:
        async def generate(self, prompt: str, max_new_tokens: int = 400) -> str:
            return ""

    text = (
        "A 28-year-old woman newly diagnosed with HIV presents to an outpatient clinic. "
        "She feels completely well and has no symptoms or physical signs of opportunistic "
        "infections (WHO clinical stage 1).\n\n"
        "According to the 2025 WHO guidelines on the management of advanced HIV disease, "
        "what is the preferred method to assess whether she has advanced HIV disease, "
        "and what threshold defines it in adults?"
    )

    async def run():
        return await pipeline.make_plan(text, [], None, EmptyBackend(), 8)

    plan, source, debug = asyncio.run(run())
    assert source == "question"
    assert len(plan) == 1
    assert "advanced hiv" in plan[0]["query"].lower()
    assert debug["llm_empty"] is True
    assert debug["llm_chars"] == 0
