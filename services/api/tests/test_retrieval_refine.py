import asyncio

from app.rag.pipeline import retrieve_problem


class FakeBackend:
    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    async def retrieve(self, query):
        self.calls.append(query)
        chunks = self.answers.get(query, [])
        return {"chunks": chunks, "context": ""}


def _chunk(text, score=0.9):
    return {
        "text": text,
        "rerank_score": score,
        "section": "Treatment",
        "page": 3,
    }


def test_uncovered_facet_is_refined_once():
    problem = {
        "title": "empiric therapy",
        "queries": ["empiric therapy"],
        "facets": [
            {"name": "treatment", "query": "empiric therapy", "required": True},
            {"name": "dosing", "query": "vancomycin dose", "required": True},
        ],
    }
    backend = FakeBackend(
        {
            "empiric therapy": [_chunk("Start piperacillin tazobactam promptly.")],
            "vancomycin dose": [],
            "empiric therapy dosing vancomycin dose": [
                _chunk("Give vancomycin 15 mg/kg every 12 hours.")
            ],
        }
    )
    ret = asyncio.run(retrieve_problem(problem, backend, max_chunks=8, min_score=0.0))
    assert ret["missingFacets"] == []
    assert [facet["covered"] for facet in ret["facets"]] == [True, True]
    assert backend.calls.count("empiric therapy dosing vancomycin dose") == 1
    assert len(ret["sources"]) == 2


def test_refinement_runs_only_when_some_facet_was_covered():
    problem = {
        "title": "empiric therapy",
        "queries": ["empiric therapy"],
        "facets": [
            {"name": "treatment", "query": "empiric therapy", "required": True},
        ],
    }
    backend = FakeBackend({"empiric therapy": []})
    ret = asyncio.run(retrieve_problem(problem, backend, max_chunks=8, min_score=0.0))
    assert not any("treatment" in query for query in backend.calls)
    assert ret["missingFacets"] == ["treatment"]