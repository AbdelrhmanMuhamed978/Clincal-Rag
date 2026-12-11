from app.rag import evaluation

CASE = {
    "id": "c1",
    "query": "empiric therapy",
    "expectedPhrases": ["meropenem", "piperacillin tazobactam", "carbapenem"],
}
CHUNKS = [
    {"text": "Empiric therapy includes meropenem for severe infection.", "page": 4},
    {"text": "Other text without the drug.", "page": 4},
    {"text": "Piperacillin-tazobactam is an option.", "page": 5},
]


def test_precision_recall_and_rank():
    relevance = [True, False, True]
    assert evaluation.precision_at_k(relevance, 3) == 2 / 3
    assert evaluation.recall_at_k(relevance, 2, 3) == 1.0
    assert evaluation.reciprocal_rank(relevance) == 1.0
    assert evaluation.reciprocal_rank([False, True]) == 0.5
    assert round(evaluation.ndcg_at_k(relevance, 2, 3), 4) == round(
        (1 + 1 / 2) / (1 + 1 / 1.584962500721156), 4
    )


def test_phrase_case_scores_partial_recall():
    scored = evaluation.score_case(CASE, CHUNKS, k=3)
    assert scored["relevantRetrieved"] == 2
    assert scored["recall"] == round(2 / 3, 4)
    assert scored["precision"] == round(2 / 3, 4)
    assert scored["matchedPhrases"] == ["meropenem", "piperacillin tazobactam"]
    assert scored["missingPhrases"] == ["carbapenem"]


def test_chunk_id_case_uses_id_recall():
    case = {"id": "c2", "query": "q", "expectedChunkIds": ["a", "b"]}
    chunks = [{"chunk_id": "b"}, {"chunk_id": "z"}]
    scored = evaluation.score_case(case, chunks, k=2)
    assert scored["relevantRetrieved"] == 1
    assert scored["recall"] == 0.5
    assert scored["ndcg"] < 1.0


def test_page_fallback_marks_relevance():
    case = {"id": "c3", "query": "q", "expectedPages": [4], "documentId": "doc"}
    chunks = [{"text": "nothing", "page": 4, "documentId": "doc"}]
    assert evaluation.is_relevant(chunks[0], case) is True
    assert evaluation.is_relevant({"text": "x", "page": 9}, case) is False


class FakeRetriever:
    def __init__(self, chunks):
        self._chunks = chunks

    async def retrieve(self, query):
        return {"chunks": self._chunks}


def test_evaluate_retrieval_aggregates_and_survives_errors():
    class Flaky(FakeRetriever):
        async def retrieve(self, query):
            if "boom" in query:
                raise RuntimeError("retrieval exploded")
            return await super().retrieve(query)

    cases = [
        {"id": "ok", "query": "empiric therapy", "expectedPhrases": ["meropenem"]},
        {"id": "bad", "query": "boom", "expectedPhrases": ["meropenem"]},
    ]
    report = __import__("asyncio").run(
        evaluation.evaluate_retrieval(Flaky(CHUNKS), cases, k=3)
    )
    assert report["cases"] == 2
    assert report["scoredCases"] == 1
    assert report["failedCases"] == 1
    assert report["metrics"]["recall"] == 1.0
    assert report["metrics"]["hitRate"] == 1.0
    assert report["results"][1]["error"].startswith("retrieval exploded")