import asyncio

from app.rag import case_snapshot as CS
from app.rag import pipeline

CHUNK = (
    "In adults with cryptococcal meningitis, liposomal amphotericin B plus "
    "flucytosine is recommended for induction."
)
ANSWER = (
    "SOURCE: S1\n"
    "RECOMMENDATION: Liposomal amphotericin B plus flucytosine is recommended for induction.\n"
    "QUOTE: liposomal amphotericin B plus flucytosine is recommended for induction"
)


class CasePlanBackend:
    async def generate(self, prompt: str, max_new_tokens: int = 400) -> str:
        if "clinical practice guidelines" in prompt:
            return (
                '{"problems":[{"title":"Cryptococcal meningitis treatment",'
                '"queries":["cryptococcal meningitis induction antifungal therapy",'
                '"cryptococcal meningitis intracranial pressure monitoring"],'
                '"facets":[{"name":"induction","query":"cryptococcal meningitis induction antifungal therapy","required":true},'
                '{"name":"monitoring","query":"cryptococcal meningitis intracranial pressure monitoring","required":true}],'
                '"maxItems":4}]}'
            )
        return ""


def test_deterministic_snapshot_extracts_core_case_data():
    text = (
        "A 29-year-old woman with HIV and a CD4 count of 48 cells/mm3 presents with "
        "severe headache, photophobia and neck stiffness. BP 118/76, HR 102, temp 38.4 C. "
        "She takes fluconazole 200 mg daily."
    )
    snapshot = CS.deterministic_snapshot(text)
    assert snapshot.source == "deterministic"
    assert len(snapshot.patients) == 1
    patient = snapshot.patients[0]
    assert patient.age.value == 29
    assert patient.age.band == "adult"
    assert patient.sexAtBirth == "female"
    assert patient.labs.cd4 == 48
    assert patient.vitals.bloodPressure == "118/76"
    assert patient.vitals.heartRate == 102
    assert any(med.name == "fluconazole" for med in patient.medications)


def test_deterministic_snapshot_captures_available_resources():
    snapshot = CS.deterministic_snapshot(
        "Lumbar puncture equipment and rapid lateral flow assays are available in the hospital."
    )
    patient = snapshot.patients[0]
    assert "lumbar puncture" in patient.availableResources
    assert patient.careContext == "hospital"


def test_llm_snapshot_supports_multiple_patients():
    class SnapshotBackend:
        async def generate(self, prompt: str, max_new_tokens: int = 400) -> str:
            return (
                '{"patients":['
                '{"label":"Patient 1","age":{"value":29,"unit":"years"},"sexAtBirth":"F",'
                '"conditions":["cryptococcal meningitis"],"labs":{"cd4":48},"missing":["opening pressure"]},'
                '{"label":"Patient 2","age":{"value":54,"unit":"years"},"sexAtBirth":"M",'
                '"conditions":["tuberculosis"],"labs":{"cd4":80}}'
                '],"summary":"two patients"}'
            )

    snapshot = asyncio.run(CS.extract_case_snapshot("two patients", SnapshotBackend()))
    assert snapshot.source == "llm"
    assert len(snapshot.patients) == 2
    assert snapshot.patients[0].age.band == "adult"
    assert snapshot.patients[0].sexAtBirth == "female"
    assert snapshot.patients[1].conditions == ["tuberculosis"]


def test_case_plan_keeps_llm_problems_when_an_explicit_question_exists():
    text = (
        "A 29-year-old woman with HIV and a CD4 count of 48 cells/mm3 presents with "
        "severe headache, photophobia, neck stiffness and an isolated unilateral sixth "
        "cranial nerve palsy. Rapid lateral flow assays and lumbar puncture are available.\n\n"
        "What is the most appropriate immediate action?"
    )
    snapshot = CS.CaseSnapshot.model_validate(
        {
            "patients": [
                {
                    "label": "Patient 1",
                    "age": {"value": 29, "unit": "years", "band": "adult"},
                    "sexAtBirth": "female",
                    "conditions": ["HIV", "cryptococcal meningitis"],
                    "redFlags": ["neck stiffness", "sixth cranial nerve palsy"],
                    "labs": {"cd4": 48},
                }
            ]
        }
    )

    async def run():
        return await pipeline.make_plan(
            text, [], snapshot, CasePlanBackend(), 8, max_queries=6
        )

    plan, source, debug = asyncio.run(run())
    titles = [problem["title"] for problem in plan]
    assert any("cryptococcal meningitis" in title.lower() for title in titles)
    assert any("most appropriate immediate action" in title.lower() for title in titles)
    llm_problem = next(
        problem
        for problem in plan
        if "cryptococcal meningitis" in problem["title"].lower()
    )
    assert len(llm_problem["queries"]) >= 2
    assert all(len(query) > 10 for query in llm_problem["queries"])
    assert "question" in source
    assert debug["llm_count"] == 1


def test_plan_merges_duplicate_suspected_titles():
    explicit = [
        {
            "title": "suspected cryptococcal meningitis: What is the most appropriate immediate action?",
            "queries": ["cryptococcal meningitis immediate action"],
            "facets": [],
        }
    ]
    llm = [
        {
            "title": "Suspected cryptococcal meningitis",
            "queries": ["cryptococcal meningitis induction antifungal therapy"],
            "facets": [],
        }
    ]
    merged = pipeline._merge_plan(explicit, llm, [], 8)
    assert len(merged) == 1
    assert len(merged[0]["queries"]) == 2


def test_conditional_recommendation_is_rejected_when_resource_available():
    snapshot = CS.CaseSnapshot.model_validate(
        {
            "patients": [
                {
                    "label": "Patient 1",
                    "availableResources": ["lumbar puncture"],
                }
            ]
        }
    )
    item = {
        "recommendation": (
            "If immediate lumbar puncture is unavailable or contraindicated, "
            "rapid cryptococcal antigen testing is preferred."
        ),
        "quote": "If immediate lumbar puncture is unavailable",
    }
    issue = pipeline._conditional_applicability(item, snapshot)
    assert issue
    assert "lumbar puncture" in issue


def test_retrieval_marks_missing_required_facets():
    class FacetBackend:
        async def retrieve(self, query: str):
            if "induction" in query:
                return {
                    "context": CHUNK,
                    "chunks": [
                        {
                            "chunk_id": "c1",
                            "document_id": "d1",
                            "workspace_id": "w1",
                            "society": "WHO",
                            "year": "2026",
                            "status": "final",
                            "index_status": "indexed",
                            "section": "Induction",
                            "page": "44",
                            "text": CHUNK,
                            "rerank_score": 0.95,
                        }
                    ],
                }
            return {"context": "NOT_FOUND", "chunks": []}

        async def retrieve_broad(self, query: str):
            return {"context": "NOT_FOUND", "chunks": []}

    problem = {
        "title": "Cryptococcal meningitis",
        "query": "cryptococcal meningitis induction",
        "queries": [
            "cryptococcal meningitis induction antifungal therapy",
            "cryptococcal meningitis intracranial pressure monitoring",
        ],
        "facets": [
            {
                "name": "induction",
                "query": "cryptococcal meningitis induction antifungal therapy",
                "required": True,
            },
            {
                "name": "monitoring",
                "query": "cryptococcal meningitis intracranial pressure monitoring",
                "required": True,
            },
        ],
        "max_items": 4,
    }
    ret = asyncio.run(pipeline.retrieve_problem(problem, FacetBackend(), 8, 0.3))
    assert ret["missingFacets"] == ["monitoring"]
    assert ret["sources"]
    assert next(iter(ret["sources"].values()))["chunkId"] == "c1"


def test_run_citations_are_global_and_reuse_shared_chunks():
    problems = [
        {
            "title": "Problem A",
            "sources": [
                {
                    "id": "S1",
                    "chunkId": "c1",
                    "documentId": "d1",
                    "label": "WHO 2026 (FINAL)",
                    "section": "Induction",
                    "page": "44",
                    "text": CHUNK,
                },
                {
                    "id": "S2",
                    "chunkId": "c2",
                    "documentId": "d1",
                    "label": "WHO 2026 (FINAL)",
                    "section": "Monitoring",
                    "page": "45",
                    "text": "Monitor opening pressure.",
                },
            ],
            "items": [{"recommendation": "Induction", "quote": CHUNK, "citation": {"id": "S1", "chunkId": "c1"}}],
            "unverified": [],
        },
        {
            "title": "Problem B",
            "sources": [
                {
                    "id": "S1",
                    "chunkId": "c1",
                    "documentId": "d1",
                    "label": "WHO 2026 (FINAL)",
                    "section": "Induction",
                    "page": "44",
                    "text": CHUNK,
                }
            ],
            "items": [{"recommendation": "Induction again", "quote": CHUNK, "citation": {"id": "S1", "chunkId": "c1"}}],
            "unverified": [],
        },
    ]
    citations = pipeline.assign_run_citations(problems)
    assert [citation["id"] for citation in citations] == ["C1", "C2"]
    assert problems[0]["sources"][0]["id"] == "C1"
    assert problems[1]["sources"][0]["id"] == "C1"
    assert problems[0]["items"][0]["citation"]["id"] == "C1"
    assert problems[1]["items"][0]["citation"]["id"] == "C1"
    assert problems[0]["sources"][1]["id"] == "C2"


def test_answer_taxonomy_distinguishes_retrieval_gap_from_verified_absence():
    problems = [
        {
            "title": "Cryptococcal meningitis",
            "status": "no_evidence",
            "notCoveredReason": "no_evidence",
            "missingFacets": ["induction"],
            "items": [],
            "sources": [],
        },
        {
            "title": "TB meningitis",
            "status": "unverified",
            "notCoveredReason": "no_verified_quote",
            "missingFacets": [],
            "items": [],
            "sources": [{"text": "Some passage"}],
        },
    ]
    answer = pipeline._deterministic_answer(problems, None, case_mode=True)["answer"]
    joined = " ".join(answer["uncertainty"]).lower()
    assert "retrieval gap" in joined
    assert "none contained a verifiable recommendation" in joined
    assert answer["bottomLine"]
    assert answer["source"] == "deterministic"
