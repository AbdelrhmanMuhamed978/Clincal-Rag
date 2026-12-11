import asyncio, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
import pipeline as P, facts as F

CASE = ("a 86 years old female patient admitted to the ER, hypotensive blood pressure 80/50, feverish 38.5 degree, dyspnea, cough, "
        "desaturated on room air ER vitals: temperature: 38.5, blood pressure: 80/50, spo2: 85 %, HR: 110, RR: 30 "
        "past medication history: on concor 2.5 mg, Targ 80, aspirin 75 mg once daily, plavix 75 mg once daily "
        "CT chest: consolidation right lower lobe pneumonia. labs: Hb: 9.5, TLC: 22,000, platelet: 25,000, srcr: 2.5, k: 3, mg: 1.6, albumin: 2.5")


class Fake:
    def __init__(self, chunks, answer="NOT_FOUND"): self.chunks, self.answer, self.prompts = chunks, answer, []
    async def retrieve(self, q): return {"context": "x", "chunks": self.chunks}
    async def generate(self, prompt, n=400):
        self.prompts.append(prompt); return self.answer


def chunk(text, score=0.9, status="final", society="SCCM", year="2026"):
    return {"chunk_id": text[:10], "society": society, "year": year, "status": status, "section": "S", "page": "1", "text": text, "rerank_score": score}


def run(c): return asyncio.run(c)


def test_smalltalk():
    assert P.is_smalltalk("hello r u here ?")
    assert P.is_smalltalk("hi")
    assert not P.is_smalltalk("hi, what vasopressor in septic shock")


def test_draft_penalised():
    srcs = [{"text": "a draft", "score": 0.80, "draft": True, "label": "", "section": "", "page": "", "strength": ""},
            {"text": "a final", "score": 0.72, "draft": False, "label": "", "section": "", "page": "", "strength": ""}]
    assert P.number_sources(srcs)["S1"]["text"] == "a final"


def test_plan_is_multi_aspect_and_covers_case():
    fx = F.analyze_facts(CASE)
    plan, _ = run(P.make_plan(CASE, fx["flags"], Fake([], "{}"), 8))
    titles = [p["title"] for p in plan]
    assert "Septic shock and hypotension" in titles


def test_good_item_verified_end_to_end():
    text = "In adults with septic shock, we recommend using norepinephrine as the first-line agent over dopamine."
    ans = "SOURCE: S1\nRECOMMENDATION: Norepinephrine is recommended as first-line agent in adults with septic shock.\nQUOTE: we recommend using norepinephrine as the first-line agent"
    out = run(P.analyze("vasopressor in septic shock", Fake([chunk(text)], ans), run))
    assert len(out["problems"][0]["items"]) == 1
