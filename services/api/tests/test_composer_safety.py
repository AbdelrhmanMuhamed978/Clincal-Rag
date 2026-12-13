"""Composer prose must be checked against the verified evidence used to write it."""
from __future__ import annotations

import asyncio
import json
import re

from app.rag import pipeline

NOREPINEPHRINE = (
    "In adults with septic shock, start norepinephrine as the first-line "
    "vasopressor."
)
CEFTRIAXONE = "Give ceftriaxone 2 g orally once daily for 7 days."


def problem(recommendation: str = NOREPINEPHRINE) -> list[dict]:
    return [
        {
            "title": "Septic shock",
            "status": "ok",
            "missingFacets": [],
            "items": [
                {
                    "recommendation": recommendation,
                    "quote": recommendation,
                    "citation": {
                        "id": "C1",
                        "label": "SCCM 2026",
                        "section": "Shock",
                        "page": "3",
                        "documentType": "guideline",
                    },
                }
            ],
            "unverified": [],
        }
    ]


class ComposerBackend:
    def __init__(self, data: dict) -> None:
        self.data = data
        self.last_generation_meta: dict = {}

    async def generate(self, prompt: str, max_new_tokens: int = 400) -> str:
        return json.dumps(self.data)

    async def generate_low_reasoning(
        self, prompt: str, max_new_tokens: int = 400
    ) -> str:
        return await self.generate(prompt, max_new_tokens)


def compose(data: dict, *, recommendation: str = NOREPINEPHRINE) -> dict:
    async def run() -> dict:
        return await pipeline.compose_answer(
            problem(recommendation),
            None,
            ComposerBackend(data),
        )

    return asyncio.run(run())


def checks_by_name(result: dict) -> dict[str, dict]:
    answer = result["answer"]
    assert answer["checks"], "answer checks must never be empty"
    assert all(isinstance(check, dict) for check in answer["checks"])
    return {check["name"]: check for check in answer["checks"]}


def prose(answer: dict) -> str:
    """Clinical prose only; check diagnostics may name the rejected atom."""
    parts = [
        str(answer.get("bottomLine") or ""),
        str(answer.get("patientApplication") or ""),
        *[str(value) for value in answer.get("uncertainty") or []],
        *[str(value) for value in answer.get("missingData") or []],
        *[str(value) for value in answer.get("nextSteps") or []],
    ]
    for item in answer.get("rationale") or []:
        parts.append(str(item.get("text") if isinstance(item, dict) else item))
    for medication in answer.get("medications") or []:
        if isinstance(medication, dict):
            parts.extend(
                str(value) for value in medication.values() if isinstance(value, str)
            )
    return " ".join(parts).lower()


def test_wrong_drug_is_removed_and_the_answer_is_degraded():
    result = compose(
        {
            "bottomLine": "Start epinephrine immediately for septic shock [C1].",
            "patientApplication": "Give epinephrine now.",
            "rationale": [
                {"text": "Epinephrine is the first-line vasopressor.", "citations": ["C1"]}
            ],
            "nextSteps": ["Review the response [C1]."],
        }
    )

    answer = result["answer"]
    text = prose(answer)
    assert not re.search(r"\bepinephrine\b", text)
    assert "norepinephrine" in answer["bottomLine"].lower()
    assert answer["source"] != "llm"
    assert answer["degraded"] is True
    assert result["degraded"] is True
    assert "deterministic" in result["degradedWarning"].lower()
    checks = checks_by_name(result)
    assert checks["composer-drugs"]["status"] == "fail"


def test_unsupported_route_and_frequency_are_dropped():
    result = compose(
        {
            "bottomLine": "Give ceftriaxone IV twice daily [C1].",
            "patientApplication": "Use the IV route [C1].",
            "rationale": [
                {"text": "Ceftriaxone twice daily is effective.", "citations": ["C1"]}
            ],
            "nextSteps": ["Give the next dose [C1]."],
        },
        recommendation=CEFTRIAXONE,
    )

    answer = result["answer"]
    text = prose(answer)
    assert " iv" not in text and "intravenous" not in text
    assert "twice daily" not in text and "bid" not in text
    assert "orally once daily for 7 days" in answer["bottomLine"].lower()
    assert answer["degraded"] is True
    checks = checks_by_name(result)
    assert checks["composer-routes"]["status"] == "fail"
    assert checks["composer-frequencies"]["status"] == "fail"


def test_unsupported_threshold_is_dropped():
    result = compose(
        {
            "bottomLine": "Start vasopressors when MAP is below 50 mmHg [C1].",
            "patientApplication": "",
            "rationale": [
                {"text": "A MAP below 50 mmHg is the trigger.", "citations": ["C1"]}
            ],
            "nextSteps": ["Recheck the MAP [C1]."],
        },
        recommendation="Start vasopressors when MAP is below 65 mmHg.",
    )

    answer = result["answer"]
    assert "50" not in answer["bottomLine"]
    assert "65" in answer["bottomLine"]
    assert answer["degraded"] is True
    checks = checks_by_name(result)
    assert checks["composer-thresholds"]["status"] == "fail"
    assert checks["composer-quantities"]["status"] == "fail"


def test_unsupported_unit_is_dropped():
    result = compose(
        {
            "bottomLine": "Give ceftriaxone 2 mg once daily [C1].",
            "patientApplication": "Use the standard dose [C1].",
            "rationale": [{"text": "Ceftriaxone is effective.", "citations": ["C1"]}],
            "nextSteps": ["Review the response [C1]."],
        },
        recommendation=CEFTRIAXONE,
    )

    answer = result["answer"]
    assert "2 mg" not in prose(answer)
    assert "2 g" in answer["bottomLine"].lower()
    assert answer["degraded"] is True
    checks = checks_by_name(result)
    assert checks["composer-quantities"]["status"] == "fail"


def test_unsupported_duration_is_dropped():
    result = compose(
        {
            "bottomLine": "Give ceftriaxone for 14 days [C1].",
            "patientApplication": "Complete the full course [C1].",
            "rationale": [{"text": "Ceftriaxone is effective.", "citations": ["C1"]}],
            "nextSteps": ["Review the response [C1]."],
        },
        recommendation=CEFTRIAXONE,
    )

    answer = result["answer"]
    assert "14 days" not in prose(answer)
    assert "for 7 days" in answer["bottomLine"].lower()
    assert answer["degraded"] is True
    checks = checks_by_name(result)
    assert checks["composer-durations"]["status"] == "fail"
    assert checks["composer-quantities"]["status"] == "fail"


def test_empty_key_section_uses_a_deterministic_summary():
    result = compose(
        {
            "bottomLine": "Start norepinephrine [C1].",
            "patientApplication": "",
            "rationale": [{"text": "Norepinephrine is first-line.", "citations": ["C1"]}],
            "nextSteps": ["Review the response [C1]."],
        }
    )

    answer = result["answer"]
    assert answer["patientApplication"]
    assert answer["source"] != "llm"
    assert answer["degraded"] is True
    assert result["degraded"] is True
    assert result["summary_source"] == "deterministic"
    assert checks_by_name(result)


def test_supported_composer_answer_records_passing_checks():
    result = compose(
        {
            "bottomLine": "Start norepinephrine as the first-line vasopressor [C1].",
            "patientApplication": "Use norepinephrine for this patient [C1].",
            "rationale": [
                {"text": "Norepinephrine is the first-line vasopressor.", "citations": ["C1"]}
            ],
            "nextSteps": ["Review the blood pressure response [C1]."],
        }
    )

    answer = result["answer"]
    assert answer["source"] == "llm"
    assert answer.get("degraded") is not True
    checks = checks_by_name(result)
    for name in (
        "verified-evidence",
        "composer-drugs",
        "composer-quantities",
        "composer-thresholds",
        "composer-routes",
        "composer-frequencies",
        "composer-durations",
        "answer-consistency",
    ):
        assert checks[name]["status"] in {"pass", "skipped"}
