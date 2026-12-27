from app.core.config import Settings
from app.rag import case_snapshot as CS
from app.rag import labs, model_registry
from app.rag.case_snapshot import CaseSnapshot, PatientSnapshot


def test_lab_interpreter_flags_hypokalaemia_and_drug_link():
    snapshot = CaseSnapshot(
        patients=[
            PatientSnapshot(
                label="Patient 1",
                medications=[{"name": "amphotericin B"}],
                labs={"potassium": 2.8, "magnesium": 1.2, "creatinine": 2.1},
            )
        ]
    )
    results = labs.interpret_labs(snapshot)
    potassium = next(item for item in results if item.test == "potassium")
    assert potassium.flag == "low"
    assert potassium.critical is False
    assert "arrhythmia" in potassium.interpretation.lower()
    assert any("amphotericin" in link.lower() for link in potassium.drugLinks)
    magnesium = next(item for item in results if item.test == "magnesium")
    assert magnesium.flag == "low"
    assert magnesium.drugLinks


def test_lab_interpreter_handles_phosphate_and_corrected_calcium():
    snapshot = CaseSnapshot(
        patients=[
            PatientSnapshot(
                label="Patient 1",
                labs={
                    "phosphate": 6.8,
                    "calcium": 7.8,
                    "albumin": 2.5,
                    "sodium": 140,
                    "chloride": 100,
                    "bicarbonate": 18,
                },
            )
        ]
    )
    results = {item.test: item for item in labs.interpret_labs(snapshot)}
    assert results["phosphate"].flag == "high"
    assert "tumour lysis" in results["phosphate"].interpretation.lower()
    assert results["corrected_calcium"].value == 9.0
    assert results["anion_gap"].value == 22.0


def test_lab_normalization_handles_platelets_and_hemoglobin_units():
    from app.rag.case_snapshot import LabValues

    labs = CS.normalize_labs(
        LabValues(platelets=85000, wbc=12000, hemoglobin=95, creatinine=180)
    )
    assert labs.platelets == 85
    assert labs.wbc == 12
    assert abs(labs.hemoglobin - 9.5) < 0.001
    assert abs(labs.creatinine - 2.04) < 0.1


def test_speed_profiles_and_reasoning_fallback():
    quick = model_registry.speed_profile("quick")
    thinker = model_registry.speed_profile("thinker")
    assert quick.maxChunks < thinker.maxChunks
    assert quick.composeAnswer is False
    profile = model_registry.ModelProfile(
        id="discovered-model",
        name="Discovered Model",
        reasoningEfforts=["low", "high", "max"],
    )
    reasoning = model_registry.normalize_reasoning(profile, None, quick)
    assert reasoning == "low"


def test_provider_model_metadata_is_used():
    item = {
        "id": "demo-model",
        "type": "chat",
        "name": "Demo Model",
        "capabilities": {
            "tools": {"supported": True},
            "reasoning": {"supported": True, "effort": ["low", "high"]},
            "structured_output": True,
        },
        "limit": {"context": 200000, "output": 32000},
        "cost": {
            "text": {
                "input": {"price": 0.5, "cache": {"read": 0.05}},
                "output": {"price": 2.0},
            }
        },
    }
    profile = model_registry._parse_provider_model(item)
    assert profile is not None
    assert profile.contextWindow == 200000
    assert profile.maxOutput == 32000
    assert profile.reasoningEfforts == ["low", "high"]
    assert profile.inputCostPerM == 0.5
    assert profile.outputCostPerM == 2.0
    assert profile.cacheReadCostPerM == 0.05
    assert profile.supportsTools is True


def test_deterministic_medication_parser_keeps_real_drugs():
    from app.rag import pipeline

    verified = [
        {
            "recommendation": (
                "The preferred induction regimen is a single high dose (10 mg/kg) of "
                "liposomal amphotericin B with 14 days of flucytosine "
                "(100 mg/kg per day divided into four doses per day)."
            ),
            "quote": "x",
            "citation": "C1",
        }
    ]
    meds = pipeline._medications_from_verified(verified)
    assert any("amphotericin" in med["drug"].lower() for med in meds)
    assert any("flucytosine" in med["drug"].lower() for med in meds)
    assert all("given at" not in med["drug"].lower() for med in meds)


def test_assistant_tool_detection_requires_explicit_chunk_action():
    from app.services import assistant

    chunk = "6b040e778639f6cf25890164"
    tool = assistant._detect_tool(f"Please archive chunk {chunk} after review.")
    assert tool is not None
    assert tool[0] == "archive"
    assert tool[1]["chunkId"] == chunk

