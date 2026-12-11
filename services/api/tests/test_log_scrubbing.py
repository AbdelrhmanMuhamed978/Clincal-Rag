from app.core.logging import scrub_phi


def test_scrub_phi_removes_identifiers_from_every_string_field():
    event = {
        "event": "run_created",
        "question": "MRN-448291 seen by jane.doe@example.org",
        "answer": "Call +1 (555) 010-9999, SSN 123-45-6789",
        "attempt": 2,
    }
    out = scrub_phi(None, None, event)
    assert "MRN-448291" not in out["question"]
    assert "jane.doe@example.org" not in out["question"]
    assert "555" not in out["answer"]
    assert "123-45-6789" not in out["answer"]
    assert out["attempt"] == 2
    assert out["event"] == "run_created"


def test_scrub_phi_keeps_clinical_text_intact():
    event = {"event": "verifier", "quote": "ceftriaxone 2 g IV every 24 hours"}
    out = scrub_phi(None, None, event)
    assert out["quote"] == "ceftriaxone 2 g IV every 24 hours"
