from app.rag import phi


def test_redacts_structured_identifiers():
    text = (
        "Patient ID: MRN-448291 was seen by jane.doe@example.org or +1 (555) 010-9999. "
        "SSN 123-45-6789. Record at https://records.example.org/abc. "
        "Vitals: BP 120/80, HR 88, temp 38.2 C."
    )
    redacted, counts = phi.redact(text)
    assert "jane.doe@example.org" not in redacted
    assert "555" not in redacted
    assert "123-45-6789" not in redacted
    assert "https://records.example.org/abc" not in redacted
    assert "MRN-448291" not in redacted
    assert "[MRN]" in redacted
    assert counts["EMAIL"] == 1
    assert counts["PHONE"] == 1
    assert counts["SSN"] == 1
    assert counts["URL"] == 1
    assert counts["MRN"] == 1
    assert "BP 120/80" in redacted
    assert "temp 38.2 C" in redacted


def test_redacts_standalone_mrn_with_hyphen():
    redacted, counts = phi.redact("MRN-448291 was admitted overnight.")
    assert redacted.startswith("[MRN] was admitted")
    assert counts == {"MRN": 1}


def test_leaves_plain_case_text_unchanged():
    text = "86-year-old woman with hypotension and fever, started on ceftriaxone 2 g IV."
    redacted, counts = phi.redact(text)
    assert redacted == text
    assert counts == {}
