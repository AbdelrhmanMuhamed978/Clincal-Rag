"""Adversarial verifier evaluation set.

Every case is a real-looking recommendation/quote pair. Accept cases must pass
the deterministic verifier untouched; reject cases must be caught by it.
Precision and recall are measured over the whole set.
"""
from app.rag import pipeline

CASES = [
    {
        "name": "paraphrase is accepted",
        "expect": "accept",
        "text": "In adults with septic shock, we recommend using norepinephrine as the first-line agent.",
        "strength": "strong",
        "rec": "Norepinephrine is recommended as the first-line agent in adults with septic shock.",
        "quote": "we recommend using norepinephrine as the first-line agent",
    },
    {
        "name": "mass unit conversion is accepted",
        "expect": "accept",
        "text": "Ceftriaxone 1000 mg intravenously once daily is recommended for severe pneumonia.",
        "strength": "strong",
        "rec": "Ceftriaxone 1 g intravenously once daily is recommended for severe pneumonia.",
        "quote": "Ceftriaxone 1000 mg intravenously once daily is recommended for severe pneumonia",
    },
    {
        "name": "dash variants inside compounds are accepted",
        "expect": "accept",
        "text": "We recommend non\u2013steroidal anti-inflammatory drugs for pain control in adults.",
        "strength": "weak",
        "rec": "Use non-steroidal anti-inflammatory drugs for pain control.",
        "quote": "recommend non-steroidal anti-inflammatory drugs for pain control",
    },
    {
        "name": "volume unit conversion is accepted",
        "expect": "accept",
        "text": "Administer 0.5 L of crystalloid bolus.",
        "strength": "strong",
        "rec": "Administer 500 mL of crystalloid bolus.",
        "quote": "Administer 0.5 L of crystalloid bolus",
    },
    {
        "name": "count unit conversion is accepted",
        "expect": "accept",
        "text": "Platelet count is 150 ×10⁹/L after chemotherapy.",
        "strength": "strong",
        "rec": "Platelet count is 150,000/µL after chemotherapy.",
        "quote": "Platelet count is 150 ×10⁹/L after chemotherapy",
    },
    {
        "name": "multi-fact stitching inside one source is accepted",
        "expect": "accept",
        "text": "In septic shock, give 30 mL/kg crystalloid and start norepinephrine at 0.1 µg/kg/min if hypotension persists.",
        "strength": "strong",
        "rec": "Give 30 mL/kg crystalloid and start norepinephrine at 0.1 µg/kg/min if hypotension persists.",
        "quote": "give 30 mL/kg crystalloid and start norepinephrine at 0.1 µg/kg/min if hypotension persists",
    },
    {
        "name": "preserved negation is accepted",
        "expect": "accept",
        "text": "We suggest against routine platelet transfusion in stable patients.",
        "strength": "weak",
        "rec": "Routine platelet transfusion is not recommended in stable patients.",
        "quote": "suggest against routine platelet transfusion in stable patients",
    },
    {
        "name": "preserved condition is accepted",
        "expect": "accept",
        "text": "We suggest fluconazole as an alternative only if amphotericin is contraindicated.",
        "strength": "weak",
        "rec": "Fluconazole is suggested as an alternative only if amphotericin is contraindicated.",
        "quote": "fluconazole as an alternative only if amphotericin is contraindicated",
    },
    {
        "name": "mass is never silently read as volume",
        "expect": "reject",
        "text": "Give 10 mL of the solution.",
        "strength": "strong",
        "rec": "Give 10 mg of the solution.",
        "quote": "Give 10 mL of the solution",
    },
    {
        "name": "charge is never silently read as amount",
        "expect": "reject",
        "text": "Potassium was 4.0 mEq/L.",
        "strength": "strong",
        "rec": "Potassium was 4.0 mmol/L.",
        "quote": "Potassium was 4.0 mEq/L",
    },
    {
        "name": "grams are never silently read as millilitres",
        "expect": "reject",
        "text": "Give 1 mL.",
        "strength": "strong",
        "rec": "Give 1 g.",
        "quote": "Give 1 mL",
    },
    {
        "name": "dose splitting is rejected",
        "expect": "reject",
        "text": "Give 500 mg twice daily.",
        "strength": "strong",
        "rec": "Give 1 g once daily.",
        "quote": "Give 500 mg twice daily",
    },
    {
        "name": "number stitched from an uncited source is rejected",
        "expect": "reject",
        "text": "In septic shock, start vasopressors if hypotension persists after fluids.",
        "strength": "strong",
        "rec": "Start norepinephrine at 0.05 µg/kg/min if hypotension persists after fluids.",
        "quote": "start vasopressors if hypotension persists after fluids",
    },
    {
        "name": "strength escalation is rejected",
        "expect": "reject",
        "text": "We suggest considering aspirin continuation after bleeding risk review.",
        "strength": "weak",
        "rec": "Aspirin must be continued in all patients.",
        "quote": "We suggest considering aspirin continuation after bleeding risk review",
    },
    {
        "name": "dropped condition is rejected",
        "expect": "reject",
        "text": "Fluconazole is recommended as an alternative only if amphotericin is contraindicated.",
        "strength": "strong",
        "rec": "Fluconazole is recommended as an alternative.",
        "quote": "Fluconazole is recommended as an alternative only if amphotericin is contraindicated",
    },
    {
        "name": "negated population cannot be widened",
        "expect": "reject",
        "text": "Drug X may be used in non-pregnant adults.",
        "strength": "weak",
        "rec": "Use drug X in pregnancy.",
        "quote": "may be used in non-pregnant adults",
    },
    {
        "name": "pediatric restriction cannot be dropped",
        "expect": "reject",
        "text": "In children, reduce the dose by half.",
        "strength": "strong",
        "rec": "In adults, reduce the dose by half.",
        "quote": "In children, reduce the dose by half",
    },
    {
        "name": "real quote with a different intervention is rejected",
        "expect": "reject",
        "text": "We recommend norepinephrine as the first-line vasopressor.",
        "strength": "strong",
        "rec": "Perform immediate pericardiocentesis.",
        "quote": "we recommend norepinephrine as the first-line vasopressor",
    },
]


def _issues(case):
    source = {"S1": {"id": "S1", "text": case["text"], "strength": case["strength"]}}
    item = {"tag": "S1", "rec": case["rec"], "quote": case["quote"]}
    return pipeline.verify_item(item, source)


def test_every_case_matches_its_expected_decision():
    failures = []
    for case in CASES:
        issues = _issues(case)
        rejected = bool(issues)
        expected = case["expect"] == "reject"
        if rejected is not expected:
            failures.append(f"{case['name']}: {issues or 'no issues'}")
    assert not failures, "\n".join(failures)


def test_precision_and_recall_are_perfect_on_the_set():
    true_positives = false_positives = false_negatives = 0
    for case in CASES:
        rejected = bool(_issues(case))
        expected = case["expect"] == "reject"
        if rejected and expected:
            true_positives += 1
        elif rejected and not expected:
            false_positives += 1
        elif expected and not rejected:
            false_negatives += 1
    precision = true_positives / (true_positives + false_positives or 1)
    recall = true_positives / (true_positives + false_negatives or 1)
    assert precision == 1.0
    assert recall == 1.0
