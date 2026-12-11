from app.rag import semantic_gate


def problem(items, **extra):
    return {
        "title": "Problem",
        "items": items,
        "unverified": [],
        "status": "ok",
        "missingFacets": [],
        "diagnostic": False,
    } | extra


def item(name):
    return {"recommendation": name, "quote": name}


def test_rejection_removes_a_verified_item():
    problems = [problem([item("Use norepinephrine.")])]
    removed = semantic_gate.apply_decisions(
        problems,
        [{"id": "P0-I0", "entails": False, "reason": "dose not stated in quote"}],
    )
    assert [entry["id"] for entry in removed] == ["P0-I0"]
    assert problems[0]["items"] == []
    assert problems[0]["status"] == "unverified"
    assert problems[0]["notCoveredReason"] == "no_verified_quote"
    assert problems[0]["unverified"][0]["semanticRejected"] is True
    assert problems[0]["unverified"][0]["issues"] == [
        "semantic gate: dose not stated in quote"
    ]


def test_confirmation_never_changes_the_deterministic_result():
    problems = [problem([item("Use norepinephrine.")])]
    removed = semantic_gate.apply_decisions(
        problems, [{"id": "P0-I0", "entails": True, "reason": "supported"}]
    )
    assert removed == []
    assert len(problems[0]["items"]) == 1
    assert problems[0]["status"] == "ok"


def test_gate_cannot_admit_an_item_the_verifier_rejected():
    problems = [
        problem(
            [],
            status="unverified",
            notCoveredReason="no_verified_quote",
            unverified=[item("Give 20 mL/kg.") | {"issues": ["number(s) not in source: 20"]}],
        )
    ]
    removed = semantic_gate.apply_decisions(
        problems, [{"id": "P0-I0", "entails": True, "reason": "looks fine"}]
    )
    assert removed == []
    assert problems[0]["items"] == []
    assert problems[0]["status"] == "unverified"


def test_unknown_ids_and_malformed_decisions_are_ignored():
    problems = [problem([item("Use norepinephrine.")])]
    removed = semantic_gate.apply_decisions(
        problems,
        [
            {"id": "P9-I9", "entails": False, "reason": "unknown"},
            {"id": "P0-I0", "entails": "false", "reason": "not a boolean"},
            None,
            "junk",
        ],
    )
    assert removed == []
    assert len(problems[0]["items"]) == 1


def test_partial_status_is_recomputed_when_one_item_remains():
    problems = [
        problem(
            [item("Use norepinephrine."), item("Give 30 mL/kg.")],
            missingFacets=["corticosteroids"],
        )
    ]
    semantic_gate.apply_decisions(
        problems, [{"id": "P0-I0", "entails": False, "reason": "not entailed"}]
    )
    assert problems[0]["status"] == "partial"
    assert problems[0]["notCoveredReason"] == "partial_evidence"
