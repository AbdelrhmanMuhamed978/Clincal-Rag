"""DB-free tests for treatment-plan and dose-rule review routes (Phase 3)."""
from __future__ import annotations

import pytest

from app.api.v1 import treatment_plans as api
from app.core.errors import Conflict, NotFound
from app.models.schemas import DoseRuleReviewIn, TreatmentPlanIn, TreatmentPlanProblemIn
from app.rag import drug_knowledge
from tests.test_tenant_scoping import _Cursor, _FakeCollection, _FakeDB
from tests.test_treatment_plan import _db, _facts


@pytest.fixture(autouse=True)
def _clear_resolver_cache():
    drug_knowledge.reset_resolver_cache()
    yield
    drug_knowledge.reset_resolver_cache()


def _get_path(doc, key):
    current = doc
    for part in key.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _matches_dotted(doc, filt):
    for key, expected in filt.items():
        actual = _get_path(doc, key)
        if isinstance(expected, dict):
            if "$in" in expected:
                if actual not in expected["$in"]:
                    return False
            else:
                return False
        elif actual != expected:
            return False
    return True


class _RuleCollection(_FakeCollection):
    def _filtered(self, filt):
        return [doc for doc in self.docs if _matches_dotted(doc, filt)]

    def find(self, filt, *args, **kwargs):
        self.calls.append(("find", filt, args, kwargs))
        return _Cursor(self._filtered(filt))


def _drug_db_with_rule(**rule_overrides):
    db = _db(rules=[])
    rule = {
        "ruleId": "lxp:1:dosing-adult:0",
        "drugId": "drug:ceftriaxone",
        "canonicalName": "ceftriaxone",
        "indication": "community-acquired pneumonia",
        "population": {"ageGroup": "adult", "weightBased": False},
        "route": "intravenous",
        "dose": {"amount": 2, "unit": "g", "perKg": False},
        "frequency": "once daily",
        "duration": None,
        "maxDose": {"amount": "4", "unit": "g"},
        "renalBands": [],
        "source": {
            "source": "lexicomp",
            "sourceDocId": 1,
            "quote": (
                "Ceftriaxone 2 g intravenously once daily is recommended for "
                "community-acquired pneumonia. Maximum dose 4 g/day."
            ),
        },
        "review": {"status": "unreviewed", "reviewer": None, "reviewedAt": None},
    }
    rule.update(rule_overrides)
    db._collections["drug_dose_rules"] = _RuleCollection([rule])
    return db


async def _allow(*args, **kwargs):
    return None


def _plan_body():
    return TreatmentPlanIn(
        caseText="",
        facts=_facts(),
        problems=[
            TreatmentPlanProblemIn(
                title="Community-acquired pneumonia",
                guidelineItems=[
                    {
                        "recommendation": "Ceftriaxone 2 g intravenously once daily is recommended.",
                        "quote": "Ceftriaxone 2 g intravenously once daily is recommended.",
                        "citation": {"id": "C1", "label": "cap-guideline.pdf"},
                    }
                ],
            )
        ],
    )


@pytest.mark.asyncio
async def test_create_plan_stores_draft_and_audits(monkeypatch):
    drug_db = _drug_db_with_rule(
        review={"status": "pharmacist_approved", "reviewer": "pharm-1", "reviewedAt": None}
    )
    monkeypatch.setattr(api, "get_drug_db", lambda: drug_db)
    monkeypatch.setattr(api, "require_workspace_access", _allow)
    db = _FakeDB()
    user = {"_id": "user-1", "emailVerified": True}

    plan = await api.create_treatment_plan(
        workspace_id="ws-a", body=_plan_body(), user=user, db=db
    )

    assert plan["status"] == "draft_requires_review"
    assert plan["reviewRequired"] is True
    assert plan["verification"]["passed"] is True
    assert "_id" not in plan
    assert plan["problems"][0]["drugOptions"][0]["dose"]["amount"] == 2

    stored = db.treatment_plans.docs
    assert len(stored) == 1
    assert stored[0]["_id"] == plan["planId"]
    assert stored[0]["workspaceId"] == "ws-a"
    assert stored[0]["createdBy"] == "user-1"

    events = db.audit_events.docs
    assert len(events) == 1
    event = events[0]
    assert event["action"] == "treatment_plan.created"
    assert event["entity"] == "treatment_plan"
    assert event["entityId"] == plan["planId"]
    assert event["workspaceId"] == "ws-a"
    assert event["details"]["status"] == "draft_requires_review"
    assert event["details"]["verified"] is True


@pytest.mark.asyncio
async def test_create_plan_requires_editor_role(monkeypatch):
    captured = {}

    async def _require(db, workspace_id, user, **kwargs):
        captured.update(kwargs)
        return None

    drug_db = _drug_db_with_rule()
    monkeypatch.setattr(api, "get_drug_db", lambda: drug_db)
    monkeypatch.setattr(api, "require_workspace_access", _require)
    await api.create_treatment_plan(
        workspace_id="ws-a",
        body=_plan_body(),
        user={"_id": "user-1", "emailVerified": True},
        db=_FakeDB(),
    )
    assert captured["roles"] == {"owner", "editor"}


@pytest.mark.asyncio
async def test_plan_reads_are_workspace_scoped(monkeypatch):
    monkeypatch.setattr(api, "require_workspace_access", _allow)
    db = _FakeDB(
        treatment_plans=[
            {"_id": "plan:a", "planId": "plan:a", "workspaceId": "ws-a", "status": "draft_requires_review"},
            {"_id": "plan:b", "planId": "plan:b", "workspaceId": "ws-b", "status": "draft_requires_review"},
        ]
    )
    user = {"_id": "user-1", "emailVerified": True}

    plan = await api.get_treatment_plan(
        workspace_id="ws-a", plan_id="plan:a", user=user, db=db
    )
    assert plan["planId"] == "plan:a"

    with pytest.raises(NotFound):
        await api.get_treatment_plan(workspace_id="ws-a", plan_id="plan:b", user=user, db=db)

    listed = await api.list_treatment_plans(workspace_id="ws-a", limit=50, user=user, db=db)
    assert [item["planId"] for item in listed] == ["plan:a"]


@pytest.mark.asyncio
async def test_list_dose_rules_includes_verification_issues(monkeypatch):
    monkeypatch.setattr(api, "require_workspace_access", _allow)
    drug_db = _drug_db_with_rule()
    drug_db._collections["drug_dose_rules"].docs.append(
        {
            "ruleId": "lxp:1:dosing-adult:1",
            "drugId": "drug:ceftriaxone",
            "dose": {"amount": 9, "unit": "g"},
            "population": {"ageGroup": "adult"},
            "frequency": "once daily",
            "route": "intravenous",
            "renalBands": [],
            "source": {"quote": "Ceftriaxone 2 g intravenously once daily."},
            "review": {"status": "unreviewed"},
        }
    )
    monkeypatch.setattr(api, "get_drug_db", lambda: drug_db)

    result = await api.list_dose_rules(
        workspace_id="ws-a",
        drugId=None,
        status="unreviewed",
        limit=50,
        offset=0,
        user={"_id": "user-1", "emailVerified": True},
        db=_FakeDB(),
    )
    assert result["total"] == 2
    assert len(result["items"]) == 2
    bad = next(item for item in result["items"] if item["ruleId"] == "lxp:1:dosing-adult:1")
    assert "rule_number_mismatch" in {issue["code"] for issue in bad["verificationIssues"]}
    assert "_id" not in bad


@pytest.mark.asyncio
async def test_review_dose_rule_transitions_and_audits(monkeypatch):
    monkeypatch.setattr(api, "require_workspace_access", _allow)
    drug_db = _drug_db_with_rule()
    monkeypatch.setattr(api, "get_drug_db", lambda: drug_db)
    db = _FakeDB()
    user = {"_id": "pharm-1", "emailVerified": True}

    approved = await api.review_dose_rule(
        workspace_id="ws-a",
        rule_id="lxp:1:dosing-adult:0",
        body=DoseRuleReviewIn(decision="pharmacist_approved", note="checked against LXP"),
        user=user,
        db=db,
    )
    assert approved["review"]["status"] == "pharmacist_approved"
    assert approved["review"]["reviewer"] == "pharm-1"
    assert approved["review"]["reviewedAt"] is not None
    assert approved["review"]["note"] == "checked against LXP"
    assert approved["review"]["workspaceId"] == "ws-a"

    event = db.audit_events.docs[0]
    assert event["action"] == "drug_dose_rule.reviewed"
    assert event["entity"] == "drug_dose_rule"
    assert event["entityId"] == "lxp:1:dosing-adult:0"
    assert event["details"] == {
        "from": "unreviewed",
        "to": "pharmacist_approved",
        "workspaceId": "ws-a",
    }

    # A decided rule can never be silently re-reviewed.
    with pytest.raises(Conflict):
        await api.review_dose_rule(
            workspace_id="ws-a",
            rule_id="lxp:1:dosing-adult:0",
            body=DoseRuleReviewIn(decision="rejected"),
            user=user,
            db=db,
        )
    assert len(db.audit_events.docs) == 1


@pytest.mark.asyncio
async def test_review_dose_rule_rejects_and_404s(monkeypatch):
    monkeypatch.setattr(api, "require_workspace_access", _allow)
    drug_db = _drug_db_with_rule()
    monkeypatch.setattr(api, "get_drug_db", lambda: drug_db)
    db = _FakeDB()
    user = {"_id": "pharm-2", "emailVerified": True}

    rejected = await api.review_dose_rule(
        workspace_id="ws-a",
        rule_id="lxp:1:dosing-adult:0",
        body=DoseRuleReviewIn(decision="rejected", note="quote does not support the dose"),
        user=user,
        db=db,
    )
    assert rejected["review"]["status"] == "rejected"
    assert db.audit_events.docs[0]["details"]["to"] == "rejected"

    with pytest.raises(NotFound):
        await api.review_dose_rule(
            workspace_id="ws-a",
            rule_id="lxp:missing",
            body=DoseRuleReviewIn(decision="rejected"),
            user=user,
            db=db,
        )


@pytest.mark.asyncio
async def test_review_dose_rule_requires_editor_role(monkeypatch):
    captured = {}

    async def _require(db, workspace_id, user, **kwargs):
        captured.update(kwargs)
        return None

    monkeypatch.setattr(api, "get_drug_db", lambda: _drug_db_with_rule())
    monkeypatch.setattr(api, "require_workspace_access", _require)
    await api.review_dose_rule(
        workspace_id="ws-a",
        rule_id="lxp:1:dosing-adult:0",
        body=DoseRuleReviewIn(decision="pharmacist_approved"),
        user={"_id": "pharm-1", "emailVerified": True},
        db=_FakeDB(),
    )
    assert captured["roles"] == {"owner", "editor"}


@pytest.mark.asyncio
async def test_unverified_user_is_rejected_before_any_work(monkeypatch):
    from app.core.errors import Forbidden

    called = {}

    def _deny(user):
        called["user"] = user
        raise Forbidden("Verify your email address before performing this action")

    def _no_db():
        raise AssertionError("drug db must not be opened for an unverified user")

    monkeypatch.setattr(api, "ensure_verified", _deny)
    monkeypatch.setattr(api, "require_workspace_access", _allow)
    monkeypatch.setattr(api, "get_drug_db", _no_db)
    with pytest.raises(Forbidden):
        await api.create_treatment_plan(
            workspace_id="ws-a",
            body=_plan_body(),
            user={"_id": "user-1", "emailVerified": False},
            db=_FakeDB(),
        )
    assert called["user"]["_id"] == "user-1"


@pytest.mark.asyncio
async def test_viewer_role_cannot_review_dose_rule(monkeypatch):
    """Real require_workspace_access: a viewer gets 403 on the review endpoint."""
    from app.core.errors import Forbidden

    drug_db = _drug_db_with_rule()
    monkeypatch.setattr(api, "get_drug_db", lambda: drug_db)
    db = _FakeDB(
        workspaces=[{"_id": "ws-a", "name": "WS A"}],
        memberships=[{"workspaceId": "ws-a", "userId": "viewer-1", "role": "viewer"}],
    )
    with pytest.raises(Forbidden):
        await api.review_dose_rule(
            workspace_id="ws-a",
            rule_id="lxp:1:dosing-adult:0",
            body=DoseRuleReviewIn(decision="pharmacist_approved"),
            user={"_id": "viewer-1", "emailVerified": True},
            db=db,
        )
    # The rule is untouched and nothing was audited.
    assert drug_db._collections["drug_dose_rules"].docs[0]["review"]["status"] == "unreviewed"
    assert db.audit_events.docs == []


@pytest.mark.asyncio
async def test_non_member_cannot_review_dose_rule(monkeypatch):
    from app.core.errors import NotFound

    monkeypatch.setattr(api, "get_drug_db", lambda: _drug_db_with_rule())
    db = _FakeDB(workspaces=[{"_id": "ws-a", "name": "WS A"}], memberships=[])
    with pytest.raises(NotFound):
        await api.review_dose_rule(
            workspace_id="ws-a",
            rule_id="lxp:1:dosing-adult:0",
            body=DoseRuleReviewIn(decision="pharmacist_approved"),
            user={"_id": "stranger", "emailVerified": True},
            db=db,
        )
