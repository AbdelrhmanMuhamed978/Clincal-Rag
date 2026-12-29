"""Treatment-plan drafts and pharmacist dose-rule review (Phase 3).

No LLM is called here: plans are built by the deterministic orchestrator in
``app.rag.treatment_plan`` and always returned as ``draft_requires_review``.
Dose rules live in the separate ``clinical_drugs`` database; every review
transition is ``unreviewed -> pharmacist_approved | rejected`` and audited in
the workspace audit log.
"""
from typing import Any

from fastapi import APIRouter, Depends, Query
from pymongo.asynchronous.database import AsyncDatabase

from app.core.deps import ensure_verified, get_current_user, require_workspace_access
from app.core.errors import Conflict, NotFound
from app.db.mongo import get_db
from app.models.schemas import DoseRuleReviewIn, TreatmentPlanIn
from app.rag import drug_knowledge, plan_verifier, treatment_plan
from app.repositories import drugs as drug_repo
from app.repositories import treatment_plans as plans_repo
from app.repositories.common import now
from app.repositories.drugs import get_drug_db
from app.services import audit

router = APIRouter(prefix="/workspaces/{workspace_id}", tags=["treatment-plans"])

_UNREVIEWED = "unreviewed"


def _public_rule(rule: dict[str, Any]) -> dict[str, Any]:
    out = drug_knowledge._jsonable(rule)
    out.pop("_id", None)
    out["verificationIssues"] = plan_verifier.verify_dose_rule(rule)
    return out


def _public_plan(doc: dict[str, Any]) -> dict[str, Any]:
    out = drug_knowledge._jsonable(doc)
    out.pop("_id", None)
    return out


@router.post("/treatment-plans", status_code=201)
async def create_treatment_plan(
    workspace_id: str,
    body: TreatmentPlanIn,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> dict[str, Any]:
    ensure_verified(user)
    await require_workspace_access(db, workspace_id, user, roles={"owner", "editor"})
    drug_db = get_drug_db()
    plan = await treatment_plan.build_treatment_plan(
        case_text=body.caseText,
        facts=body.facts,
        problems=[problem.model_dump() for problem in body.problems],
        drug_db=drug_db,
        max_candidates=body.maxCandidates,
    )
    stored = await plans_repo.create_plan(
        db, workspace_id=workspace_id, plan=plan, user_id=str(user["_id"])
    )
    verification = plan.get("verification") or {}
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="treatment_plan.created",
        entity="treatment_plan",
        entity_id=str(plan.get("planId")),
        details={
            "status": plan.get("status"),
            "problems": len(plan.get("problems") or []),
            "verified": bool(verification.get("passed")),
            "issueCount": len(verification.get("issues") or []),
        },
    )
    return _public_plan(stored)


@router.get("/treatment-plans")
async def list_treatment_plans(
    workspace_id: str,
    limit: int = Query(default=50, ge=1, le=200),
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> list[dict[str, Any]]:
    await require_workspace_access(db, workspace_id, user)
    plans = await plans_repo.list_plans(db, workspace_id=workspace_id, limit=limit)
    return [_public_plan(plan) for plan in plans]


@router.get("/treatment-plans/{plan_id}")
async def get_treatment_plan(
    workspace_id: str,
    plan_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> dict[str, Any]:
    await require_workspace_access(db, workspace_id, user)
    plan = await plans_repo.get_plan(db, workspace_id=workspace_id, plan_id=plan_id)
    if not plan:
        raise NotFound("Treatment plan not found")
    return _public_plan(plan)


@router.get("/drugs/resolve")
async def resolve_drug(
    workspace_id: str,
    name: str = Query(min_length=1, max_length=160),
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> dict[str, Any]:
    await require_workspace_access(db, workspace_id, user)
    return await drug_knowledge.resolve_drug_entities([name], db=get_drug_db())


@router.get("/drugs/{drug_id}/profile")
async def drug_profile(
    workspace_id: str,
    drug_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> dict[str, Any]:
    await require_workspace_access(db, workspace_id, user)
    profile = await drug_knowledge.get_drug_profile_and_dosing(get_drug_db(), drug_id)
    if not (
        profile.get("canonicalName")
        or profile.get("sources")
        or profile.get("dosingSections")
        or profile.get("doseRules")
    ):
        raise NotFound("Drug not found")
    return profile


@router.get("/drug-dose-rules")
async def list_dose_rules(
    workspace_id: str,
    drugId: str | None = Query(default=None, max_length=120),
    status: str | None = Query(default=None, max_length=40),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> dict[str, Any]:
    await require_workspace_access(db, workspace_id, user)
    drug_db = get_drug_db()
    rules = await drug_repo.list_dose_rules(
        drug_db, drug_id=drugId, status=status, limit=limit, skip=offset
    )
    total = await drug_repo.count_dose_rules(drug_db, drug_id=drugId, status=status)
    return {
        "items": [_public_rule(rule) for rule in rules],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.get("/drug-dose-rules/{rule_id}")
async def get_dose_rule(
    workspace_id: str,
    rule_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> dict[str, Any]:
    await require_workspace_access(db, workspace_id, user)
    rule = await drug_repo.dose_rule_by_id(get_drug_db(), rule_id)
    if not rule:
        raise NotFound("Dose rule not found")
    return _public_rule(rule)


@router.post("/drug-dose-rules/{rule_id}/review")
async def review_dose_rule(
    workspace_id: str,
    rule_id: str,
    body: DoseRuleReviewIn,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> dict[str, Any]:
    ensure_verified(user)
    await require_workspace_access(db, workspace_id, user, roles={"owner", "editor"})
    drug_db = get_drug_db()
    rule = await drug_repo.dose_rule_by_id(drug_db, rule_id)
    if not rule:
        raise NotFound("Dose rule not found")
    current = str((rule.get("review") or {}).get("status") or "")
    if current != _UNREVIEWED:
        raise Conflict(f"Dose rule is already {current}; only unreviewed rules can be reviewed")
    reviewed_at = now()
    review = {
        "status": body.decision,
        "reviewer": str(user["_id"]),
        "reviewedAt": reviewed_at,
        "note": body.note,
        # Rules live in the global clinical_drugs DB; record which workspace reviewed.
        "workspaceId": workspace_id,
    }
    modified = await drug_repo.review_dose_rule(
        drug_db,
        rule_id,
        expected_status=_UNREVIEWED,
        review=review,
        updated_at=reviewed_at,
    )
    if not modified:
        raise Conflict("Dose rule was reviewed concurrently; reload and retry")
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="drug_dose_rule.reviewed",
        entity="drug_dose_rule",
        entity_id=rule_id,
        details={"from": _UNREVIEWED, "to": body.decision, "workspaceId": workspace_id},
    )
    updated = await drug_repo.dose_rule_by_id(drug_db, rule_id)
    if not updated:
        raise NotFound("Dose rule not found")
    return _public_rule(updated)
