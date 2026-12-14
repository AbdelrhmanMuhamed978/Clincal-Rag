"""Test-case CRUD and real pipeline runs (not an echo stub)."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from pymongo.asynchronous.database import AsyncDatabase

from app.api.v1.serializers import test_case_out
from app.core.deps import ensure_verified, get_current_user, require_workspace_access
from app.core.errors import NotFound
from app.db.mongo import get_db
from app.models.schemas import (
    MessageOut,
    RunTestsIn,
    RunTestsOut,
    TestCaseIn,
    TestCaseOut,
    TestCaseUpdate,
    TestRunRef,
)
from app.repositories import content
from app.services import analysis as analysis_service
from app.services import audit, jobs

router = APIRouter(prefix="/workspaces/{workspace_id}/tests", tags=["tests"])


@router.get("", response_model=list[TestCaseOut])
async def list_tests(
    workspace_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> list[TestCaseOut]:
    await require_workspace_access(db, workspace_id, user)
    cases = await content.list_test_cases(db, workspace_id)
    return [TestCaseOut(**test_case_out(case)) for case in cases]


@router.post("", response_model=TestCaseOut, status_code=201)
async def create_test(
    workspace_id: str,
    body: TestCaseIn,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> TestCaseOut:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    case = await content.create_test_case(
        db,
        workspace_id,
        name=body.name,
        input_text=body.inputText,
        expected=body.expected,
    )
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="test_case.created",
        entity="test_case",
        entity_id=str(case["_id"]),
    )
    return TestCaseOut(**test_case_out(case))


@router.patch("/{test_id}", response_model=TestCaseOut)
async def update_test(
    workspace_id: str,
    test_id: str,
    body: TestCaseUpdate,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> TestCaseOut:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    case = await content.get_test_case(db, workspace_id, test_id)
    if not case:
        raise NotFound("Test case not found")
    await content.update_test_case(
        db, workspace_id, test_id, body.model_dump(exclude_unset=True)
    )
    updated = await content.get_test_case(db, workspace_id, test_id)
    assert updated is not None
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="test_case.updated",
        entity="test_case",
        entity_id=test_id,
    )
    return TestCaseOut(**test_case_out(updated))


@router.delete("/{test_id}", response_model=MessageOut)
async def delete_test(
    workspace_id: str,
    test_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> MessageOut:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    case = await content.get_test_case(db, workspace_id, test_id)
    if not case:
        raise NotFound("Test case not found")
    await content.delete_test_case(db, workspace_id, test_id)
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="test_case.deleted",
        entity="test_case",
        entity_id=test_id,
        details={"name": case.get("name")},
    )
    return MessageOut(message="Test case deleted")


@router.post("/run", response_model=RunTestsOut, status_code=202)
async def run_tests(
    workspace_id: str,
    body: RunTestsIn,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> RunTestsOut:
    ensure_verified(user)
    await require_workspace_access(
        db, workspace_id, user, roles={"owner", "editor"}
    )
    cases = await content.list_test_cases(db, workspace_id)
    if body.testIds:
        wanted = set(body.testIds)
        cases = [case for case in cases if case["_id"] in wanted]

    refs: list[TestRunRef] = []
    for case in cases:
        run = await analysis_service.prepare_run(
            db,
            workspace_id=workspace_id,
            user_id=str(user["_id"]),
            message=case["inputText"],
            include_draft=None,
            test_case_id=case["_id"],
        )
        job = await jobs.enqueue(
            db,
            workspace_id=workspace_id,
            job_type="analyze",
            function="analyze_run_task",
            payload={"runId": run["_id"]},
            run_id=run["_id"],
        )
        refs.append(
            TestRunRef(
                testId=case["_id"], runId=run["_id"], jobId=str(job["_id"])
            )
        )
    await audit.log_event(
        db,
        workspace_id=workspace_id,
        user_id=str(user["_id"]),
        action="test_case.runs_started",
        entity="test_case",
        details={"runs": len(refs)},
    )
    return RunTestsOut(runs=refs)
