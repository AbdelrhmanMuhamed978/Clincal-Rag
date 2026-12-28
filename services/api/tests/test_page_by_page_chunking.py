"""Page-by-page chunking (Option A): structure_v3 units with pages as a hard boundary.

Default (pageByPage=False) must stay byte-identical to the current chunker;
pageByPage=True cuts each page independently so no unit can contain text from
two pages.
"""
from __future__ import annotations

from typing import Any

import pytest

from app.api.v1 import documents as documents_api
from app.models.schemas import ChunkingPlan, DocumentProfileUpdate
from app.rag import chunk_units, chunker
from app.services import document_profile
from tests.test_dev_llm_inspector import USER, _db


def _page(number: int, text: str) -> dict[str, Any]:
    return {
        "page": number,
        "text": text,
        "blocks": [],
        "tables": [],
        "figures": {},
        "width": 612,
        "height": 792,
    }


PAGES = [
    _page(
        1,
        "Initial Management\n"
        "1. Norepinephrine is recommended as the first-line vasopressor in "
        "septic shock (Class I).\n"
        "2. Fluid resuscitation with crystalloids is recommended for the first "
        "three hours (Class I).\n"
        "We recommend reassessing",
    ),
    _page(
        2,
        "the patient frequently and measuring serum lactate within two to four "
        "hours. Antibiotics should be started within one hour of recognition "
        "(Class I).\n"
        "3. Vasopressin may be added when norepinephrine requirements escalate "
        "(Class IIa).",
    ),
    _page(
        3,
        "3. Hydrocortisone is suggested for patients with ongoing vasopressor "
        "requirement after adequate fluid resuscitation (Class IIa).\n"
        "4. Renal replacement therapy is not recommended for every patient with "
        "septic shock (Class III).",
    ),
]

BASE_PLAN: dict[str, Any] = {
    "chunkerStrategy": "structure_v3",
    "strategy": "page_bounded",
    "targetTokens": 220,
    "maxTokens": 500,
}


def _count(text: str) -> int:
    return max(1, len(text.split()))


def _units(**overrides: Any) -> list[dict[str, Any]]:
    plan = {**BASE_PLAN, **overrides.pop("plan", {})}
    return chunk_units.build_units(
        PAGES,
        plan=plan,
        count_tokens=_count,
        embedder_limit=350,
        **overrides,
    )


def test_default_off_is_identical_to_current_structure_v3() -> None:
    baseline = _units()
    explicit_false = _units(plan={"pageByPage": False})
    assert baseline == explicit_false
    # The current behavior can span pages (this is what pageByPage changes).
    assert any(unit.get("pageStart") != unit.get("pageEnd") for unit in baseline)


def test_page_by_page_units_never_cross_pages() -> None:
    units = _units(page_by_page=True)
    assert units, "fixture must produce units"
    page_text = {int(page["page"]): str(page["text"]) for page in PAGES}
    for unit in units:
        page = int(unit["page"])
        assert unit["pageStart"] == page
        assert unit["pageEnd"] == page
        assert unit["text"] in page_text[page]
        assert unit["verbatim"] is True
    assert {int(unit["page"]) for unit in units} == {1, 2, 3}


def test_page_by_page_keeps_structure_units_and_carries_section_labels() -> None:
    units = _units(page_by_page=True)
    kinds = {unit["unitType"] for unit in units}
    assert {"parent", "rec", "child"} <= kinds
    assert all(unit["planStrategy"] == "page_by_page" for unit in units)
    # Page 1 has the heading; continuation pages keep the label but not the text.
    for page in (2, 3):
        page_units = [unit for unit in units if unit["page"] == page]
        assert page_units
        assert all(unit["section"] == "Initial Management" for unit in page_units)


def test_page_by_page_parent_keys_are_unique_and_resolve() -> None:
    units = _units(page_by_page=True)
    parents = [unit for unit in units if unit["unitType"] == "parent"]
    parent_keys = [unit["parentKey"] for unit in parents]
    assert len(parent_keys) == len(set(parent_keys)), "parent keys must be unique"
    for unit in units:
        if unit["unitType"] == "parent":
            assert unit["parentId"] is None
            continue
        assert unit["parentKey"] in set(parent_keys)
        assert unit["parentId"] == unit["parentKey"]


def test_page_by_page_skips_excluded_pages() -> None:
    units = _units(page_by_page=True, plan={"excludePages": [2]})
    assert {int(unit["page"]) for unit in units} == {1, 3}
    assert all(unit["pageStart"] == unit["pageEnd"] for unit in units)


def test_page_by_page_splits_long_page_within_the_page() -> None:
    long_text = " ".join(
        f"Norepinephrine is recommended as the first-line vasopressor "
        f"in septic shock for scenario {index} (Class I)."
        for index in range(1, 30)
    )
    pages = [_page(1, long_text)]
    units = chunk_units.build_units(
        pages,
        plan={**BASE_PLAN, "pageByPage": True},
        count_tokens=_count,
        embedder_limit=80,
    )
    content = [unit for unit in units if unit["unitType"] != "parent"]
    assert len(content) > 1, "long page must split into several units"
    for unit in units:
        assert unit["pageStart"] == 1
        assert unit["pageEnd"] == 1
        assert unit["text"] in long_text
        assert unit["verbatim"] is True
    for unit in content:
        assert _count(unit["text"]) <= 80


def test_chunk_pages_page_by_page_dispatch_and_eligibility() -> None:
    plan = {**BASE_PLAN, "pageByPage": True}
    chunks = chunker.chunk_pages(
        PAGES,
        max_tokens=500,
        plan=plan,
        count_tokens=_count,
        embedder_limit=350,
    )
    assert chunks
    for chunk in chunks:
        assert chunk["pageStart"] == chunk["pageEnd"] == int(chunk["page"])
        assert "evidenceEligible" in chunk


def test_coerce_plan_only_accepts_explicit_human_page_by_page() -> None:
    assert document_profile._fallback_plan().pageByPage is False
    # LLM profile parsing cannot enable it (value dict is ignored).
    assert document_profile._coerce_plan({"pageByPage": True}, 10).pageByPage is False
    # Manual endpoints pass the flag explicitly.
    plan = document_profile._coerce_plan({}, 10, page_by_page=True)
    assert plan.pageByPage is True
    assert plan.chunkerStrategy == "structure_v3"
    assert plan.targetTokens == 220


@pytest.mark.asyncio
async def test_patch_profile_persists_page_by_page_and_audits() -> None:
    db = _db(
        documents=[
            {
                "_id": "doc-1",
                "workspaceId": "ws-1",
                "fileName": "guideline.pdf",
                "pageCount": 10,
                "chunkingPlan": document_profile._fallback_plan().model_dump(),
            }
        ]
    )
    result = await documents_api.update_document_profile(
        workspace_id="ws-1",
        document_id="doc-1",
        body=DocumentProfileUpdate(pageByPage=True),
        user=USER,
        db=db,
    )
    assert result.plan.pageByPage is True
    stored = db.docs("documents")[0]
    assert stored["chunkingPlan"]["pageByPage"] is True
    assert stored["documentProfile"]["plan"]["pageByPage"] is True
    event = db.docs("audit_events")[-1]
    assert event["action"] == "document.profile_updated"
    assert event["details"]["pageByPage"] is True

    # Omitting the field keeps the stored choice.
    kept = await documents_api.update_document_profile(
        workspace_id="ws-1",
        document_id="doc-1",
        body=DocumentProfileUpdate(notes="kept"),
        user=USER,
        db=db,
    )
    assert kept.plan.pageByPage is True

    # Explicitly turning it off persists false.
    off = await documents_api.update_document_profile(
        workspace_id="ws-1",
        document_id="doc-1",
        body=DocumentProfileUpdate(pageByPage=False),
        user=USER,
        db=db,
    )
    assert off.plan.pageByPage is False


@pytest.mark.asyncio
async def test_patch_chunking_plan_persists_page_by_page() -> None:
    db = _db(
        documents=[
            {
                "_id": "doc-1",
                "workspaceId": "ws-1",
                "fileName": "guideline.pdf",
                "pageCount": 10,
                "chunkingPlan": document_profile._fallback_plan().model_dump(),
            }
        ]
    )
    result = await documents_api.update_chunking_plan(
        workspace_id="ws-1",
        document_id="doc-1",
        body=ChunkingPlan(pageByPage=True, excludePages=[1]),
        user=USER,
        db=db,
    )
    assert result.plan.pageByPage is True
    assert result.plan.excludePages == [1]
    stored = db.docs("documents")[0]
    assert stored["chunkingPlan"]["pageByPage"] is True
    event = db.docs("audit_events")[-1]
    assert event["action"] == "document.plan_updated"
    assert event["details"]["pageByPage"] is True
