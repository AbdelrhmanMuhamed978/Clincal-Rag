"""Retrieval quality evaluation (recall / precision / MRR / nDCG)."""

from fastapi import APIRouter, Depends, Request
from pymongo.asynchronous.database import AsyncDatabase

from app.core.deps import get_current_user, require_workspace_access
from app.core.rate_limit import limiter
from app.db.mongo import get_db
from app.models.schemas import RetrievalEvalIn
from app.rag import evaluation
from app.services.analysis import AtlasRetriever
from app.services.inference import get_inference_service

router = APIRouter(prefix="/workspaces/{workspace_id}/eval", tags=["eval"])


@router.post("/retrieval")
@limiter.limit("10/minute")
async def evaluate_retrieval(
    request: Request,
    workspace_id: str,
    body: RetrievalEvalIn,
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> dict:
    await require_workspace_access(db, workspace_id, user)
    retriever = AtlasRetriever(
        db=db,
        inference=get_inference_service(),
        workspace_id=workspace_id,
        include_draft=False,
        min_score=0.0,
        top_k=body.k,
    )
    cases = [case.model_dump() for case in body.cases]
    return await evaluation.evaluate_retrieval(retriever, cases, k=body.k)