"""Aggregate v1 router."""
from __future__ import annotations

from fastapi import APIRouter

from app.api.v1 import (
    admin,
    analyze,
    assistant,
    auth,
    chunks,
    config,
    dev_llm_inspector,
    documents,
    evaluation,
    guidelines,
    health,
    inference,
    jobs,
    models,
    rules,
    tests,
    treatment_plans,
    workspaces,
)

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(auth.router)
api_router.include_router(workspaces.router)
api_router.include_router(documents.router)
api_router.include_router(evaluation.router)
api_router.include_router(chunks.router)
api_router.include_router(config.router)
api_router.include_router(rules.router)
api_router.include_router(tests.router)
api_router.include_router(inference.router)
api_router.include_router(analyze.router)
api_router.include_router(assistant.router)
api_router.include_router(admin.router)
api_router.include_router(models.router)
api_router.include_router(guidelines.router)
api_router.include_router(jobs.router)
api_router.include_router(treatment_plans.router)
api_router.include_router(dev_llm_inspector.router)
