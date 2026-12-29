"""Pydantic request/response schemas for the v2 API."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, EmailStr, Field

from app.rag.case_snapshot import CaseSnapshot

T = TypeVar("T")


class APIModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class Page(APIModel, Generic[T]):
    items: list[T]
    total: int
    limit: int
    offset: int


# ---------------------------------------------------------------------------
# Auth / users
# ---------------------------------------------------------------------------
class UserOut(APIModel):
    id: str
    email: str
    displayName: str | None = None
    emailVerified: bool = False
    createdAt: datetime | None = None


class RegisterIn(APIModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=200)
    displayName: str | None = Field(default=None, max_length=120)


class LoginIn(APIModel):
    email: EmailStr
    password: str


class AuthOut(APIModel):
    user: UserOut
    accessToken: str
    tokenType: str = "bearer"
    expiresIn: int


class MessageOut(APIModel):
    message: str


class VerifyEmailIn(APIModel):
    token: str


class ForgotPasswordIn(APIModel):
    email: EmailStr


class ResetPasswordIn(APIModel):
    token: str
    newPassword: str = Field(min_length=8, max_length=200)


# ---------------------------------------------------------------------------
# Workspaces / members
# ---------------------------------------------------------------------------
Role = Literal["owner", "editor", "viewer"]


class WorkspaceCreate(APIModel):
    name: str = Field(min_length=1, max_length=120)


class WorkspaceUpdate(APIModel):
    name: str = Field(min_length=1, max_length=120)


class WorkspaceOut(APIModel):
    id: str
    name: str
    ownerId: str
    role: Role | None = None
    createdAt: datetime | None = None


class MemberOut(APIModel):
    userId: str
    email: str | None = None
    displayName: str | None = None
    role: Role
    joinedAt: datetime | None = None


class MemberAdd(APIModel):
    email: EmailStr
    role: Role = "viewer"


class MemberUpdate(APIModel):
    role: Role


# ---------------------------------------------------------------------------
# Documents / pages
# ---------------------------------------------------------------------------
GuidelineStatus = Literal["final", "draft"]


class JobSummaryOut(APIModel):
    id: str
    type: str
    status: str
    progress: int = 0
    message: str | None = None
    error: str | None = None


class ChunkStatsOut(APIModel):
    total: int = 0
    pending: int = 0
    accepted: int = 0
    rejected: int = 0
    deleted: int = 0
    indexed: int = 0
    acceptedIndexed: int = 0
    acceptedNotIndexed: int = 0
    toIndex: int = 0
    excluded: int = 0
    parents: int = 0
    failed: int = 0


class ChunkingPlan(APIModel):
    # Legacy boundary fields remain for API/UI compatibility, but ingestion is
    # always deterministic structure_v3; the LLM never controls chunking.
    strategy: Literal["page_bounded", "section_aware", "table_aware"] = "page_bounded"
    maxTokens: int = Field(default=500, ge=100, le=500)
    minTokens: int = Field(default=80, ge=0, le=300)
    overlapTokens: int = Field(default=0, ge=0, le=300)
    preserveTables: bool = True
    excludePages: list[int] = Field(default_factory=list)
    detectHeadings: bool = True
    notes: str = ""
    # Optional LLM suggestion for the recommendation grade system. It is only
    # a hint: chunk_units accepts it when the adapter finds >= 3 matches.
    gradeSystem: str = ""
    # Adopted C4 defaults: structure_v3, target 220, max 500, basic header,
    # parent expansion off. Deterministic; not LLM-controlled.
    chunkerStrategy: Literal[
        "page_bounded_v2",
        "structure_v3",
        "whole_page",
        "related_pages",
        "tokenizer",
    ] = "structure_v3"
    targetTokens: int = Field(default=220, ge=50, le=500)
    embeddingHeaderContent: Literal["basic", "structured"] = "basic"
    parentExpansion: bool = False
    # Page-by-page option (Option A): pages are a hard boundary. Same
    # structure_v3 units, but every unit has pageStart == pageEnd == page and
    # no unit contains text from two pages. Default off keeps current output.
    pageByPage: bool = False


class DocumentProfileOut(APIModel):
    documentId: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    samplePages: list[int] = Field(default_factory=list)
    plan: ChunkingPlan
    planSource: str = "fallback"
    planError: str | None = None
    model: str | None = None
    confidence: float | None = None
    risks: list[str] = Field(default_factory=list)
    documentScope: str = ""
    layout: str = ""
    hasTables: bool | None = None
    llmMeta: dict[str, Any] = Field(default_factory=dict)
    profileStale: bool = False
    profileError: str | None = None
    createdAt: datetime | None = None


class ChunkQAIssue(APIModel):
    type: str
    chunkIds: list[str] = Field(default_factory=list)
    suggestion: str = ""
    reason: str = ""
    fixable: bool = False


class ChunkQAFixIn(APIModel):
    type: str
    chunkIds: list[str] = Field(default_factory=list)
    suggestion: str = ""
    reason: str = ""


class ChunkQAOut(APIModel):
    summary: dict[str, Any] = Field(default_factory=dict)
    issues: list[ChunkQAIssue] = Field(default_factory=list)
    model: str | None = None
    confidence: float | None = None
    source: str | None = None
    generatedAt: datetime | None = None


class DocumentOut(APIModel):
    id: str
    workspaceId: str
    fileName: str
    title: str | None = None
    profileTitle: str | None = ""
    documentScope: str | None = ""
    hasChunkQA: bool = False
    mimeType: str | None = None
    size: int | None = None
    status: str
    pageCount: int | None = None
    society: str | None = ""
    year: int | None = None
    guidelineStatus: GuidelineStatus = "final"
    documentType: Literal["guideline", "local_policy"] = "guideline"
    version: str | None = ""
    publicationDate: datetime | None = None
    supersedes: str | None = None
    supersededBy: str | None = None
    superseded: bool = False
    activeJob: JobSummaryOut | None = None
    semanticJob: JobSummaryOut | None = None
    chunkStats: ChunkStatsOut | None = None
    hasPlan: bool = False
    planSource: str | None = None
    planError: str | None = None
    profileStale: bool = False
    indexError: str | None = None
    indexErrorRetryable: bool = False
    activeChunkerVersion: str | None = None
    chunkerStrategy: str | None = None
    pageByPage: bool = False
    createdAt: datetime | None = None
    updatedAt: datetime | None = None


class DocumentUpdate(APIModel):
    title: str | None = Field(default=None, max_length=500)
    society: str | None = None
    year: int | None = Field(default=None, ge=1900, le=2200)
    guidelineStatus: GuidelineStatus | None = None
    documentType: Literal["guideline", "local_policy"] | None = None
    version: str | None = Field(default=None, max_length=60)
    publicationDate: datetime | None = None
    supersedes: str | None = None


class DocumentProfileUpdate(APIModel):
    """Manual edit of the document profile (metadata + exclusions + scope)."""

    title: str | None = Field(default=None, max_length=500)
    society: str | None = None
    year: int | None = Field(default=None, ge=1900, le=2200)
    documentScope: str | None = Field(default=None, max_length=500)
    excludePages: list[int] | None = None
    gradeSystem: str | None = None
    notes: str | None = Field(default=None, max_length=500)
    pageByPage: bool | None = None
    chunkerStrategy: Literal[
        "structure_v3", "whole_page", "related_pages", "tokenizer"
    ] | None = None


class PageOut(APIModel):
    id: str
    page: int
    text: str


class HighlightRect(APIModel):
    x0: float
    y0: float
    x1: float
    y1: float


class HighlightOut(APIModel):
    page: int
    width: float
    height: float
    rects: list[HighlightRect]


class JobRefOut(APIModel):
    jobId: str
    status: str = "queued"


# ---------------------------------------------------------------------------
# Chunks
# ---------------------------------------------------------------------------
class ChunkOut(APIModel):
    id: str
    workspaceId: str
    documentId: str
    page: int
    section: str | None = None
    text: str
    contextHeader: str | None = ""
    semantic: str | None = ""
    semanticStatus: str | None = None
    semanticError: str | None = None
    chunkerVersion: str | None = None
    chunkIndex: int
    status: str
    strength: str | None = ""
    population: str | None = ""
    society: str | None = ""
    year: int | None = None
    guidelineStatus: GuidelineStatus = "final"
    indexStatus: str = "not_indexed"
    metadata: dict[str, Any] | None = None
    # Structure-first units (chunker v3); absent on legacy page-bounded chunks.
    unitType: str | None = None
    parentId: str | None = None
    sectionPath: list[str] | None = None
    pageStart: int | None = None
    pageEnd: int | None = None
    bboxes: list[list[float]] | None = None
    boundaryReason: str | None = None
    flags: dict[str, Any] | None = None
    alsoOnPages: list[int] | None = None
    # Deterministic evidence-eligibility label (Task 3). Non-evidence units
    # stay stored for the viewer/review but are never cited as evidence.
    evidenceEligible: bool = True
    nonEvidenceType: str | None = None
    createdAt: datetime | None = None
    reviewedAt: datetime | None = None


class ChunkUpdate(APIModel):
    status: Literal["pending", "accepted", "rejected"] | None = None
    text: str | None = None
    section: str | None = None
    strength: str | None = None
    population: str | None = None


class BulkAcceptIn(APIModel):
    documentId: str | None = None


class MergeIn(APIModel):
    ids: list[str] = Field(min_length=2)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
class ConfigOut(APIModel):
    id: str
    workspaceId: str
    version: int
    status: str
    config: dict[str, Any]
    createdAt: datetime | None = None
    publishedAt: datetime | None = None


class ConfigDraftIn(APIModel):
    config: dict[str, Any]


class ConfigPublishIn(APIModel):
    expectedPublishedId: str | None = None


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------
class RuleIn(APIModel):
    ruleId: str | None = None
    title: str = Field(min_length=1, max_length=200)
    drugClasses: list[str] = Field(default_factory=list)
    appliesWhen: dict[str, Any] = Field(default_factory=lambda: {"any": []})
    level: str = "individual_review"
    message: str = ""
    caveat: str = ""
    sources: list[dict[str, Any]] = Field(default_factory=list)
    linkTerms: str = ""
    caseLevel: bool = False


class RuleUpdate(APIModel):
    title: str | None = None
    drugClasses: list[str] | None = None
    appliesWhen: dict[str, Any] | None = None
    level: str | None = None
    message: str | None = None
    caveat: str | None = None
    sources: list[dict[str, Any]] | None = None
    linkTerms: str | None = None
    caseLevel: bool | None = None


class RuleOut(APIModel):
    id: str
    workspaceId: str
    ruleId: str
    title: str
    drugClasses: list[str] = Field(default_factory=list)
    appliesWhen: dict[str, Any] = Field(default_factory=dict)
    level: str | None = None
    message: str | None = None
    caveat: str | None = None
    sources: list[dict[str, Any]] = Field(default_factory=list)
    linkTerms: str | None = None
    caseLevel: bool = False
    reviewedAt: datetime | None = None
    createdAt: datetime | None = None


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestCaseIn(APIModel):
    name: str = Field(min_length=1, max_length=160)
    inputText: str = Field(min_length=1)
    expected: dict[str, Any] | None = None


class TestCaseUpdate(APIModel):
    name: str | None = None
    inputText: str | None = None
    expected: dict[str, Any] | None = None


class TestCaseOut(APIModel):
    id: str
    workspaceId: str
    name: str
    inputText: str
    expected: dict[str, Any] | None = None
    lastRun: dict[str, Any] | None = None
    lastRunAt: datetime | None = None
    createdAt: datetime | None = None


class RunTestsIn(APIModel):
    testIds: list[str] | None = None


class TestRunRef(APIModel):
    testId: str
    runId: str
    jobId: str


class RunTestsOut(APIModel):
    runs: list[TestRunRef]


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
ProviderName = Literal["colab", "external", "groq"]


class InferenceSettingsIn(APIModel):
    provider: ProviderName
    model: str | None = None


class InferenceSettingsOut(APIModel):
    provider: ProviderName
    model: str | None = None
    availableProviders: list[ProviderName]
    externalConfigured: bool
    groqConfigured: bool = False
    colabConfigured: bool
    externalModels: list[str]
    groqModels: list[str] = Field(default_factory=list)
    externalModelsError: str | None = None
    groqModelsError: str | None = None
    modelAvailable: bool = True


class ProviderHealthOut(APIModel):
    configured: bool
    ok: bool
    model: str | None = None
    detail: str | None = None
    device: str | None = None
    contextWindow: int | None = None
    maxOutput: int | None = None
    embeddingModel: str | None = None
    rerankerModel: str | None = None
    loaded: dict[str, Any] = Field(default_factory=dict)


class InferenceHealthOut(APIModel):
    colab: ProviderHealthOut
    external: ProviderHealthOut
    groq: ProviderHealthOut


class RetrievalEvalCase(APIModel):
    id: str | None = Field(default=None, max_length=80)
    query: str = Field(min_length=3, max_length=1000)
    expectedPhrases: list[str] = Field(default_factory=list, max_length=20)
    expectedChunkIds: list[str] = Field(default_factory=list, max_length=50)
    expectedPages: list[int] = Field(default_factory=list, max_length=50)
    documentId: str | None = None


class RetrievalEvalIn(APIModel):
    cases: list[RetrievalEvalCase] = Field(min_length=1, max_length=100)
    k: int = Field(default=10, ge=1, le=20)


# ---------------------------------------------------------------------------
# Analyze / runs / jobs
# ---------------------------------------------------------------------------
class SubQuery(APIModel):
    """One editable sub-query with a route tag (guideline or drug plane)."""

    query: str = Field(min_length=1, max_length=400)
    route: str = Field(default="guideline_rag", max_length=40)
    params: dict[str, Any] = Field(default_factory=dict)


class ApprovedProblem(APIModel):
    """A problem + sub-queries validated/edited by the doctor before retrieval."""

    title: str = Field(min_length=1, max_length=200)
    queries: list[str] = Field(min_length=1, max_length=20)
    subQueries: list[SubQuery] = Field(default_factory=list, max_length=40)


class AnalyzeIn(APIModel):
    message: str = Field(min_length=1)
    includeDraft: bool | None = None
    provider: ProviderName | None = None
    model: str | None = None
    caseSnapshot: CaseSnapshot | None = None
    maxQueries: int | None = Field(default=None, ge=1, le=20)
    approvedPlan: list[ApprovedProblem] | None = None
    reasoningEffort: str | None = None
    idempotencyKey: str | None = Field(default=None, max_length=120)


class AnalyzePlanIn(APIModel):
    message: str = Field(min_length=1)
    provider: ProviderName | None = None
    model: str | None = None
    caseSnapshot: CaseSnapshot | None = None
    maxQueries: int | None = Field(default=None, ge=1, le=20)
    maxProblems: int | None = Field(default=None, ge=1, le=20)


class AnalyzeRetrieveIn(APIModel):
    """Retrieval-only preview for an approved plan (no LLM calls)."""

    problems: list[ApprovedProblem] = Field(min_length=1, max_length=20)
    includeDraft: bool | None = None


class CaseExtractIn(APIModel):
    message: str = Field(min_length=1)
    provider: ProviderName | None = None
    model: str | None = None


class AnalyzeStartOut(APIModel):
    runId: str
    jobId: str | None = None


class AssistantChatIn(APIModel):
    conversationId: str | None = None
    message: str = Field(min_length=1)
    provider: ProviderName | None = None
    model: str | None = None
    reasoningEffort: str | None = None
    webSearch: bool = False


class ConversationCreateIn(APIModel):
    title: str = Field(default="New conversation", max_length=160)
    model: str | None = None
    reasoningEffort: str | None = None


class MemoryFactIn(APIModel):
    key: str = Field(min_length=1, max_length=160)
    category: str = Field(default="other", max_length=40)
    label: str = Field(default="", max_length=80)
    display: str = Field(min_length=1, max_length=500)
    value: Any | None = None


class RunOut(APIModel):
    id: str
    workspaceId: str
    userId: str
    inputHash: str
    configVersion: int | None = None
    provider: str
    model: str | None = None
    status: str
    stage: str | None = None
    progress: int = 0
    result: dict[str, Any] | None = None
    error: str | None = None
    timings: dict[str, Any] | None = None
    includeDraft: bool = False
    createdAt: datetime | None = None
    updatedAt: datetime | None = None


class JobOut(APIModel):
    id: str
    workspaceId: str
    type: str
    status: str
    progress: int = 0
    message: str | None = None
    error: str | None = None
    runId: str | None = None
    documentId: str | None = None
    createdAt: datetime | None = None
    updatedAt: datetime | None = None


class HealthOut(APIModel):
    status: str
    mongo: bool
    redis: bool
    version: str


# ---------------------------------------------------------------------------
# Treatment plans / drug dose-rule review (Phase 3)
# ---------------------------------------------------------------------------
class TreatmentPlanProblemIn(APIModel):
    """One problem for the deterministic plan builder."""

    title: str = Field(min_length=1, max_length=200)
    guidelineItems: list[dict[str, Any]] = Field(default_factory=list, max_length=50)
    candidateDrugs: list[Any] = Field(default_factory=list, max_length=50)


class TreatmentPlanIn(APIModel):
    caseText: str = Field(default="", max_length=20000)
    facts: dict[str, Any] | None = None
    problems: list[TreatmentPlanProblemIn] = Field(min_length=1, max_length=20)
    maxCandidates: int | None = Field(default=None, ge=1, le=50)


class DoseRuleReviewIn(APIModel):
    decision: Literal["pharmacist_approved", "rejected"]
    note: str | None = Field(default=None, max_length=1000)
