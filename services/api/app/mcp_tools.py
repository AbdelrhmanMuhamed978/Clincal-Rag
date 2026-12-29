"""Native FastAPI MCP server: 10 curated READ-ONLY tools.

No ``from __future__ import annotations`` here (FastAPI/fastmcp need runtime
annotations). No write/upload/proposal/admin route is exposed. FastAPI
``Depends`` is never used on tool parameters; authentication comes from the
FastMCP ``JWTVerifier`` and ``CurrentAccessToken``.

Auth model:
- HS256 JWT (the platform's own access tokens) verified by shared JWT_SECRET;
  MCP_ISSUER / MCP_AUDIENCE are enforced when configured (fail closed 401).
- MCP_ALLOW_UNAUTHENTICATED_LOCAL=true only works in non-production envs.
- Workspace tools re-check membership and return a non-leaking not-found.
"""
import datetime as dt
import os
from typing import Any

from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.mongo import get_db
from app.rag import calculators, drug_knowledge
from app.repositories import drugs as drug_repo
from app.services.inference import get_inference_service

log = get_logger("mcp")

READ_ONLY_TOOL_NAMES = [
    "search_guidelines",
    "open_chunk",
    "workspace_data_health",
    "resolve_drug_entities",
    "get_drug_monograph_and_dosing",
    "search_drug_sections",
    "check_drug_interactions",
    "lookup_local_products",
    "get_disease_plan_checklist",
    "compute_clinical_score",
]


def _research_flags(settings: Any) -> dict[str, Any]:
    return {
        "reranker_enabled": bool(getattr(settings, "reranker_enabled", True)),
        "verifier_enabled": bool(getattr(settings, "verifier_enabled", True)),
        "inference_mode": getattr(settings, "inference_mode", "hybrid"),
        "drug_kb_enabled": bool(getattr(settings, "drug_kb_enabled", False)),
    }


def _stale_warning(snapshot_date: str | None) -> bool:
    if not snapshot_date:
        return False
    try:
        parsed = dt.date.fromisoformat(str(snapshot_date)[:10])
    except ValueError:
        return False
    return (dt.date.today() - parsed).days >= 365 * 2


def envelope(
    payload: dict[str, Any],
    *,
    source_class: str,
    source_name: str,
    record_id: str | None = None,
    snapshot_date: str | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    out = dict(payload)
    out.update(
        {
            "source_class": source_class,
            "source_name": source_name,
            "record_id": record_id,
            "snapshot_date": snapshot_date,
            "stale_warning": _stale_warning(snapshot_date),
            "research_flags": _research_flags(settings),
        }
    )
    return out


def build_mcp_auth(settings: Any) -> Any:
    """Return (auth, enabled). auth=None with enabled=True means local no-auth."""
    if not bool(getattr(settings, "mcp_enabled", True)):
        return None, False
    allow_local = bool(getattr(settings, "mcp_allow_unauthenticated_local", False))
    is_dev = bool(getattr(settings, "is_dev", False))
    if allow_local and is_dev:
        return None, True
    secret = str(getattr(settings, "jwt_secret", "") or "")
    if not secret:
        log.error("mcp_disabled_no_jwt_secret")
        return None, False
    from fastmcp.server.auth.providers.jwt import JWTVerifier

    verifier = JWTVerifier(
        public_key=secret,
        issuer=getattr(settings, "mcp_issuer", "") or None,
        audience=getattr(settings, "mcp_audience", "") or None,
        algorithm=getattr(settings, "jwt_algorithm", "HS256"),
    )
    return verifier, True


async def _current_user_id() -> str:
    from fastmcp.server.dependencies import get_access_token

    token = get_access_token()
    if token is None:
        # Local no-auth development mode only (MCP_ALLOW_UNAUTHENTICATED_LOCAL).
        return "local-dev"
    claims = getattr(token, "claims", {}) or {}
    return str(
        getattr(token, "subject", None) or claims.get("sub") or claims.get("userId") or ""
    )


async def _require_workspace(workspace_id: str) -> dict[str, Any]:
    """Membership check with a non-leaking not-found for non-members."""
    db = get_db()
    user_id = await _current_user_id()
    if user_id == "local-dev":
        return {"db": db, "userId": user_id}
    membership = await db.memberships.find_one(
        {"workspaceId": workspace_id, "userId": user_id}
    )
    if not membership:
        raise PermissionError("Workspace not found")
    return {"db": db, "userId": user_id, "role": membership.get("role")}


def _drug_disabled() -> dict[str, Any]:
    return envelope(
        {"status": "drug_kb_disabled", "results": []},
        source_class="drug_knowledge",
        source_name="clinical_drugs",
    )


def _drug_enabled() -> bool:
    return bool(get_settings().drug_kb_enabled)


async def _drug_db() -> Any:
    return drug_repo.get_drug_db()


async def _snapshot_date(db: Any) -> str | None:
    try:
        manifest = await drug_repo.manifest(db)
    except Exception:
        return None
    return str((manifest or {}).get("snapshotDate") or "") or None


def register_mcp_tools(mcp: Any) -> Any:
    """Register the 10 read-only tools on a FastMCP server instance."""

    @mcp.tool(description="Hybrid guideline retrieval inside a workspace (read-only).")
    async def search_guidelines(workspace_id: str, query: str, top_k: int = 10) -> dict[str, Any]:
        from app.services.analysis import AtlasRetriever

        ctx = await _require_workspace(workspace_id)
        settings = get_settings()
        min_score = float(getattr(settings, "min_rerank", None) or 0.30)
        retriever = AtlasRetriever(
            db=ctx["db"],
            inference=get_inference_service(),
            workspace_id=workspace_id,
            include_draft=False,
            min_score=min_score,
            top_k=max(1, min(int(top_k), 20)),
        )
        result = await retriever.retrieve(query)
        return envelope(
            {
                "query": query,
                "chunks": result.get("chunks") or [],
                "gateZone": result.get("gateZone"),
                "gateStatus": result.get("gateStatus"),
                "context": result.get("context"),
            },
            source_class="guideline",
            source_name="clinical_rag.chunks",
            record_id=workspace_id,
        )

    @mcp.tool(description="Open one guideline chunk by id inside a workspace (read-only).")
    async def open_chunk(workspace_id: str, chunk_id: str) -> dict[str, Any]:
        ctx = await _require_workspace(workspace_id)
        chunk = await ctx["db"].chunks.find_one(
            {"_id": chunk_id, "workspaceId": workspace_id}
        )
        if not chunk:
            raise PermissionError("Chunk not found")
        chunk["_id"] = str(chunk["_id"])
        return envelope(
            {"chunk": chunk},
            source_class="guideline",
            source_name="clinical_rag.chunks",
            record_id=chunk_id,
        )

    @mcp.tool(description="Workspace corpus health: document/chunk/index counts (read-only).")
    async def workspace_data_health(workspace_id: str) -> dict[str, Any]:
        ctx = await _require_workspace(workspace_id)
        db = ctx["db"]
        documents = await db.documents.count_documents({"workspaceId": workspace_id})
        chunks = await db.chunks.count_documents({"workspaceId": workspace_id})
        indexed = await db.chunks.count_documents(
            {"workspaceId": workspace_id, "indexStatus": "indexed"}
        )
        pending = await db.chunks.count_documents(
            {"workspaceId": workspace_id, "status": "pending"}
        )
        return envelope(
            {
                "documents": documents,
                "chunks": chunks,
                "indexedChunks": indexed,
                "pendingReviewChunks": pending,
            },
            source_class="workspace_health",
            source_name="clinical_rag",
            record_id=workspace_id,
        )

    @mcp.tool(description="Resolve raw drug/brand/combo names to canonical drug ids.")
    async def resolve_drug_entities(raw_names: list[str]) -> dict[str, Any]:
        if not _drug_enabled():
            result = await drug_knowledge.resolve_drug_entities(raw_names, db=None)
            return envelope(result, source_class="drug_entity_resolution", source_name="static-fallback")
        db = await _drug_db()
        result = await drug_knowledge.resolve_drug_entities(raw_names, db=db)
        return envelope(result, source_class="drug_entity_resolution", source_name="clinical_drugs.drug_entities")

    @mcp.tool(description="Monograph sections + dosing view for one canonical drug id.")
    async def get_drug_monograph_and_dosing(
        drug_id: str,
        population: str | None = None,
        route: str | None = None,
        gfr_ml_min: float | None = None,
        indication: str | None = None,
    ) -> dict[str, Any]:
        if not _drug_enabled():
            return _drug_disabled()
        db = await _drug_db()
        result = await drug_knowledge.get_drug_profile_and_dosing(
            db,
            drug_id,
            population=population,
            route=route,
            gfr_ml_min=gfr_ml_min,
            indication=indication,
        )
        return envelope(
            result,
            source_class="drug_label",
            source_name="clinical_drugs.drug_monographs",
            record_id=drug_id,
            snapshot_date=await _snapshot_date(db),
        )

    @mcp.tool(description="Hybrid vector+BM25 search over drug monograph/5MCC section chunks.")
    async def search_drug_sections(
        query: str,
        drug_ids: list[str] | None = None,
        sources: list[str] | None = None,
        section_labels: list[str] | None = None,
        population: str | None = None,
        top_k: int = 10,
    ) -> dict[str, Any]:
        if not _drug_enabled():
            return _drug_disabled()
        db = await _drug_db()
        result = await drug_knowledge.search_drug_sections(
            db,
            query,
            drug_ids=drug_ids,
            sources=sources,
            section_labels=section_labels,
            population=population,
            top_k=top_k,
            inference=get_inference_service(),
        )
        return envelope(
            result,
            source_class="drug_section",
            source_name="clinical_drugs.drug_section_chunks",
            snapshot_date=await _snapshot_date(db),
        )

    @mcp.tool(description="DDI pair screen plus LXP cross-check. unknown_not_found != safe.")
    async def check_drug_interactions(
        candidate_ids: list[str], active_med_ids: list[str]
    ) -> dict[str, Any]:
        if not _drug_enabled():
            return _drug_disabled()
        db = await _drug_db()
        result = await drug_knowledge.check_drug_interactions(db, candidate_ids, active_med_ids)
        return envelope(
            result,
            source_class="ddi_screen",
            source_name="clinical_drugs.drug_interactions",
            snapshot_date=await _snapshot_date(db),
        )

    @mcp.tool(description="Egypt-market product catalog for a drug (availability only, not dosing).")
    async def lookup_local_products(drug_id: str) -> dict[str, Any]:
        if not _drug_enabled():
            return _drug_disabled()
        db = await _drug_db()
        result = await drug_knowledge.lookup_local_products(db, drug_id)
        return envelope(
            result,
            source_class="local_product",
            source_name="clinical_drugs.drug_products",
            record_id=drug_id,
            snapshot_date=await _snapshot_date(db),
        )

    @mcp.tool(description="5MCC condition checklist (plan-checklist-only, not guideline evidence).")
    async def get_disease_plan_checklist(condition_query: str) -> dict[str, Any]:
        if not _drug_enabled():
            return _drug_disabled()
        db = await _drug_db()
        result = await drug_knowledge.get_disease_plan_checklist(db, condition_query)
        return envelope(
            result,
            source_class="checklist",
            source_name="clinical_drugs.disease_plans",
            snapshot_date=await _snapshot_date(db),
        )

    @mcp.tool(description="Deterministic clinical calculator (CrCl, CURB-65, CHA2DS2-VASc, HAS-BLED, IBW, BSA, unit conversion).")
    async def compute_clinical_score(calculator: str, inputs: dict[str, Any]) -> dict[str, Any]:
        result = calculators.compute(calculator, **(inputs or {}))
        return envelope(
            result,
            source_class="calculator",
            source_name="app.rag.calculators",
            record_id=calculator,
        )

    return mcp


def _allowed_hosts(public_url: str) -> str:
    """Host header allow-list so Docker callers (http://api:8000/mcp) avoid HTTP 421."""
    hosts = ["127.0.0.1:8000", "localhost:8000", "127.0.0.1", "localhost", "api:8000", "api"]
    try:
        from urllib.parse import urlparse

        parsed = urlparse(public_url or "")
        if parsed.netloc:
            hosts.insert(0, parsed.netloc)
        if parsed.hostname:
            hosts.append(parsed.hostname)
    except Exception:
        pass
    return ",".join(dict.fromkeys(hosts))


def mount_mcp(app: Any, settings: Any | None = None) -> Any:
    """Mount the stateless Streamable HTTP MCP server on the FastAPI app."""
    settings = settings or get_settings()
    auth, enabled = build_mcp_auth(settings)
    if not enabled:
        log.warning("mcp_not_mounted")
        return None
    public_url = str(getattr(settings, "fastapi_public_url", "") or "http://127.0.0.1:8000")
    os.environ.setdefault("FASTAPI_PUBLIC_URL", public_url)
    os.environ.setdefault("FASTMCP_HTTP_ALLOWED_HOSTS", _allowed_hosts(public_url))
    try:
        mcp = app.mcp("/mcp", auth=auth)
        register_mcp_tools(mcp)
    except Exception as exc:  # pragma: no cover - defensive: never block API startup
        log.error("mcp_mount_failed", error=str(exc))
        return None
    log.info("mcp_mounted", path="/mcp", authenticated=auth is not None)
    return mcp
