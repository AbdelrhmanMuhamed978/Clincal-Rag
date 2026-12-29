"""Application settings loaded from environment / .env."""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env", "../../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "Clinical RAG Platform"
    version: str = "2.0.0"
    env: str = "development"
    log_level: str = "INFO"
    api_prefix: str = "/api/v1"
    web_origin: str = "http://localhost:5173"

    # Mongo
    mongodb_uri: str = "mongodb://root:change-me@localhost:27017/?authSource=admin&directConnection=true"
    mongodb_db: str = "clinical_rag"
    mongodb_timeout_ms: int = 5000

    # Redis / ARQ
    redis_url: str = "redis://localhost:6379/0"

    # Auth
    jwt_secret: str = "dev-secret-change-me-please"
    jwt_algorithm: str = "HS256"
    access_token_minutes: int = 15
    refresh_token_days: int = 14
    refresh_cookie_name: str = "refresh_token"
    cookie_secure: bool = False
    cookie_samesite: Literal["lax", "strict", "none"] = "lax"
    require_email_verification: bool = False
    auto_verify_email: bool = False

    # Email
    smtp_host: str = "localhost"
    smtp_port: int = 1025
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_from: str = "Clinical RAG <no-reply@clinical-rag.local>"
    smtp_use_tls: bool = False

    # Files
    upload_dir: str = "./data/uploads"
    max_upload_mb: int = 50

    # Inference provider
    llm_provider: Literal["colab", "external", "groq"] = "colab"
    # "on_prem" blocks every external provider call, regardless of workspace settings.
    inference_mode: Literal["hybrid", "on_prem"] = "hybrid"
    colab_base_url: str = "http://localhost:8100"
    colab_token: str = "change-me"
    colab_timeout_seconds: float = 120.0
    colab_llm_model: str = "Qwen/Qwen3-4B-Instruct-2507"
    colab_context_window: int = 8192
    colab_max_output: int = 2048
    embedding_model: str = "pritamdeka/S-PubMedBert-MS-MARCO"
    embedding_dim: int = 768
    # Active profile ids from app/rag/embedder_profiles.py. Vector index
    # settings stay untouched in E1; profiles drive inference/caching here.
    embedding_profile: str = "pubmedbert_msmarco"
    embedding_include_header: bool = False
    # Header content (Phase C3): "basic" keeps title/society/year/section/page;
    # "structured" adds sectionPath, recommendation number and strength so the
    # bake-off can compare header variants. Only affects newly stored headers.
    embedding_header_content: str = "basic"
    # Phase C3 switches (all off/safe by default so retrieval behaviour is
    # unchanged until the bake-off compares variants).
    semantic_in_vector: bool = False
    semantic_in_text_index: bool = False

    external_llm_base_url: str = "https://api.openai.com/v1"
    external_llm_api_key: str = ""
    # Models are discovered live from the provider's /v1/models endpoint and
    # the selection is persisted per workspace; there is no hardcoded fallback.
    external_llm_timeout_seconds: float = 90.0
    external_llm_session: str = ""
    external_llm_max_tokens: int = 16000
    external_llm_reasoning_effort: str = "low"
    # Some OpenAI-compatible reasoning models (e.g. MedGemma thinking) are far
    # too slow behind short-lived tunnels; when true send
    # chat_template_kwargs.enable_thinking=false (vLLM-style servers).
    external_llm_disable_thinking: bool = False

    # Groq (OpenAI-compatible chat completions, generation only).
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_api_key: str = ""
    groq_timeout_seconds: float = 90.0
    groq_max_tokens: int = 16000

    # Retrieval / vector index
    vector_index_name: str = "chunks_vector"
    text_index_name: str = "chunks_search"
    auto_create_vector_index: bool = True
    vector_index_wait_seconds: int = 180
    hybrid_search_enabled: bool = True

    # Drug knowledge plane. All drug/vendor content lives in a SEPARATE MongoDB
    # database (default clinical_drugs); clinical_rag.chunks / chunks_vector /
    # chunks_search are never touched by the drug ETL or drug retrieval.
    drug_kb_enabled: bool = False
    # Host-only ETL source directory (read-only SQLite snapshots). Not used by
    # the running API containers.
    drug_kb_path: str = r"D:\craftanything\genebrandex\decrypted"
    drug_db_name: str = "clinical_drugs"
    # Build/embed the dedicated drug_section_chunks indexes inside clinical_drugs
    # using the same local inference server (qwen3_embedding_0_6b, 1024-d).
    drug_index_embeddings: bool = True
    # Unreviewed dose rules can never produce a calculated dose.
    drug_rule_review_required: bool = True
    drug_plan_max_candidates: int = 10
    # License/PHI egress gate: when false (or INFERENCE_MODE=on_prem) proprietary
    # monograph/5MCC text is never sent to an external LLM provider.
    drug_kb_allow_external_llm: bool = False
    drug_section_vector_index_name: str = "drug_sections_vector"
    drug_section_text_index_name: str = "drug_sections_search"

    # Native FastAPI MCP server (app.mcp) exposing read-only tools at /mcp.
    mcp_enabled: bool = True
    mcp_server_url: str = "http://127.0.0.1:8000/mcp"
    # JWT verification for MCP clients. Empty issuer/audience means auth is not
    # configured: the server then fails closed (no /mcp) unless the explicit
    # non-production local override below is set.
    mcp_issuer: str = ""
    mcp_audience: str = ""
    mcp_allow_unauthenticated_local: bool = False
    # Public base URL used by the MCP host-header/transport configuration so
    # Docker clients calling http://api:8000/mcp are not rejected.
    fastapi_public_url: str = "http://127.0.0.1:8000"

    # RAG defaults (published config can override)
    # None means: resolve from the active reranker profile calibrated_min_score.
    # An explicit MIN_RERANK env value always overrides the profile.
    reranker_profile: str = "bge_reranker_large"
    # false = skip the reranker call (and its 3-zone gate): retrieval keeps the
    # hybrid-search + weighted-RRF order. Default true (reranker enabled).
    reranker_enabled: bool = True
    min_rerank: float | None = None
    top_k: int = 12
    max_chunks: int = 12
    queries_per_problem: int = 2
    max_queries_per_problem: int = 4
    max_total_queries: int = 24
    max_problems: int = 8
    include_draft_default: bool = False
    vector_num_candidates: int = 300
    vector_candidate_limit: int = 80
    rrf_k: int = 60
    # Final retrieval decision (2026-12-26): Qwen3 + bge weighted RRF over the
    # top-20 Stage 1 candidates, with a 3-zone top-5 Stage 1 bge gate.
    retrieval_mode: str = "finalist2"
    weighted_rrf_weight: float = 0.6
    weighted_rrf_k: int = 20
    rerank_candidate_limit: int = 20
    gate_stage1_top_n: int = 5
    gate_hard_reject: float = 0.15
    gate_pass: float = 0.80
    rerank_max_chars: int = 4000
    # Post-rerank diversity. MMR trades a little rank score for coverage;
    # the section cap stops one section from filling the whole result list.
    mmr_enabled: bool = True
    mmr_lambda: float = 0.7
    section_cap: int = 3
    # Phase C3: parent context is attached to a hit as non-citable background
    # for the drafter/judge, shared within a per-problem token budget. The
    # child unit stays the only citation/highlight/verifier target.
    # C4 decision: parent expansion is off for the chosen S2 configuration.
    parent_expansion: bool = False
    parent_expansion_budget_tokens: int = 800

    # Chunking is 100% deterministic (structure_v3); there is no LLM chunking
    # switch. The LLM only proposes metadata/excluded pages/scope and optional
    # batched semantic summaries (separate non-blocking ARQ job).
    chunk_max_tokens: int = 500
    # Prepends document/section/page context to the embedded text (stored
    # verbatim text is never changed). LLM semantics are optional and
    # best-effort; when disabled only the deterministic header is embedded.
    chunk_context_headers: bool = True
    chunk_semantic_enabled: bool = False
    # Batched, non-blocking semantic enrichment: chunks per LLM request.
    semantic_batch_size: int = 12
    # Running header/footer detection: top/bottom band fraction, minimum page
    # count, and minimum fraction of pages a line must repeat on.
    chunk_boilerplate_band_ratio: float = 0.12
    chunk_boilerplate_min_pages: int = 3
    chunk_boilerplate_page_ratio: float = 0.30
    # Font/numbering-aware heading stack carried across pages (Phase C1).
    # Off by default so the legacy text-heuristic chunker output is unchanged.
    chunk_structure_enabled: bool = False
    # Structure-first units (Phase C2). "page_bounded_v2" keeps the legacy
    # chunker output; "structure_v3" emits rec/child/table/parent units
    # (chunkerVersion 3) sized with the real embedder tokenizer.
    # C4 decision (docs/chunking/DECISION.md): structure_v3, target 220,
    # header basic (not embedded), max 500, parent expansion off.
    chunker_strategy: str = "structure_v3"
    chunk_target_tokens: int = 220
    # Non-evidence units (front matter, TOC, references, acknowledgements,
    # abbreviations, index) are labelled at chunk time by the deterministic
    # classifier. "exclude" keeps them stored but never embeds or retrieves
    # them; "index_but_filter" embeds them and drops them at retrieval;
    # "include" restores the pre-Task-3 behaviour.
    non_evidence_policy: Literal["exclude", "index_but_filter", "include"] = "exclude"

    # Evidence / safety
    verifier_locked: bool = True
    # TEMPORARY — RAG research mode switch. When false, the deterministic
    # verifier (pipeline._checked_entry), the semantic gate and the composer
    # answer audit are bypassed so the raw LLM draft is returned unfiltered.
    # Default true keeps the production safety path.
    verifier_enabled: bool = True
    min_quote_match: float = 0.88
    # Off by default: an ellipsis quote can stitch disjoint statements into a
    # composite recommendation. When enabled, an ellipsis quote is admitted
    # only if the recommendation itself is a contiguous quote from the source.
    allow_ellipsis_quotes: bool = False
    semantic_gate_enabled: bool = True
    phi_redaction_enabled: bool = True
    # Assistant mode is a separate clinical surface. It stores raw conversation
    # text, so it stays off until a deployment explicitly enables it. Web search
    # is a second, independent switch and also defaults off.
    assistant_enabled: bool = False
    assistant_web_search_enabled: bool = False
    # Optional Presidio PERSON detection. Requires the "phi" extra and a spaCy model.
    phi_ner_enabled: bool = False
    # Retention windows. Audit events default to seven years.
    retention_runs_days: int = 365
    retention_jobs_days: int = 90
    retention_conversations_days: int = 365
    retention_audit_days: int = 2555
    web_search_api_url: str = "https://api.duckduckgo.com/"

    # Observability (requires the "otel" extra)
    otel_enabled: bool = False
    otel_service_name: str = "clinical-rag"
    otel_otlp_endpoint: str = ""
    # Dev-only LLM prompt inspector (dry-run previews, zero LLM calls).
    # Honored only when ENV is non-production (development/dev/local/test).
    dev_llm_inspector_enabled: bool = False

    @model_validator(mode="after")
    def _resolve_profiles_and_min_rerank(self) -> Settings:
        from app.rag.embedder_profiles import (
            get_embedder_profile,
            get_reranker_profile,
        )

        try:
            get_embedder_profile(self.embedding_profile)
        except KeyError as exc:
            raise ValueError(str(exc)) from exc
        try:
            profile = get_reranker_profile(self.reranker_profile)
        except KeyError as exc:
            raise ValueError(str(exc)) from exc
        if self.min_rerank is not None:
            return self
        calibrated = profile.calibrated_min_score
        if calibrated is None:
            if not self.is_dev:
                raise RuntimeError(
                    "MIN_RERANK is not set and the active reranker profile "
                    f"{profile.id!r} has no calibrated_min_score; set MIN_RERANK "
                    "or calibrate the profile"
                )
            return self
        self.min_rerank = float(calibrated)
        return self

    @property
    def is_dev(self) -> bool:
        return self.env.lower() in {"dev", "development", "local", "test"}

    @property
    def external_configured(self) -> bool:
        return bool(self.external_llm_api_key and self.external_llm_base_url)

    @property
    def groq_configured(self) -> bool:
        return bool(self.groq_api_key and self.groq_base_url)

    def validate_runtime(self) -> None:
        if not self.is_dev:
            if self.jwt_secret.startswith("dev-") or len(self.jwt_secret) < 32:
                raise RuntimeError("JWT_SECRET must be a strong secret outside development")
            if self.cookie_samesite == "none" and not self.cookie_secure:
                raise RuntimeError("SameSite=None requires COOKIE_SECURE=true")
            if not self.verifier_locked:
                raise RuntimeError(
                    "VERIFIER_LOCKED must be true outside development; verifier "
                    "thresholds are environment-only and cannot be overridden "
                    "per request or workspace"
                )
        if self.min_quote_match < 0.88:
            raise RuntimeError("MIN_QUOTE_MATCH must be >= 0.88")
        if self.min_quote_match > 1:
            raise RuntimeError("MIN_QUOTE_MATCH must be <= 1.0")
        if self.embedding_dim <= 0:
            raise RuntimeError("EMBEDDING_DIM must be positive")
        if not self.is_dev and self.min_rerank is None:
            raise RuntimeError(
                "MIN_RERANK must resolve to a calibrated value outside development"
            )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
