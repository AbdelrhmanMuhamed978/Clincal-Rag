"""FastAPI application entry point."""
from __future__ import annotations

import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from app.api.v1 import health as health_module
from app.api.v1.router import api_router
from app.core.config import get_settings
from app.core.errors import install_error_handlers
from app.core.logging import configure_logging, get_logger
from app.core.rate_limit import limiter
from app.core.telemetry import setup_telemetry
from app.db.indexes import ensure_regular_indexes
from app.db.migrations import ensure_schema
from app.db.mongo import close_client, get_db, wait_for_mongo
from app.services.jobs import close_pool, init_pool

settings = get_settings()
log = get_logger("app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    settings.validate_runtime()
    setup_telemetry(app)
    await wait_for_mongo()
    db = get_db()
    await ensure_regular_indexes(db)
    await ensure_schema(db)
    await init_pool()  # Redis may be unavailable; enqueue returns 503 until it is.
    log.info("api_started", version=settings.version, env=settings.env)
    try:
        yield
    finally:
        await close_pool()
        await close_client()
        log.info("api_stopped")


app = FastAPI(
    title=settings.app_name,
    version=settings.version,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

app.state.limiter = limiter


@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return _rate_limit_exceeded_handler(request, exc)


install_error_handlers(app)

# Native FastAPI MCP server (stateless Streamable HTTP at /mcp, read-only tools).
from app.mcp_tools import mount_mcp  # noqa: E402

mcp = mount_mcp(app, settings)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.web_origin, "http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID"],
)


@app.middleware("http")
async def add_headers(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.exception_handler(Exception)
async def unhandled_exception(request: Request, exc: Exception):
    log.exception("unhandled_request_error", path=request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "code": "internal_error"},
    )


app.include_router(api_router, prefix=settings.api_prefix)
app.include_router(health_module.router)


@app.get("/", include_in_schema=False)
async def root():
    return {
        "name": settings.app_name,
        "version": settings.version,
        "docs": "/docs",
        "health": "/health",
    }
