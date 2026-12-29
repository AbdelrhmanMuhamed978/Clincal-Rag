"""Tests for the native FastAPI MCP server (read-only tools, auth, tenancy)."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from typing import Any

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import mcp_tools

SECRET = "mcp-test-secret-that-is-long-enough-1234567890"


def _settings(**overrides: Any) -> SimpleNamespace:
    base = dict(
        mcp_enabled=True,
        mcp_allow_unauthenticated_local=False,
        is_dev=False,
        jwt_secret=SECRET,
        jwt_algorithm="HS256",
        mcp_issuer="",
        mcp_audience="",
        fastapi_public_url="http://127.0.0.1:8000",
        drug_kb_enabled=False,
        reranker_enabled=False,
        verifier_enabled=False,
        inference_mode="hybrid",
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _token(*, secret: str = SECRET, aud: str | None = None, iss: str | None = None, exp_offset: int = 600) -> str:
    claims: dict[str, Any] = {"sub": "user-1", "type": "access", "exp": int(time.time()) + exp_offset}
    if aud:
        claims["aud"] = aud
    if iss:
        claims["iss"] = iss
    return jwt.encode(claims, secret, algorithm="HS256")


def test_build_mcp_auth_matrix() -> None:
    assert mcp_tools.build_mcp_auth(_settings(mcp_enabled=False)) == (None, False)
    auth, enabled = mcp_tools.build_mcp_auth(
        _settings(mcp_allow_unauthenticated_local=True, is_dev=True)
    )
    assert enabled is True and auth is None
    # Local no-auth escape hatch is ignored outside dev.
    auth, enabled = mcp_tools.build_mcp_auth(
        _settings(mcp_allow_unauthenticated_local=True, is_dev=False)
    )
    assert enabled is True and auth is not None
    assert mcp_tools.build_mcp_auth(_settings(jwt_secret="")) == (None, False)


def test_mount_mcp_registers_exactly_the_ten_read_only_tools() -> None:
    app = FastAPI()
    mcp = mcp_tools.mount_mcp(
        app, _settings(mcp_allow_unauthenticated_local=True, is_dev=True)
    )
    assert mcp is not None
    assert any(getattr(route, "path", "") == "/mcp" for route in app.routes)

    from fastmcp import Client

    async def list_names() -> list[str]:
        async with Client(mcp) as client:
            tools = await client.list_tools()
            return [tool.name for tool in tools]

    names = asyncio.run(list_names())
    assert len(names) == 10
    assert sorted(names) == sorted(mcp_tools.READ_ONLY_TOOL_NAMES)
    forbidden = ("upload", "create", "delete", "update", "propose", "admin", "patch")
    assert not any(term in name.lower() for name in names for term in forbidden)


def test_mcp_compute_clinical_score_tool_envelope() -> None:
    app = FastAPI()
    mcp = mcp_tools.mount_mcp(
        app, _settings(mcp_allow_unauthenticated_local=True, is_dev=True)
    )
    from fastmcp import Client

    async def call() -> dict[str, Any]:
        async with Client(mcp) as client:
            result = await client.call_tool(
                "compute_clinical_score",
                {
                    "calculator": "cockcroft_gault_crcl",
                    "inputs": {"age_years": 68, "weight_kg": 70, "scr_mg_dl": 1.2, "sex": "M"},
                },
            )
            return result.data

    data = asyncio.run(call())
    assert data["status"] == "ok"
    assert data["value"] > 0
    assert data["source_class"] == "calculator"
    assert data["source_name"] == "app.rag.calculators"
    assert data["record_id"] == "cockcroft_gault_crcl"
    assert "stale_warning" in data
    assert set(data["research_flags"]) == {
        "reranker_enabled",
        "verifier_enabled",
        "inference_mode",
        "drug_kb_enabled",
    }

    async def incomplete() -> dict[str, Any]:
        async with Client(mcp) as client:
            result = await client.call_tool(
                "compute_clinical_score",
                {"calculator": "cockcroft_gault_crcl", "inputs": {"age_years": 68}},
            )
            return result.data

    missing = asyncio.run(incomplete())
    assert missing["status"] == "incomplete"
    assert missing["score"] is None
    assert set(missing["missing_fields"]) == {"weight_kg", "scr_mg_dl", "sex"}


def test_mcp_resolve_drug_entities_static_fallback_when_kb_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        mcp_tools,
        "get_settings",
        lambda: _settings(drug_kb_enabled=False),
    )
    app = FastAPI()
    mcp = mcp_tools.mount_mcp(
        app, _settings(mcp_allow_unauthenticated_local=True, is_dev=True)
    )
    from fastmcp import Client

    async def call() -> dict[str, Any]:
        async with Client(mcp) as client:
            result = await client.call_tool(
                "resolve_drug_entities", {"raw_names": ["warfarin", "concor", "notarealdrug"]}
            )
            return result.data

    data = asyncio.run(call())
    assert data["source_name"] == "static-fallback"
    resolved = {item["input"]: item for item in data["results"]}
    assert resolved["warfarin"]["status"] == "resolved"
    assert resolved["concor"]["canonicalName"] == "bisoprolol"
    assert resolved["notarealdrug"]["status"] == "unresolved"
    assert "drug:warfarin" in data["resolvedDrugIds"]


def test_mcp_http_requires_valid_jwt() -> None:
    app = FastAPI()
    mcp_tools.mount_mcp(app, _settings(jwt_secret=SECRET))
    init_body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"},
        },
    }
    headers = {"Accept": "application/json, text/event-stream"}
    with TestClient(app) as client:
        assert client.post("/mcp", json=init_body, headers=headers).status_code == 401
        bad = client.post(
            "/mcp",
            json=init_body,
            headers={**headers, "Authorization": f"Bearer {_token(secret='wrong-secret-wrong-secret-wrong-secret-xx')}"},
        )
        assert bad.status_code == 401
        expired = client.post(
            "/mcp",
            json=init_body,
            headers={**headers, "Authorization": f"Bearer {_token(exp_offset=-60)}"},
        )
        assert expired.status_code == 401
        good = client.post(
            "/mcp",
            json=init_body,
            headers={**headers, "Authorization": f"Bearer {_token()}"},
        )
        assert good.status_code == 200


def test_mcp_http_enforces_audience_and_issuer() -> None:
    app = FastAPI()
    mcp_tools.mount_mcp(
        app, _settings(mcp_audience="clinical-rag-mcp", mcp_issuer="clinical-rag-auth")
    )
    init_body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"},
        },
    }
    headers = {"Accept": "application/json, text/event-stream"}
    with TestClient(app) as client:
        wrong_aud = client.post(
            "/mcp",
            json=init_body,
            headers={**headers, "Authorization": f"Bearer {_token(aud='other-service', iss='clinical-rag-auth')}"},
        )
        assert wrong_aud.status_code == 401
        missing_iss = client.post(
            "/mcp",
            json=init_body,
            headers={**headers, "Authorization": f"Bearer {_token(aud='clinical-rag-mcp')}"},
        )
        assert missing_iss.status_code == 401
        good = client.post(
            "/mcp",
            json=init_body,
            headers={
                **headers,
                "Authorization": f"Bearer {_token(aud='clinical-rag-mcp', iss='clinical-rag-auth')}",
            },
        )
        assert good.status_code == 200


class _Memberships:
    def __init__(self, member: dict[str, Any] | None) -> None:
        self.member = member

    async def find_one(self, filt: dict[str, Any]) -> dict[str, Any] | None:
        if self.member is None:
            return None
        if (
            filt.get("workspaceId") == self.member.get("workspaceId")
            and filt.get("userId") == self.member.get("userId")
        ):
            return self.member
        return None


class _Counts:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def count_documents(self, filt: dict[str, Any]) -> int:
        self.calls.append(filt)
        return len(self.calls)


class _Db:
    def __init__(self, member: dict[str, Any] | None) -> None:
        self.memberships = _Memberships(member)
        self.documents = _Counts()
        self.chunks = _Counts()


def test_mcp_workspace_tools_deny_non_members_without_leaking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def member_id() -> str:
        return "user-1"

    monkeypatch.setattr(mcp_tools, "_current_user_id", member_id)
    monkeypatch.setattr(mcp_tools, "get_db", lambda: _Db(None))
    with pytest.raises(PermissionError, match="Workspace not found"):
        asyncio.run(mcp_tools._require_workspace("ws-1"))

    db = _Db({"workspaceId": "ws-1", "userId": "user-1", "role": "viewer"})
    monkeypatch.setattr(mcp_tools, "get_db", lambda: db)
    ctx = asyncio.run(mcp_tools._require_workspace("ws-1"))
    assert ctx["role"] == "viewer"
    assert ctx["db"] is db


def test_mcp_envelope_stale_warning_and_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mcp_tools, "get_settings", lambda: _settings())
    fresh = mcp_tools.envelope({}, source_class="x", source_name="y", snapshot_date="2026-12-29")
    assert fresh["stale_warning"] is False
    stale = mcp_tools.envelope({}, source_class="x", source_name="y", snapshot_date="2020-01-01")
    assert stale["stale_warning"] is True
    assert mcp_tools.envelope({}, source_class="x", source_name="y")["stale_warning"] is False
