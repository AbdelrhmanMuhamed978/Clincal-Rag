def test_openapi_contract_paths():
    from app.main import app

    schema = app.openapi()
    paths = schema["paths"]
    required = {
        "/api/v1/auth/login",
        "/api/v1/workspaces",
        "/api/v1/workspaces/{workspace_id}/documents",
        "/api/v1/workspaces/{workspace_id}/documents/{document_id}/parse",
        "/api/v1/workspaces/{workspace_id}/chunks",
        "/api/v1/workspaces/{workspace_id}/config/published",
        "/api/v1/workspaces/{workspace_id}/rules",
        "/api/v1/workspaces/{workspace_id}/tests/run",
        "/api/v1/workspaces/{workspace_id}/settings/inference",
        "/api/v1/workspaces/{workspace_id}/analyze",
        "/api/v1/workspaces/{workspace_id}/analyze/{run_id}",
        "/api/v1/workspaces/{workspace_id}/jobs/{job_id}",
        "/health",
    }
    assert required <= set(paths)
