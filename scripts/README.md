# Scripts

- `reindex.py` — mark chunks as `not_indexed` after changing the embedding model.
  Then trigger `POST /api/v1/workspaces/{workspaceId}/documents/{documentId}/index`.

Seed rules are applied automatically when a workspace is created. To seed an
existing workspace manually:

```bash
cd services/api
.venv/Scripts/python -m app.bootstrap.seed_rules <workspaceId>
```
