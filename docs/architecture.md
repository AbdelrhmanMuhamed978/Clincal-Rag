# Clinical RAG Platform

## Data flow
1. User authenticates with Firebase; ASP.NET validates the Firebase ID token and scopes all data by WorkspaceId.
2. Document upload → ASP.NET stores metadata → frontend triggers Colab hybrid chunker (`/api/colab/chunk/*` → Colab).
3. Colab runs parse → profile → split → critic → enrich → validate (verbatim). Accepted chunks saved via `POST .../chunks/bulk`.
4. Analysis: ASP.NET records the run + serves published config version → Python pipeline on Colab calls `/retrieve` + `/generate` using published config prompts.
5. Every answer stores the config version used (`AnalysisRuns.ConfigVersion`).

## Safety locks
- Verifier, quote checks, "not covered" wording: enforced in Python code, not configurable.
- Config lifecycle: draft → test → publish. Only published config serves users.
- Roles: owner/editor/viewer.
