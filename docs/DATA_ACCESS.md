# Data access with MongoDB Compass and RedisInsight

This is a development stack. Credentials below are the local demo defaults from
`.env`.

## MongoDB Compass

Connection string:

```text
mongodb://root:change-me@localhost:27017/?authSource=admin&directConnection=true
```

Database:

```text
clinical_rag
```

Useful collections:

| Collection | Purpose |
|---|---|
| `documents` | Uploaded PDFs, status, page count, society/year |
| `document_pages` | Extracted text per PDF page |
| `chunks` | Verbatim chunks, review state, embeddings, index status |
| `jobs` | Parse/chunk/index background jobs and progress |
| `runs` | Analysis runs, results, plan diagnostics |
| `workspaces` | Workspace metadata and memberships |
| `workspace_settings` | Per-workspace provider/model settings |
| `rules` | Medication and case rule table |
| `test_cases` | Regression cases |
| `configs` | Published RAG configuration versions |

### Document and chunk checks

```js
db.documents.findOne({ fileName: "B09879-eng (2).pdf" })

db.chunks.aggregate([
  { $match: { documentId: "<documentId>" } },
  { $group: { _id: "$indexStatus", n: { $sum: 1 } } },
])

db.chunks.aggregate([
  { $match: { documentId: "<documentId>" } },
  {
    $group: {
      _id: { status: "$status", indexStatus: "$indexStatus" },
      n: { $sum: 1 },
    },
  },
])
```

### Atlas Vector Search index status

Compass may not show Atlas Local search indexes. Use `mongosh` through Docker:

```powershell
docker compose -f infra/docker-compose.yml exec mongo mongosh `
  -u root -p change-me --authenticationDatabase admin clinical_rag `
  --eval "db.chunks.getSearchIndexes()"
```

Expected index:

```text
name: chunks_vector
type: vectorSearch
status: READY
queryable: true
```

The index is shared by every document. Do not create one index per PDF or per
workspace. Retrieval filters by `workspaceId` and `indexStatus`.

## RedisInsight

Add a Redis database:

```text
Host: localhost
Port: 6380
TLS: off
Username/password: none
```

The compose stack maps host `6380` to container `6379`. Using `6379` on the host
will not connect.

Useful keys:

```text
arq:queue       queued ARQ jobs
arq:job:*       individual job records
arq:result:*    completed job results
```

## In-app data health

```text
GET /api/v1/workspaces/{workspace_id}/admin/data-health
```

Returns document/chunk counts, active job count, `chunks_vector` status, and the
ARQ queue length.

## Safety

- These tools can write data. Use filters and read-only workflows while
  inspecting a live corpus.
- Do not expose ports `27017` or `6380` outside localhost.
- The credentials are development defaults, not production credentials.
