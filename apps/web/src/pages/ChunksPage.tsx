import { useEffect, useMemo, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import {
  Activity,
  ArrowLeft,
  CheckCheck,
  ChevronLeft,
  ChevronRight,
  Eye,
  ListChecks,
  Merge,
  Play,
  Wrench,
  Zap,
} from "lucide-react";
import { get, post } from "@/lib/api";
import type {
  Chunk,
  ChunkQA,
  ChunkQAIssue,
  DocumentItem,
  DocumentPage,
  PageResult,
} from "@/lib/types";
import { useJob } from "@/lib/useJob";
import { useChunkActions } from "@/lib/useChunkActions";
import { ChunkActions } from "@/components/ChunkActions";
import { PageHeader } from "@/components/PageHeader";
import { Button } from "@/components/ui/button";
import { Badge, StatusBadge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Textarea } from "@/components/ui/textarea";
import { ErrorText, Spinner } from "@/components/ui/feedback";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { cn } from "@/lib/utils";

interface JobRef {
  jobId: string;
}

const BUSY_STATUSES = new Set(["parsing", "chunking", "indexing"]);

function isTableChunk(chunk: Chunk): boolean {
  return Boolean((chunk.metadata as Record<string, unknown> | null)?.table);
}

function NonEvidenceBadge({ chunk }: { chunk: Chunk }) {
  if (chunk.evidenceEligible !== false) return null;
  const label = chunk.nonEvidenceType
    ? `NON-EVIDENCE: ${chunk.nonEvidenceType.toUpperCase()}`
    : "NON-EVIDENCE";
  return <Badge tone="warning">{label}</Badge>;
}

function isDocumentBusy(document?: DocumentItem): boolean {
  if (!document) return false;
  const job = document.activeJob;
  return (
    (job != null && (job.status === "queued" || job.status === "running")) ||
    BUSY_STATUSES.has(document.status)
  );
}

export function ChunksPage() {
  const { workspaceId, documentId } = useParams<{ workspaceId: string; documentId: string }>();
  const [searchParams] = useSearchParams();
  const focusedChunkId = searchParams.get("chunkId");
  const queryClient = useQueryClient();
  const [selectedPage, setSelectedPage] = useState(1);
  const [pageJump, setPageJump] = useState("1");
  const [statusFilter, setStatusFilter] = useState("all");
  const [chunkOffset, setChunkOffset] = useState(0);
  const [chunkPageSize, setChunkPageSize] = useState(50);
  const [selectedChunkIds, setSelectedChunkIds] = useState<string[]>([]);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editText, setEditText] = useState("");
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [qaJobId, setQaJobId] = useState<string | null>(null);
  const [error, setError] = useState("");
  const chunkActions = useChunkActions(workspaceId, documentId, () => {
    setSelectedChunkIds([]);
    setEditingId(null);
  });

  const documentQuery = useQuery<DocumentItem>({
    queryKey: ["document", workspaceId, documentId],
    queryFn: () => get<DocumentItem>(`/workspaces/${workspaceId}/documents/${documentId}`),
    enabled: Boolean(workspaceId && documentId),
    refetchInterval: (query) => (isDocumentBusy(query.state.data) ? 1500 : false),
  });
  const document = documentQuery.data;
  const busy = isDocumentBusy(document);
  const pageCount = document?.pageCount ?? 0;
  const currentPage = Math.min(Math.max(selectedPage, 1), Math.max(pageCount, 1));

  useEffect(() => {
    setPageJump(String(currentPage));
  }, [currentPage]);

  useEffect(() => {
    if (pageCount > 0 && selectedPage > pageCount) setSelectedPage(1);
  }, [pageCount, selectedPage]);

  const pageQuery = useQuery<DocumentPage>({
    queryKey: ["page", workspaceId, documentId, currentPage],
    queryFn: () =>
      get<DocumentPage>(
        `/workspaces/${workspaceId}/documents/${documentId}/pages/${currentPage}`,
      ),
    enabled: Boolean(workspaceId && documentId && pageCount > 0),
  });

  const statusParam =
    statusFilter === "all" ? "" : `&status=${encodeURIComponent(statusFilter)}`;
  const chunksQuery = useQuery<PageResult<Chunk>>({
    queryKey: ["chunks", workspaceId, documentId, statusFilter, chunkOffset, chunkPageSize],
    queryFn: () =>
      get<PageResult<Chunk>>(
        `/workspaces/${workspaceId}/chunks?documentId=${documentId}&limit=${chunkPageSize}&offset=${chunkOffset}${statusParam}`,
      ),
    enabled: Boolean(workspaceId && documentId),
  });

  const focusedChunkQuery = useQuery<Chunk>({
    queryKey: ["chunk", workspaceId, focusedChunkId],
    queryFn: () => get<Chunk>(`/workspaces/${workspaceId}/chunks/${focusedChunkId}`),
    enabled: Boolean(workspaceId && focusedChunkId),
  });

  const effectiveJobId = activeJobId || document?.activeJob?.id || null;
  const job = useJob(workspaceId, effectiveJobId);

  useEffect(() => {
    if (job.data?.status === "done") {
      toast.success("Index job completed");
      queryClient.invalidateQueries({ queryKey: ["chunks", workspaceId, documentId] });
      queryClient.invalidateQueries({ queryKey: ["document", workspaceId, documentId] });
      setActiveJobId(null);
    }
    if (job.data?.status === "failed") {
      toast.error(job.data.error || "Index job failed");
      queryClient.invalidateQueries({ queryKey: ["document", workspaceId, documentId] });
      setActiveJobId(null);
    }
    if (job.data?.status === "canceled") {
      toast.info("Index job canceled");
      queryClient.invalidateQueries({ queryKey: ["chunks", workspaceId, documentId] });
      queryClient.invalidateQueries({ queryKey: ["document", workspaceId, documentId] });
      setActiveJobId(null);
    }
  }, [job.data?.status, job.data?.error, queryClient, workspaceId, documentId]);

  const qaQuery = useQuery<ChunkQA>({
    queryKey: ["chunk-qa", workspaceId, documentId],
    queryFn: () =>
      get<ChunkQA>(`/workspaces/${workspaceId}/documents/${documentId}/chunk-qa`),
    // Only request saved QA when it exists; avoids a 404 on every chunk page load.
    enabled: Boolean(workspaceId && documentId && document?.hasChunkQA),
    retry: false,
  });
  const qaJob = useJob(workspaceId, qaJobId);

  useEffect(() => {
    if (qaJob.data?.status === "done") {
      toast.success("Chunk quality review completed");
      queryClient.invalidateQueries({ queryKey: ["chunk-qa", workspaceId, documentId] });
      queryClient.invalidateQueries({ queryKey: ["document", workspaceId, documentId] });
      setQaJobId(null);
    }
    if (qaJob.data?.status === "failed") {
      toast.error(qaJob.data.error || "Chunk quality review failed");
      setQaJobId(null);
    }
    if (qaJob.data?.status === "canceled") {
      toast.info("Chunk quality review canceled");
      setQaJobId(null);
    }
  }, [
    qaJob.data?.status,
    qaJob.data?.error,
    queryClient,
    workspaceId,
    documentId,
  ]);

  const runQa = useMutation({
    mutationFn: () =>
      post<JobRef>(`/workspaces/${workspaceId}/documents/${documentId}/chunk-qa`, {}),
    onSuccess: (ref) => setQaJobId(ref.jobId),
    onError: (err) => setError(err instanceof Error ? err.message : "Chunk QA failed"),
  });

  const fixIssue = useMutation({
    mutationFn: (issue: ChunkQAIssue) =>
      post(`/workspaces/${workspaceId}/documents/${documentId}/chunk-qa/fix`, {
        type: issue.type,
        chunkIds: issue.chunkIds,
        suggestion: issue.suggestion,
        reason: issue.reason,
      }),
    onSuccess: () => {
      toast.success("Chunk fix applied");
      queryClient.invalidateQueries({ queryKey: ["chunk-qa", workspaceId, documentId] });
      queryClient.invalidateQueries({ queryKey: ["chunks", workspaceId, documentId] });
      queryClient.invalidateQueries({ queryKey: ["document", workspaceId, documentId] });
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Chunk fix failed"),
  });

  const bulkAccept = useMutation({
    mutationFn: () =>
      post(`/workspaces/${workspaceId}/chunks/bulk-accept`, { documentId }),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["chunks", workspaceId, documentId] });
      queryClient.invalidateQueries({ queryKey: ["document", workspaceId, documentId] });
      toast.success("Pending chunks accepted");
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Bulk accept failed"),
  });

  const index = useMutation({
    mutationFn: () =>
      post<JobRef>(`/workspaces/${workspaceId}/documents/${documentId}/index`, {}),
    onSuccess: (ref) => {
      setActiveJobId(ref.jobId);
      queryClient.invalidateQueries({ queryKey: ["document", workspaceId, documentId] });
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Indexing failed"),
  });

  const chunks = chunksQuery.data?.items || [];
  const stats = document?.chunkStats;
  const counts = {
    total: stats?.total ?? chunksQuery.data?.total ?? 0,
    pending: stats?.pending ?? 0,
    accepted: stats?.accepted ?? 0,
    rejected: stats?.rejected ?? 0,
    deleted: stats?.deleted ?? 0,
    acceptedNotIndexed: stats?.toIndex ?? 0,
    excluded: stats?.excluded ?? 0,
    parents: stats?.parents ?? 0,
  };
  const filteredTotal = chunksQuery.data?.total ?? 0;
  const chunkPageCount = Math.max(1, Math.ceil(filteredTotal / chunkPageSize));
  const chunkPageIndex = Math.floor(chunkOffset / chunkPageSize) + 1;

  const pageWindow = useMemo(() => {
    if (!pageCount) return [];
    const start = Math.max(1, currentPage - 5);
    const end = Math.min(pageCount, currentPage + 5);
    return Array.from({ length: end - start + 1 }, (_, index) => start + index);
  }, [pageCount, currentPage]);

  function toggleChunk(id: string) {
    setSelectedChunkIds((current) =>
      current.includes(id) ? current.filter((value) => value !== id) : [...current, id],
    );
  }

  function applyPageJump() {
    const value = Number.parseInt(pageJump, 10);
    if (!Number.isFinite(value) || pageCount <= 0) return;
    setSelectedPage(Math.min(Math.max(value, 1), pageCount));
  }

  const jobMessage =
    job.data?.message ||
    document?.activeJob?.message ||
    (busy ? "Processing document…" : "");
  const jobProgress = job.data?.progress ?? document?.activeJob?.progress ?? 0;

  return (
    <div>
      <PageHeader
        title="Chunk review"
        description={document?.fileName || "Review the extracted passages before indexing."}
        actions={
          <>
            <Button asChild variant="outline" size="sm">
              <Link to={`/w/${workspaceId}/documents`}>
                <ArrowLeft className="h-3.5 w-3.5" /> Documents
              </Link>
            </Button>
            <Button asChild variant="outline" size="sm">
              <Link to={`/w/${workspaceId}/documents/${documentId}/view?page=${currentPage}`}>
                <Eye className="h-3.5 w-3.5" /> View source
              </Link>
            </Button>
            <Button asChild variant="outline" size="sm">
              <Link to={`/w/${workspaceId}/documents/${documentId}/plan`}>
                <ListChecks className="h-3.5 w-3.5" /> Profile &amp; exclusions
              </Link>
            </Button>
            <Button
              variant="outline"
              size="sm"
              onClick={() => bulkAccept.mutate()}
              disabled={!counts.pending || busy || bulkAccept.isPending}
            >
              <CheckCheck className="h-3.5 w-3.5" /> Accept all pending
            </Button>
            <Button
              variant="outline"
              size="sm"
              onClick={() => chunkActions.merge.mutate(selectedChunkIds)}
              disabled={
                selectedChunkIds.length < 2 || busy || chunkActions.merge.isPending
              }
            >
              <Merge className="h-3.5 w-3.5" /> Merge selected ({selectedChunkIds.length})
            </Button>
            <Button
              size="sm"
              onClick={() => index.mutate()}
              disabled={!counts.acceptedNotIndexed || busy || index.isPending}
            >
              {index.isPending ? <Spinner /> : <Zap className="h-3.5 w-3.5" />}
              Index accepted ({counts.acceptedNotIndexed})
            </Button>
          </>
        }
      />

      <ErrorText>{error}</ErrorText>
      {(busy || effectiveJobId) && (
        <div className="mt-3 rounded-lg border border-sky-200 bg-sky-50 p-3">
          <div className="flex items-center justify-between gap-3 text-xs font-medium text-sky-800">
            <span className="truncate">
              {jobMessage || "Indexing"} · {job.data?.type || document?.activeJob?.type || "job"}
            </span>
            <span>{jobProgress}%</span>
          </div>
          <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-sky-100">
            <div
              className="h-full rounded-full bg-sky-600 transition-all"
              style={{ width: `${Math.max(5, jobProgress)}%` }}
            />
          </div>
        </div>
      )}

      {focusedChunkQuery.data && (
        <Card className="mt-4 border-teal-200">
          <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
            <CardTitle className="flex items-center gap-2 text-base">
              <ListChecks className="h-4 w-4 text-teal-600" /> Focused citation chunk
            </CardTitle>
            <div className="flex flex-wrap items-center gap-1.5">
              <StatusBadge status={focusedChunkQuery.data.status} />
              <StatusBadge status={focusedChunkQuery.data.indexStatus} />
              {isTableChunk(focusedChunkQuery.data) && <Badge tone="info">TABLE</Badge>}
              <NonEvidenceBadge chunk={focusedChunkQuery.data} />
              <Button asChild variant="outline" size="sm">
                <Link to={`/w/${workspaceId}/documents/${documentId}/view?page=${focusedChunkQuery.data.page}&chunk=${focusedChunkQuery.data.id}`}>
                  <Eye className="h-3.5 w-3.5" /> View in PDF
                </Link>
              </Button>
            </div>
          </CardHeader>
          <CardContent className="space-y-2">
            <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-500">
              <Badge tone="info">{focusedChunkQuery.data.id}</Badge>
              {focusedChunkQuery.data.section && <span>{focusedChunkQuery.data.section}</span>}
              <span>p.{focusedChunkQuery.data.page}</span>
              {focusedChunkQuery.data.society && <span>{focusedChunkQuery.data.society}</span>}
              {focusedChunkQuery.data.year && <span>{focusedChunkQuery.data.year}</span>}
            </div>
            {(focusedChunkQuery.data.semantic || focusedChunkQuery.data.semanticStatus) && (
              <div className="rounded-md border border-sky-100 bg-sky-50 p-2 text-[11px] text-sky-900">
                <span className="font-semibold">LLM meaning (semantic):</span>{" "}
                {focusedChunkQuery.data.semantic || "(not generated)"}
                {focusedChunkQuery.data.semanticStatus ? (
                  <span className="ml-2 text-sky-700">[{focusedChunkQuery.data.semanticStatus}]</span>
                ) : null}
                {focusedChunkQuery.data.population ? (
                  <span className="ml-2">· population: {focusedChunkQuery.data.population}</span>
                ) : null}
              </div>
            )}
            <p className="whitespace-pre-wrap rounded-md bg-slate-50 p-3 font-mono text-[11px] leading-relaxed text-slate-700">
              {focusedChunkQuery.data.text}
            </p>
          </CardContent>
        </Card>
      )}

      <div className="mt-5 grid gap-4 sm:grid-cols-3 lg:grid-cols-6">
        {[
          ["Total", counts.total],
          ["Pending", counts.pending],
          ["Accepted", counts.accepted],
          ["Rejected", counts.rejected],
          ["Excluded/non-evidence", counts.excluded],
          ["Parent units", counts.parents],
        ].map(([label, value]) => (
          <Card key={String(label)}>
            <CardContent className="p-4">
              <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-400">
                {label}
              </div>
              <div className="mt-1 text-2xl font-bold text-slate-900">
                {Number(value).toLocaleString()}
              </div>
            </CardContent>
          </Card>
        ))}
      </div>

      <Card className="mt-4">
        <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
          <CardTitle className="flex items-center gap-2 text-base">
            <Activity className="h-4 w-4 text-slate-400" /> Chunk quality check
          </CardTitle>
          <Button
            size="sm"
            variant="outline"
            onClick={() => runQa.mutate()}
            disabled={busy || runQa.isPending || Boolean(qaJobId)}
          >
            {runQa.isPending || qaJobId ? <Spinner /> : <Play className="h-3.5 w-3.5" />}
            Run QA
          </Button>
        </CardHeader>
        <CardContent>
          {qaJobId && (
            <div className="mb-3 rounded-lg border border-sky-200 bg-sky-50 p-3">
              <div className="flex items-center justify-between text-xs font-medium text-sky-800">
                <span>{qaJob.data?.message || "Reviewing chunk quality"}</span>
                <span>{qaJob.data?.progress ?? 0}%</span>
              </div>
              <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-sky-100">
                <div
                  className="h-full rounded-full bg-sky-600 transition-all"
                  style={{ width: `${Math.max(5, qaJob.data?.progress ?? 5)}%` }}
                />
              </div>
            </div>
          )}
          {qaQuery.data ? (
            <div className="space-y-3">
              <div className="grid gap-3 text-xs sm:grid-cols-4">
                {[
                  ["Chunks", qaQuery.data.summary.total],
                  ["Avg tokens", qaQuery.data.summary.avgTokens],
                  ["Tiny", qaQuery.data.summary.tinyChunks],
                  ["Oversized", qaQuery.data.summary.oversizedChunks],
                ].map(([label, value]) => (
                  <div key={String(label)} className="rounded-md border border-slate-200 p-2">
                    <div className="font-semibold uppercase tracking-wide text-slate-400">
                      {label}
                    </div>
                    <div className="mt-0.5 text-base font-semibold text-slate-800">
                      {String(value ?? 0)}
                    </div>
                  </div>
                ))}
              </div>
              {qaQuery.data.issues.length === 0 ? (
                <p className="text-sm text-emerald-700">No chunk-quality issues found.</p>
              ) : (
                <ul className="space-y-2">
                  {qaQuery.data.issues.map((issue, index) => (
                    <li
                      key={`${issue.type}-${index}`}
                      className="rounded-md border border-amber-200 bg-amber-50 p-2 text-xs text-amber-900"
                    >
                      <div className="flex flex-wrap items-start justify-between gap-2">
                        <div>
                          <span className="font-semibold uppercase">{issue.type}</span>
                          {issue.suggestion ? ` · ${issue.suggestion}` : ""}
                          {issue.chunkIds.length > 0
                            ? ` · ${issue.chunkIds.length} chunk(s)`
                            : ""}
                          <div className="mt-0.5 text-amber-800">{issue.reason}</div>
                        </div>
                        {issue.fixable ? (
                          <Button
                            size="sm"
                            variant="outline"
                            className="h-7 shrink-0 border-amber-300 bg-white text-amber-900"
                            onClick={() => fixIssue.mutate(issue)}
                            disabled={fixIssue.isPending}
                          >
                            {fixIssue.isPending ? <Spinner /> : <Wrench className="h-3.5 w-3.5" />}
                            Fix
                          </Button>
                        ) : null}
                      </div>
                    </li>
                  ))}
                </ul>
              )}
              <p className="text-[11px] text-slate-400">
                Source: {qaQuery.data.source || "fallback"}
                {qaQuery.data.model ? ` · ${qaQuery.data.model}` : ""}
                {qaQuery.data.confidence != null
                  ? ` · confidence ${qaQuery.data.confidence.toFixed(2)}`
                  : ""}
              </p>
            </div>
          ) : (
            <p className="text-sm text-slate-500">
              Optional LLM review of chunk sizes, heading-only chunks and page
              coverage. Suggestions never change source text automatically.
            </p>
          )}
        </CardContent>
      </Card>

      <div className="mt-5 grid gap-5 lg:grid-cols-12">
        <div className="lg:col-span-4">
          <Card className="sticky top-4">
            <CardHeader>
              <CardTitle>Parsed text</CardTitle>
            </CardHeader>
            <CardContent>
              {pageCount === 0 ? (
                <p className="text-sm text-slate-500">No pages available yet.</p>
              ) : (
                <>
                  <div className="mb-3 flex flex-wrap items-center gap-2">
                    <Button
                      variant="outline"
                      size="sm"
                      disabled={currentPage <= 1}
                      onClick={() => setSelectedPage((page) => Math.max(1, page - 1))}
                    >
                      <ChevronLeft className="h-4 w-4" />
                    </Button>
                    <input
                      className="input w-20"
                      type="number"
                      min={1}
                      max={pageCount}
                      value={pageJump}
                      onChange={(event) => setPageJump(event.target.value)}
                      onBlur={applyPageJump}
                      onKeyDown={(event) => {
                        if (event.key === "Enter") applyPageJump();
                      }}
                      aria-label="Page number"
                    />
                    <span className="text-xs text-slate-500">of {pageCount}</span>
                    <Button
                      variant="outline"
                      size="sm"
                      disabled={currentPage >= pageCount}
                      onClick={() => setSelectedPage((page) => Math.min(pageCount, page + 1))}
                    >
                      <ChevronRight className="h-4 w-4" />
                    </Button>
                  </div>
                  <div className="mb-3 flex max-h-24 flex-wrap gap-1 overflow-y-auto">
                    {pageWindow.map((pageNumber) => (
                      <button
                        key={pageNumber}
                        onClick={() => setSelectedPage(pageNumber)}
                        className={cn(
                          "rounded-md border px-2 py-1 text-xs font-medium",
                          currentPage === pageNumber
                            ? "border-teal-300 bg-teal-50 text-teal-800"
                            : "border-slate-200 bg-white text-slate-600 hover:bg-slate-50",
                        )}
                      >
                        p.{pageNumber}
                      </button>
                    ))}
                  </div>
                  {pageQuery.isLoading ? (
                    <div className="flex items-center gap-2 text-sm text-slate-500">
                      <Spinner /> Loading page…
                    </div>
                  ) : (
                    <pre className="max-h-[65vh] overflow-auto whitespace-pre-wrap rounded-md border border-slate-200 bg-slate-50 p-3 font-mono text-xs leading-relaxed text-slate-700">
                      {pageQuery.data?.text || ""}
                    </pre>
                  )}
                </>
              )}
            </CardContent>
          </Card>
        </div>

        <div className="lg:col-span-8">
          <div className="mb-3 flex items-center justify-between">
            <Tabs
              value={statusFilter}
              onValueChange={(value) => {
                setStatusFilter(value);
                setChunkOffset(0);
              }}
            >
              <TabsList>
                <TabsTrigger value="all">All ({counts.total.toLocaleString()})</TabsTrigger>
                <TabsTrigger value="pending">
                  Pending ({counts.pending.toLocaleString()})
                </TabsTrigger>
                <TabsTrigger value="accepted">
                  Accepted ({counts.accepted.toLocaleString()})
                </TabsTrigger>
                <TabsTrigger value="rejected">
                  Rejected ({counts.rejected.toLocaleString()})
                </TabsTrigger>
                <TabsTrigger value="deleted">
                  Archived ({counts.deleted.toLocaleString()})
                </TabsTrigger>
              </TabsList>
            </Tabs>
          </div>

          {chunksQuery.isLoading ? (
            <div className="flex items-center gap-2 text-sm text-slate-500">
              <Spinner /> Loading chunks…
            </div>
          ) : chunks.length === 0 ? (
            <div className="rounded-xl border border-dashed border-slate-300 bg-white/60 p-8 text-center text-sm text-slate-500">
              No chunks in this view.
            </div>
          ) : (
            <>
              <div className="space-y-3">
                {chunks.map((chunk) => {
                  const editing = editingId === chunk.id;
                  return (
                    <Card key={chunk.id}>
                      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2 pb-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <input
                            type="checkbox"
                            checked={selectedChunkIds.includes(chunk.id)}
                            onChange={() => toggleChunk(chunk.id)}
                            disabled={busy}
                            aria-label="Select chunk for merge"
                          />
                          <button
                            className="text-xs font-semibold text-teal-700 hover:underline"
                            onClick={() => setSelectedPage(chunk.page)}
                          >
                            p.{chunk.page}
                          </button>
                          <StatusBadge status={chunk.status} />
                          <StatusBadge status={chunk.indexStatus} />
                          {isTableChunk(chunk) && <Badge tone="info">TABLE</Badge>}
                          <NonEvidenceBadge chunk={chunk} />
                          {chunk.section && (
                            <Badge tone="neutral" className="max-w-56 truncate">
                              {chunk.section}
                            </Badge>
                          )}
                          <Badge tone={chunk.guidelineStatus === "draft" ? "draft" : "success"}>
                            {chunk.guidelineStatus}
                          </Badge>
                        </div>
                        <div className="flex items-center gap-1">
                          <Button asChild size="sm" variant="ghost">
                            <Link
                              to={`/w/${workspaceId}/documents/${documentId}/view?page=${chunk.page}&chunk=${chunk.id}`}
                            >
                              <Eye className="h-3.5 w-3.5" /> Locate
                            </Link>
                          </Button>
                        </div>
                      </CardHeader>
                      <CardContent>
                        {editing ? (
                          <div className="space-y-2">
                            <Textarea
                              value={editText}
                              onChange={(event) => setEditText(event.target.value)}
                              rows={7}
                              className="font-mono text-xs"
                            />
                            <div className="flex gap-2">
                              <Button
                                size="sm"
                                onClick={() =>
                                  chunkActions.saveText.mutate({
                                    id: chunk.id,
                                    text: editText,
                                  })
                                }
                                disabled={
                                  !editText.trim() ||
                                  chunkActions.saveText.isPending ||
                                  busy
                                }
                              >
                                Save text
                              </Button>
                              <Button size="sm" variant="outline" onClick={() => setEditingId(null)}>
                                Cancel
                              </Button>
                            </div>
                          </div>
                        ) : (
                          <div className="space-y-1">
                            {chunk.contextHeader ? (
                              <p className="text-[10px] font-medium uppercase tracking-wide text-slate-400">
                                {chunk.contextHeader}
                              </p>
                            ) : null}
                            {(chunk.semantic || chunk.semanticStatus) && (
                              <div className="rounded border border-sky-100 bg-sky-50 px-2 py-1 text-[11px] text-sky-900">
                                <div className="flex flex-wrap items-center gap-1.5">
                                  <span className="font-semibold">LLM meaning (semantic)</span>
                                  <Badge
                                    tone={
                                      chunk.semanticStatus === "failed"
                                        ? "danger"
                                        : chunk.semanticStatus === "done"
                                          ? "success"
                                          : "neutral"
                                    }
                                  >
                                    {chunk.semanticStatus || "pending"}
                                  </Badge>
                                  {chunk.population ? (
                                    <Badge tone="info">population: {chunk.population}</Badge>
                                  ) : null}
                                </div>
                                {chunk.semantic ? <div className="mt-0.5">{chunk.semantic}</div> : null}
                                {chunk.semanticError ? (
                                  <div className="mt-0.5 text-rose-700">{chunk.semanticError}</div>
                                ) : null}
                                <div className="mt-0.5 text-[10px] text-sky-700">
                                  Derived summary only; verbatim text below is the cited source.
                                </div>
                              </div>
                            )}
                            <p className="text-[10px] font-medium uppercase tracking-wide text-slate-400">
                              Verbatim text
                            </p>
                            <p className="whitespace-pre-wrap font-mono text-xs leading-relaxed text-slate-700">
                              {chunk.text}
                            </p>
                          </div>
                        )}
                        {!editing && (
                          <div className="mt-3">
                            <ChunkActions
                              busy={busy}
                              status={chunk.status}
                              onAccept={() =>
                                chunkActions.review.mutate({
                                  id: chunk.id,
                                  status: "accepted",
                                })
                              }
                              onReject={() =>
                                chunkActions.review.mutate({
                                  id: chunk.id,
                                  status: "rejected",
                                })
                              }
                              onReset={() =>
                                chunkActions.review.mutate({
                                  id: chunk.id,
                                  status: "pending",
                                })
                              }
                              onEdit={() => {
                                setEditingId(chunk.id);
                                setEditText(chunk.text);
                              }}
                              onDelete={
                                chunk.status === "deleted"
                                  ? undefined
                                  : () => {
                                      if (
                                        window.confirm(
                                          "Archive this chunk? It will be excluded from retrieval until restored.",
                                        )
                                      ) {
                                        chunkActions.remove.mutate(chunk.id);
                                      }
                                    }
                              }
                            />
                          </div>
                        )}
                      </CardContent>
                    </Card>
                  );
                })}
              </div>
              <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
                <span className="text-xs text-slate-500">
                  Showing {filteredTotal === 0 ? 0 : chunkOffset + 1}–
                  {Math.min(chunkOffset + chunkPageSize, filteredTotal)} of{" "}
                  {filteredTotal.toLocaleString()}
                </span>
                <div className="flex flex-wrap items-center gap-2">
                  <Button
                    variant="outline"
                    size="sm"
                    disabled={chunkOffset === 0 || chunksQuery.isFetching}
                    onClick={() => setChunkOffset(Math.max(0, chunkOffset - chunkPageSize))}
                  >
                    <ChevronLeft className="h-4 w-4" />
                  </Button>
                  <span className="text-xs text-slate-500">
                    Page {chunkPageIndex} of {chunkPageCount}
                  </span>
                  <Button
                    variant="outline"
                    size="sm"
                    disabled={
                      chunkOffset + chunkPageSize >= filteredTotal || chunksQuery.isFetching
                    }
                    onClick={() => setChunkOffset(chunkOffset + chunkPageSize)}
                  >
                    <ChevronRight className="h-4 w-4" />
                  </Button>
                  <select
                    className="input w-24"
                    value={chunkPageSize}
                    onChange={(event) => {
                      setChunkPageSize(Number(event.target.value));
                      setChunkOffset(0);
                    }}
                    aria-label="Chunks per page"
                  >
                    <option value={25}>25 / page</option>
                    <option value={50}>50 / page</option>
                    <option value={100}>100 / page</option>
                  </select>
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
