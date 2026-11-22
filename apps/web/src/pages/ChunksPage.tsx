import { useEffect, useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { ArrowLeft, Check, CheckCheck, Merge, Pencil, X, Zap } from "lucide-react";
import { get, patch, post } from "@/lib/api";
import type { Chunk, DocumentItem, DocumentPage, Job, PageResult } from "@/lib/types";
import { useJob } from "@/lib/useJob";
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

export function ChunksPage() {
  const { workspaceId, documentId } = useParams<{ workspaceId: string; documentId: string }>();
  const queryClient = useQueryClient();
  const [selectedPage, setSelectedPage] = useState<number | null>(null);
  const [selectedChunkIds, setSelectedChunkIds] = useState<string[]>([]);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editText, setEditText] = useState("");
  const [statusFilter, setStatusFilter] = useState("all");
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [error, setError] = useState("");

  const documentQuery = useQuery<DocumentItem>({
    queryKey: ["document", workspaceId, documentId],
    queryFn: () => get<DocumentItem>(`/workspaces/${workspaceId}/documents/${documentId}`),
    enabled: Boolean(workspaceId && documentId),
  });
  const pagesQuery = useQuery<DocumentPage[]>({
    queryKey: ["pages", workspaceId, documentId],
    queryFn: () => get<DocumentPage[]>(`/workspaces/${workspaceId}/documents/${documentId}/pages`),
    enabled: Boolean(workspaceId && documentId),
  });
  const chunksQuery = useQuery<PageResult<Chunk>>({
    queryKey: ["chunks", workspaceId, documentId],
    queryFn: () =>
      get<PageResult<Chunk>>(
        `/workspaces/${workspaceId}/chunks?documentId=${documentId}&limit=500`,
      ),
    enabled: Boolean(workspaceId && documentId),
  });

  const job = useJob(workspaceId, activeJobId);
  useEffect(() => {
    if (job.data?.status === "done") {
      toast.success("Index job completed");
      queryClient.invalidateQueries({ queryKey: ["chunks", workspaceId, documentId] });
      queryClient.invalidateQueries({ queryKey: ["document", workspaceId, documentId] });
      setActiveJobId(null);
    }
    if (job.data?.status === "failed") {
      toast.error(job.data.error || "Index job failed");
      setActiveJobId(null);
    }
  }, [job.data?.status, job.data?.error, queryClient, workspaceId, documentId]);

  const review = useMutation({
    mutationFn: ({ id, status }: { id: string; status: string }) =>
      patch<Chunk>(`/workspaces/${workspaceId}/chunks/${id}`, { status }),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["chunks", workspaceId, documentId] }),
    onError: (err) => setError(err instanceof Error ? err.message : "Review failed"),
  });

  const saveText = useMutation({
    mutationFn: ({ id, text }: { id: string; text: string }) =>
      patch<Chunk>(`/workspaces/${workspaceId}/chunks/${id}`, { text }),
    onSuccess: () => {
      setEditingId(null);
      queryClient.invalidateQueries({ queryKey: ["chunks", workspaceId, documentId] });
      toast.success("Chunk updated; it must be re-indexed");
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Update failed"),
  });

  const bulkAccept = useMutation({
    mutationFn: () =>
      post(`/workspaces/${workspaceId}/chunks/bulk-accept`, { documentId }),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["chunks", workspaceId, documentId] });
      toast.success("Pending chunks accepted");
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Bulk accept failed"),
  });

  const merge = useMutation({
    mutationFn: () => post(`/workspaces/${workspaceId}/chunks/merge`, { ids: selectedChunkIds }),
    onSuccess: () => {
      setSelectedChunkIds([]);
      queryClient.invalidateQueries({ queryKey: ["chunks", workspaceId, documentId] });
      toast.success("Chunks merged");
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Merge failed"),
  });

  const index = useMutation({
    mutationFn: () =>
      post<JobRef>(`/workspaces/${workspaceId}/documents/${documentId}/index`, {}),
    onSuccess: (ref) => setActiveJobId(ref.jobId),
    onError: (err) => setError(err instanceof Error ? err.message : "Indexing failed"),
  });

  const pages = pagesQuery.data || [];
  const chunks = chunksQuery.data?.items || [];
  const visibleChunks = useMemo(
    () => (statusFilter === "all" ? chunks : chunks.filter((c) => c.status === statusFilter)),
    [chunks, statusFilter],
  );
  const pageText = useMemo(() => {
    const page = pages.find((p) => p.page === selectedPage) || pages[0];
    return page?.text || "";
  }, [pages, selectedPage]);

  const counts = useMemo(
    () => ({
      total: chunks.length,
      pending: chunks.filter((c) => c.status === "pending").length,
      accepted: chunks.filter((c) => c.status === "accepted").length,
      rejected: chunks.filter((c) => c.status === "rejected").length,
    }),
    [chunks],
  );

  function toggleChunk(id: string) {
    setSelectedChunkIds((current) =>
      current.includes(id) ? current.filter((value) => value !== id) : [...current, id],
    );
  }

  return (
    <div>
      <PageHeader
        title="Chunk review"
        description={documentQuery.data?.fileName || "Review the extracted passages before indexing."}
        actions={
          <>
            <Button asChild variant="outline" size="sm">
              <Link to={`/w/${workspaceId}/documents`}>
                <ArrowLeft className="h-3.5 w-3.5" /> Documents
              </Link>
            </Button>
            <Button variant="outline" size="sm" onClick={() => bulkAccept.mutate()} disabled={!counts.pending}>
              <CheckCheck className="h-3.5 w-3.5" /> Accept all pending
            </Button>
            <Button
              variant="outline"
              size="sm"
              onClick={() => merge.mutate()}
              disabled={selectedChunkIds.length < 2}
            >
              <Merge className="h-3.5 w-3.5" /> Merge selected ({selectedChunkIds.length})
            </Button>
            <Button size="sm" onClick={() => index.mutate()} disabled={!counts.accepted || index.isPending}>
              {index.isPending ? <Spinner /> : <Zap className="h-3.5 w-3.5" />}
              Index accepted
            </Button>
          </>
        }
      />

      <ErrorText>{error}</ErrorText>
      {activeJobId && (
        <div className="mt-3 rounded-lg border border-sky-200 bg-sky-50 p-3">
          <div className="flex items-center justify-between text-xs font-medium text-sky-800">
            <span>{job.data?.message || "Indexing"} · {job.data?.type || "job"}</span>
            <span>{job.data?.progress ?? 0}%</span>
          </div>
          <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-sky-100">
            <div
              className="h-full rounded-full bg-sky-600 transition-all"
              style={{ width: `${job.data?.progress ?? 5}%` }}
            />
          </div>
        </div>
      )}

      <div className="mt-5 grid gap-4 sm:grid-cols-4">
        {[
          ["Total", counts.total],
          ["Pending", counts.pending],
          ["Accepted", counts.accepted],
          ["Rejected", counts.rejected],
        ].map(([label, value]) => (
          <Card key={String(label)}>
            <CardContent className="p-4">
              <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-400">{label}</div>
              <div className="mt-1 text-2xl font-bold text-slate-900">{value}</div>
            </CardContent>
          </Card>
        ))}
      </div>

      <div className="mt-5 grid gap-5 lg:grid-cols-12">
        <div className="lg:col-span-4">
          <Card className="sticky top-4">
            <CardHeader>
              <CardTitle>Source pages</CardTitle>
            </CardHeader>
            <CardContent>
              {pagesQuery.isLoading ? (
                <div className="flex items-center gap-2 text-sm text-slate-500">
                  <Spinner /> Loading pages…
                </div>
              ) : pages.length === 0 ? (
                <p className="text-sm text-slate-500">No pages available yet.</p>
              ) : (
                <>
                  <div className="mb-3 flex max-h-32 flex-wrap gap-1 overflow-y-auto">
                    {pages.map((page) => (
                      <button
                        key={page.id}
                        onClick={() => setSelectedPage(page.page)}
                        className={cn(
                          "rounded-md border px-2 py-1 text-xs font-medium",
                          (selectedPage || pages[0]?.page) === page.page
                            ? "border-teal-300 bg-teal-50 text-teal-800"
                            : "border-slate-200 bg-white text-slate-600 hover:bg-slate-50",
                        )}
                      >
                        p.{page.page}
                      </button>
                    ))}
                  </div>
                  <pre className="max-h-[65vh] overflow-auto whitespace-pre-wrap rounded-md border border-slate-200 bg-slate-50 p-3 font-mono text-xs leading-relaxed text-slate-700">
                    {pageText}
                  </pre>
                </>
              )}
            </CardContent>
          </Card>
        </div>

        <div className="lg:col-span-8">
          <div className="mb-3 flex items-center justify-between">
            <Tabs value={statusFilter} onValueChange={setStatusFilter}>
              <TabsList>
                <TabsTrigger value="all">All ({counts.total})</TabsTrigger>
                <TabsTrigger value="pending">Pending ({counts.pending})</TabsTrigger>
                <TabsTrigger value="accepted">Accepted ({counts.accepted})</TabsTrigger>
                <TabsTrigger value="rejected">Rejected ({counts.rejected})</TabsTrigger>
              </TabsList>
            </Tabs>
          </div>

          {chunksQuery.isLoading ? (
            <div className="flex items-center gap-2 text-sm text-slate-500">
              <Spinner /> Loading chunks…
            </div>
          ) : visibleChunks.length === 0 ? (
            <div className="rounded-xl border border-dashed border-slate-300 bg-white/60 p-8 text-center text-sm text-slate-500">
              No chunks in this view.
            </div>
          ) : (
            <div className="space-y-3">
              {visibleChunks.map((chunk) => {
                const editing = editingId === chunk.id;
                return (
                  <Card key={chunk.id}>
                    <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2 pb-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <input
                          type="checkbox"
                          checked={selectedChunkIds.includes(chunk.id)}
                          onChange={() => toggleChunk(chunk.id)}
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
                        {!editing && (
                          <Button
                            size="sm"
                            variant="ghost"
                            onClick={() => {
                              setEditingId(chunk.id);
                              setEditText(chunk.text);
                            }}
                          >
                            <Pencil className="h-3.5 w-3.5" /> Edit
                          </Button>
                        )}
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
                              onClick={() => saveText.mutate({ id: chunk.id, text: editText })}
                              disabled={!editText.trim() || saveText.isPending}
                            >
                              Save text
                            </Button>
                            <Button size="sm" variant="outline" onClick={() => setEditingId(null)}>
                              Cancel
                            </Button>
                          </div>
                        </div>
                      ) : (
                        <p className="whitespace-pre-wrap font-mono text-xs leading-relaxed text-slate-700">
                          {chunk.text}
                        </p>
                      )}
                      {!editing && (
                        <div className="mt-3 flex flex-wrap gap-2">
                          <Button
                            size="sm"
                            onClick={() => review.mutate({ id: chunk.id, status: "accepted" })}
                            disabled={chunk.status === "accepted"}
                          >
                            <Check className="h-3.5 w-3.5" /> Accept
                          </Button>
                          <Button
                            size="sm"
                            variant="danger"
                            onClick={() => review.mutate({ id: chunk.id, status: "rejected" })}
                            disabled={chunk.status === "rejected"}
                          >
                            <X className="h-3.5 w-3.5" /> Reject
                          </Button>
                          <Button
                            size="sm"
                            variant="ghost"
                            onClick={() => review.mutate({ id: chunk.id, status: "pending" })}
                          >
                            Reset
                          </Button>
                        </div>
                      )}
                    </CardContent>
                  </Card>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
