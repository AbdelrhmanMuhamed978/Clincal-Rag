import { useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { Eye, FileText, ListChecks, RefreshCw, Trash2, Upload, Zap } from "lucide-react";
import { del, get, post, postForm } from "@/lib/api";
import type { DocumentItem, Job, PageResult } from "@/lib/types";
import { useJob } from "@/lib/useJob";
import { PageHeader } from "@/components/PageHeader";
import { Button } from "@/components/ui/button";
import { Badge, StatusBadge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ErrorText, Spinner } from "@/components/ui/feedback";
import { formatBytes, formatDate } from "@/lib/utils";

interface JobRef {
  jobId: string;
}

const BUSY_STATUSES = new Set(["parsing", "chunking", "indexing"]);

function isDocumentBusy(document: DocumentItem): boolean {
  const job = document.activeJob;
  return (
    (job != null && (job.status === "queued" || job.status === "running")) ||
    BUSY_STATUSES.has(document.status)
  );
}

export function DocumentsPage() {
  const { workspaceId } = useParams<{ workspaceId: string }>();
  const queryClient = useQueryClient();
  const fileRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [society, setSociety] = useState("");
  const [year, setYear] = useState("");
  const [guidelineStatus, setGuidelineStatus] = useState<"final" | "draft">("final");
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [error, setError] = useState("");

  const { data, isLoading } = useQuery<PageResult<DocumentItem>>({
    queryKey: ["documents", workspaceId],
    queryFn: () => get<PageResult<DocumentItem>>(`/workspaces/${workspaceId}/documents?limit=100`),
    enabled: Boolean(workspaceId),
    refetchInterval: (query) => {
      const items = query.state.data?.items;
      return items?.some(isDocumentBusy) ? 1500 : false;
    },
  });

  const job = useJob(workspaceId, activeJobId);
  const jobStatus = job.data?.status;

  useEffect(() => {
    if (jobStatus === "done") {
      toast.success("Background job completed");
      queryClient.invalidateQueries({ queryKey: ["documents", workspaceId] });
      setActiveJobId(null);
    }
    if (jobStatus === "failed") {
      toast.error(job.data?.error || "Background job failed");
      queryClient.invalidateQueries({ queryKey: ["documents", workspaceId] });
      setActiveJobId(null);
    }
  }, [jobStatus, job.data?.error, queryClient, workspaceId]);

  const upload = useMutation({
    mutationFn: async () => {
      if (!file) throw new Error("Choose a PDF first");
      const form = new FormData();
      form.append("file", file);
      if (society) form.append("society", society);
      if (year) form.append("year", year);
      form.append("guidelineStatus", guidelineStatus);
      const document = await postForm<DocumentItem>(
        `/workspaces/${workspaceId}/documents`,
        form,
      );
      const jobRef = await post<JobRef>(
        `/workspaces/${workspaceId}/documents/${document.id}/parse`,
        {},
      );
      return { document, jobRef };
    },
    onSuccess: ({ jobRef }) => {
      setActiveJobId(jobRef.jobId);
      setFile(null);
      if (fileRef.current) fileRef.current.value = "";
      queryClient.invalidateQueries({ queryKey: ["documents", workspaceId] });
      toast.success("Uploaded. Parsing and chunking started.");
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Upload failed"),
  });

  const parse = useMutation({
    mutationFn: (documentId: string) =>
      post<JobRef>(`/workspaces/${workspaceId}/documents/${documentId}/parse`, {}),
    onSuccess: (ref) => {
      setActiveJobId(ref.jobId);
      queryClient.invalidateQueries({ queryKey: ["documents", workspaceId] });
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Parse failed"),
  });

  const index = useMutation({
    mutationFn: (documentId: string) =>
      post<JobRef>(`/workspaces/${workspaceId}/documents/${documentId}/index`, {}),
    onSuccess: (ref) => {
      setActiveJobId(ref.jobId);
      queryClient.invalidateQueries({ queryKey: ["documents", workspaceId] });
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Indexing failed"),
  });

  const remove = useMutation({
    mutationFn: (documentId: string) =>
      del(`/workspaces/${workspaceId}/documents/${documentId}`),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["documents", workspaceId] });
      toast.success("Document deleted");
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Delete failed"),
  });

  return (
    <div>
      <PageHeader
        title="Documents"
        description="Upload guideline PDFs. Parsing, chunking and embedding run as background jobs."
        actions={
          <Button
            variant="outline"
            size="sm"
            onClick={() => queryClient.invalidateQueries({ queryKey: ["documents", workspaceId] })}
          >
            <RefreshCw className="h-3.5 w-3.5" /> Refresh
          </Button>
        }
      />

      <Card className="mb-6">
        <CardHeader>
          <CardTitle>Upload a guideline</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="grid gap-4 md:grid-cols-12">
            <div className="md:col-span-5">
              <Label htmlFor="file">PDF file (max 50 MB)</Label>
              <Input
                id="file"
                ref={fileRef}
                type="file"
                accept="application/pdf"
                onChange={(event) => setFile(event.target.files?.[0] || null)}
              />
            </div>
            <div className="md:col-span-3">
              <Label htmlFor="society">Society / publisher</Label>
              <Input
                id="society"
                placeholder="SCCM"
                value={society}
                onChange={(event) => setSociety(event.target.value)}
              />
            </div>
            <div className="md:col-span-2">
              <Label htmlFor="year">Year</Label>
              <Input
                id="year"
                type="number"
                min={1900}
                max={2200}
                placeholder="2026"
                value={year}
                onChange={(event) => setYear(event.target.value)}
              />
            </div>
            <div className="md:col-span-2">
              <Label htmlFor="status">Status</Label>
              <select
                id="status"
                className="input"
                value={guidelineStatus}
                onChange={(event) => setGuidelineStatus(event.target.value as "final" | "draft")}
              >
                <option value="final">Final</option>
                <option value="draft">Draft</option>
              </select>
            </div>
          </div>
          <div className="mt-4 flex items-center gap-3">
            <Button onClick={() => upload.mutate()} disabled={!file || upload.isPending}>
              {upload.isPending ? <Spinner /> : <Upload className="h-4 w-4" />}
              Upload, parse &amp; chunk
            </Button>
            <span className="text-xs text-slate-500">
              Draft guidelines are excluded from answers by default.
            </span>
          </div>
          <div className="mt-3">
            <ErrorText>{error}</ErrorText>
          </div>
          {activeJobId && (
            <div className="mt-4 rounded-lg border border-sky-200 bg-sky-50 p-3">
              <div className="flex items-center justify-between text-xs font-medium text-sky-800">
                <span>{job.data?.message || "Queued"} · {job.data?.type || "job"}</span>
                <span>{job.data?.progress ?? 0}%</span>
              </div>
              <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-sky-100">
                <div
                  className="h-full rounded-full bg-sky-600 transition-all"
                  style={{ width: `${job.data?.progress ?? 5}%` }}
                />
              </div>
              {job.data?.error && <p className="mt-2 text-xs text-rose-700">{job.data.error}</p>}
            </div>
          )}
        </CardContent>
      </Card>

      {isLoading ? (
        <div className="flex items-center gap-2 text-sm text-slate-500">
          <Spinner /> Loading documents…
        </div>
      ) : (
        <div className="grid gap-4">
          {(data?.items || []).map((document) => {
            const busy = isDocumentBusy(document);
            const stats = document.chunkStats;
            const indexing =
              document.activeJob?.type === "index" || document.status === "indexing";
            return (
              <Card key={document.id}>
                <CardHeader className="flex flex-row flex-wrap items-start justify-between gap-2">
                  <div className="flex items-start gap-3">
                    <FileText className="mt-0.5 h-5 w-5 text-slate-400" />
                    <div>
                      <CardTitle className="text-base">{document.fileName}</CardTitle>
                      <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-slate-500">
                        <StatusBadge status={document.status} />
                        {document.society && <span>{document.society}</span>}
                        {document.year && <span>{document.year}</span>}
                        <Badge tone={document.guidelineStatus === "draft" ? "draft" : "success"}>
                          {document.guidelineStatus}
                        </Badge>
                        {document.pageCount != null && <span>{document.pageCount} pages</span>}
                        <span>{formatBytes(document.size)}</span>
                        {stats && (
                          <span>
                            {stats.total.toLocaleString()} chunks ·{" "}
                            {stats.acceptedIndexed.toLocaleString()} indexed
                            {stats.acceptedNotIndexed > 0
                              ? ` · ${stats.acceptedNotIndexed.toLocaleString()} to index`
                              : ""}
                          </span>
                        )}
                        {document.planSource && (
                          <Badge tone={document.planSource === "llm" ? "success" : "neutral"}>
                            plan: {document.planSource}
                          </Badge>
                        )}
                      </div>
                    </div>
                  </div>
                  <div className="text-right text-[11px] text-slate-400">
                    {formatDate(document.createdAt)}
                  </div>
                </CardHeader>
                {busy && (
                  <CardContent className="pb-0">
                    <div className="rounded-lg border border-sky-200 bg-sky-50 p-3">
                      <div className="flex items-center justify-between gap-3 text-xs font-medium text-sky-800">
                        <span className="truncate">
                          {document.activeJob?.message ||
                            (document.status === "indexing" ? "Indexing…" : "Processing…")}{" "}
                          · {document.activeJob?.type || document.status}
                        </span>
                        <span>{document.activeJob?.progress ?? 0}%</span>
                      </div>
                      <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-sky-100">
                        <div
                          className="h-full rounded-full bg-sky-600 transition-all"
                          style={{ width: `${document.activeJob?.progress ?? 5}%` }}
                        />
                      </div>
                    </div>
                  </CardContent>
                )}
                <CardContent className="flex flex-wrap items-center gap-2">
                  {!busy && (document.status === "uploaded" || document.status === "failed") && (
                    <Button size="sm" onClick={() => parse.mutate(document.id)} disabled={parse.isPending}>
                      <Zap className="h-3.5 w-3.5" /> Parse &amp; chunk
                    </Button>
                  )}
                  {!busy && (document.status === "review" || document.status === "indexed") && (
                    <>
                      <Button asChild size="sm" variant="outline">
                        <Link to={`/w/${workspaceId}/documents/${document.id}/chunks`}>
                          Review chunks
                        </Link>
                      </Button>
                      <Button asChild size="sm" variant="outline">
                        <Link to={`/w/${workspaceId}/documents/${document.id}/view`}>
                          <Eye className="h-3.5 w-3.5" /> View source
                        </Link>
                      </Button>
                      <Button asChild size="sm" variant="outline">
                        <Link to={`/w/${workspaceId}/documents/${document.id}/plan`}>
                          <ListChecks className="h-3.5 w-3.5" /> Chunking plan
                        </Link>
                      </Button>
                      {(!stats || stats.acceptedNotIndexed > 0) && (
                        <Button
                          size="sm"
                          variant="outline"
                          onClick={() => index.mutate(document.id)}
                          disabled={index.isPending}
                        >
                          <Zap className="h-3.5 w-3.5" /> Index accepted chunks
                        </Button>
                      )}
                      {stats && stats.acceptedNotIndexed === 0 && (
                        <Badge tone="success">All accepted chunks indexed</Badge>
                      )}
                    </>
                  )}
                  {busy && (
                    <>
                      <Button size="sm" variant="outline" disabled>
                        Review chunks
                      </Button>
                      <Button size="sm" variant="outline" disabled>
                        <Zap className="h-3.5 w-3.5" /> {indexing ? "Indexing…" : "Processing…"}
                      </Button>
                    </>
                  )}
                  <Button
                    size="sm"
                    variant="danger"
                    disabled={busy || remove.isPending}
                    onClick={() => {
                      if (window.confirm(`Delete ${document.fileName} and its chunks?`)) {
                        remove.mutate(document.id);
                      }
                    }}
                  >
                    <Trash2 className="h-3.5 w-3.5" /> Delete
                  </Button>
                </CardContent>
              </Card>
            );
          })}
          {data?.items.length === 0 && (
            <div className="rounded-xl border border-dashed border-slate-300 bg-white/60 p-8 text-center">
              <p className="text-sm font-medium text-slate-700">No documents yet</p>
              <p className="mt-1 text-sm text-slate-500">
                Upload a PDF above to start the parse → review → index workflow.
              </p>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
