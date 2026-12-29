import { useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { Eye, FileText, ListChecks, Pencil, RefreshCw, Trash2, Upload, X, Zap } from "lucide-react";
import { del, get, patch, post, postForm } from "@/lib/api";
import type { DocumentItem, DocumentProfile, Job, PageResult } from "@/lib/types";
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

interface MetadataDraft {
  title: string;
  society: string;
  year: string;
  guidelineStatus: "final" | "draft";
  documentType: "guideline" | "local_policy";
  version: string;
  publicationDate: string;
}

function metadataDraft(document: DocumentItem): MetadataDraft {
  return {
    title: document.title || document.profileTitle || "",
    society: document.society || "",
    year: document.year ? String(document.year) : "",
    guidelineStatus: document.guidelineStatus,
    documentType: document.documentType || "guideline",
    version: document.version || "",
    publicationDate: document.publicationDate ? document.publicationDate.slice(0, 10) : "",
  };
}

function isDocumentBusy(document: DocumentItem): boolean {
  // Semantic enrichment is optional and non-blocking; only blocking jobs count.
  const job = document.activeJob;
  return (
    (job != null && (job.status === "queued" || job.status === "running")) ||
    BUSY_STATUSES.has(document.status)
  );
}

function activeSemanticJob(document: DocumentItem) {
  const job = document.semanticJob;
  if (job && (job.status === "queued" || job.status === "running")) return job;
  return null;
}

export function DocumentsPage() {
  const { workspaceId } = useParams<{ workspaceId: string }>();
  const queryClient = useQueryClient();
  const fileRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [society, setSociety] = useState("");
  const [year, setYear] = useState("");
  const [guidelineStatus, setGuidelineStatus] = useState<"final" | "draft">("final");
  const [documentType, setDocumentType] = useState<"guideline" | "local_policy">("guideline");
  const [version, setVersion] = useState("");
  const [publicationDate, setPublicationDate] = useState("");
  const [supersedes, setSupersedes] = useState("");
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [editingId, setEditingId] = useState<string | null>(null);
  const [metaDraft, setMetaDraft] = useState<MetadataDraft | null>(null);

  const { data, isLoading } = useQuery<PageResult<DocumentItem>>({
    queryKey: ["documents", workspaceId],
    queryFn: () => get<PageResult<DocumentItem>>(`/workspaces/${workspaceId}/documents?limit=100`),
    enabled: Boolean(workspaceId),
    refetchInterval: (query) => {
      const items = query.state.data?.items;
      return items?.some((item) => isDocumentBusy(item) || activeSemanticJob(item)) ? 1500 : false;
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
    if (jobStatus === "canceled") {
      toast.info("Background job canceled");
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
      form.append("documentType", documentType);
      if (version.trim()) form.append("version", version.trim());
      if (publicationDate) form.append("publicationDate", publicationDate);
      if (supersedes) form.append("supersedes", supersedes);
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
      setVersion("");
      setPublicationDate("");
      setSupersedes("");
      if (fileRef.current) fileRef.current.value = "";
      queryClient.invalidateQueries({ queryKey: ["documents", workspaceId] });
      toast.success("Uploaded. Parsing started.");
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

  const rechunk = useMutation({
    mutationFn: (documentId: string) =>
      post<JobRef>(`/workspaces/${workspaceId}/documents/${documentId}/chunk`, {}),
    onSuccess: (ref) => {
      setActiveJobId(ref.jobId);
      queryClient.invalidateQueries({ queryKey: ["documents", workspaceId] });
      toast.success("Rebuilding chunks with the saved plan");
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Rebuild failed"),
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

  const cancelJob = useMutation({
    mutationFn: ({ jobId }: { jobId: string; label: string }) =>
      post<Job>(`/workspaces/${workspaceId}/jobs/${jobId}/cancel`, {}),
    onSuccess: (_data, vars) => {
      toast.success(`${vars.label} canceled`);
      queryClient.invalidateQueries({ queryKey: ["documents", workspaceId] });
      queryClient.invalidateQueries({ queryKey: ["document", workspaceId] });
      queryClient.invalidateQueries({ queryKey: ["job", workspaceId] });
    },
    onError: (err) =>
      setError(err instanceof Error ? err.message : "Could not cancel the job"),
  });

  const editProfile = useQuery<DocumentProfile>({
    queryKey: ["document-profile", workspaceId, editingId],
    queryFn: () =>
      get<DocumentProfile>(`/workspaces/${workspaceId}/documents/${editingId}/profile`),
    enabled: Boolean(workspaceId && editingId),
    retry: false,
  });
  const suggested = editProfile.data?.metadata?.suggested;

  const saveMetadata = useMutation({
    mutationFn: (documentId: string) => {
      if (!metaDraft) throw new Error("No metadata draft");
      const body: Record<string, unknown> = {
        guidelineStatus: metaDraft.guidelineStatus,
        documentType: metaDraft.documentType,
      };
      if (metaDraft.title.trim()) body.title = metaDraft.title.trim();
      if (metaDraft.society.trim()) body.society = metaDraft.society.trim();
      if (metaDraft.year.trim()) body.year = Number(metaDraft.year);
      if (metaDraft.version.trim()) body.version = metaDraft.version.trim();
      if (metaDraft.publicationDate) {
        body.publicationDate = `${metaDraft.publicationDate}T00:00:00Z`;
      }
      return patch<DocumentItem>(`/workspaces/${workspaceId}/documents/${documentId}`, body);
    },
    onSuccess: () => {
      setEditingId(null);
      setMetaDraft(null);
      setError("");
      queryClient.invalidateQueries({ queryKey: ["documents", workspaceId] });
      toast.success("Metadata saved and copied to chunks");
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Metadata update failed"),
  });

  function startEditing(document: DocumentItem) {
    setEditingId(document.id);
    setMetaDraft(metadataDraft(document));
    setError("");
  }

  function updateDraft(values: Partial<MetadataDraft>) {
    setMetaDraft((current) => (current ? { ...current, ...values } : current));
  }

  return (
    <div>
      <PageHeader
        title="Documents"
        description="Upload guideline PDFs. Parse first, choose a chunking method, then review and index."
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
          <div className="mt-3 grid gap-4 md:grid-cols-12">
            <div className="md:col-span-3">
              <Label htmlFor="documentType">Document type</Label>
              <select
                id="documentType"
                className="input"
                value={documentType}
                onChange={(event) =>
                  setDocumentType(event.target.value as "guideline" | "local_policy")
                }
              >
                <option value="guideline">Guideline</option>
                <option value="local_policy">Local protocol</option>
              </select>
            </div>
            <div className="md:col-span-3">
              <Label htmlFor="version">Version</Label>
              <Input
                id="version"
                placeholder="2026.1"
                maxLength={60}
                value={version}
                onChange={(event) => setVersion(event.target.value)}
              />
            </div>
            <div className="md:col-span-3">
              <Label htmlFor="publicationDate">Publication date</Label>
              <Input
                id="publicationDate"
                type="date"
                value={publicationDate}
                onChange={(event) => setPublicationDate(event.target.value)}
              />
            </div>
            <div className="md:col-span-3">
              <Label htmlFor="supersedes">Supersedes</Label>
              <select
                id="supersedes"
                className="input"
                value={supersedes}
                onChange={(event) => setSupersedes(event.target.value)}
              >
                <option value="">Nothing</option>
                {(data?.items || [])
                  .filter((item) => !item.superseded && !item.supersededBy)
                  .map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.fileName}
                      {item.version ? ` · v${item.version}` : ""}
                    </option>
                  ))}
              </select>
            </div>
          </div>
          <div className="mt-4 flex items-center gap-3">
            <Button onClick={() => upload.mutate()} disabled={!file || upload.isPending}>
              {upload.isPending ? <Spinner /> : <Upload className="h-4 w-4" />}
              Upload, parse &amp; chunk
            </Button>
            <span className="text-xs text-slate-500">
              Draft guidelines are excluded from answers by default. Superseded versions stay
              stored but leave retrieval immediately.
            </span>
          </div>
          <div className="mt-3">
            <ErrorText>{error}</ErrorText>
          </div>
          {activeJobId && (
            <div className="mt-4 rounded-lg border border-sky-200 bg-sky-50 p-3">
              <div className="flex items-center justify-between gap-3 text-xs font-medium text-sky-800">
                <span className="truncate">
                  {job.data?.message || "Queued"} · {job.data?.type || "job"}
                </span>
                <span className="flex shrink-0 items-center gap-2">
                  <span>{job.data?.progress ?? 0}%</span>
                  {(!jobStatus || jobStatus === "queued" || jobStatus === "running") && (
                    <Button
                      size="sm"
                      variant="outline"
                      className="h-6 px-2 text-[11px]"
                      onClick={() =>
                        cancelJob.mutate({ jobId: activeJobId, label: "Background job" })
                      }
                      disabled={cancelJob.isPending}
                    >
                      <X className="h-3 w-3" /> Cancel
                    </Button>
                  )}
                </span>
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
            const semanticJob = activeSemanticJob(document);
            const stats = document.chunkStats;
            const indexing =
              document.activeJob?.type === "index" || document.status === "indexing";
            return (
              <Card key={document.id}>
                <CardHeader className="flex flex-row flex-wrap items-start justify-between gap-2">
                  <div className="flex items-start gap-3">
                    <FileText className="mt-0.5 h-5 w-5 text-slate-400" />
                    <div>
                      <CardTitle className="text-base">
                        {document.title || document.profileTitle || document.fileName}
                      </CardTitle>
                      {(document.title || document.profileTitle) &&
                        (document.title || document.profileTitle) !== document.fileName && (
                          <div className="mt-0.5 text-xs text-slate-400">{document.fileName}</div>
                        )}
                      <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-slate-500">
                        <StatusBadge status={document.status} />
                        {document.society && <span>{document.society}</span>}
                        {document.year && <span>{document.year}</span>}
                        <Badge tone={document.guidelineStatus === "draft" ? "draft" : "success"}>
                          {document.guidelineStatus}
                        </Badge>
                        {document.documentType === "local_policy" && (
                          <Badge tone="warning">local policy</Badge>
                        )}
                        {document.version && <span>v{document.version}</span>}
                        {document.publicationDate && (
                          <span>pub. {formatDate(document.publicationDate)}</span>
                        )}
                        {(document.superseded || document.supersededBy) && (
                          <Badge tone="danger">superseded</Badge>
                        )}
                        {document.pageCount != null && <span>{document.pageCount} pages</span>}
                        <span>{formatBytes(document.size)}</span>
                        {stats && (
                          <span>
                            {stats.total.toLocaleString()} chunks ·{" "}
                            {stats.acceptedIndexed.toLocaleString()} indexed
                            {stats.toIndex > 0
                              ? ` · ${stats.toIndex.toLocaleString()} to index`
                              : ""}
                            {stats.excluded > 0
                              ? ` · ${stats.excluded.toLocaleString()} excluded/non-evidence`
                              : ""}
                            {stats.parents > 0
                              ? ` · ${stats.parents.toLocaleString()} parent units`
                              : ""}
                          </span>
                        )}
                        <Badge tone="info">
                          chunker: {document.chunkerStrategy || "structure_v3"}
                        </Badge>
                        {document.pageByPage && (
                          <Badge tone="info" title="Each chunk is cut page-by-page">
                            page-by-page
                          </Badge>
                        )}
                        {document.planSource && (
                          <span title={document.planError || undefined}>
                            <Badge
                              tone={
                                document.planSource === "llm"
                                  ? "success"
                                  : document.planSource === "manual"
                                    ? "info"
                                    : "warning"
                              }
                            >
                              profile: {document.planSource}
                            </Badge>
                          </span>
                        )}
                      </div>
                    </div>
                  </div>
                  <div className="text-right text-[11px] text-slate-400">
                    {formatDate(document.createdAt)}
                  </div>
                </CardHeader>
                {editingId === document.id && metaDraft && (
                  <CardContent className="border-t border-slate-200">
                    <div className="grid gap-3 md:grid-cols-12">
                      <div className="md:col-span-12">
                        <Label htmlFor={`title-${document.id}`}>Title</Label>
                        <Input
                          id={`title-${document.id}`}
                          value={metaDraft.title}
                          onChange={(event) => updateDraft({ title: event.target.value })}
                        />
                      </div>
                      <div className="md:col-span-4">
                        <Label htmlFor={`society-${document.id}`}>Society / publisher</Label>
                        <Input
                          id={`society-${document.id}`}
                          value={metaDraft.society}
                          onChange={(event) => updateDraft({ society: event.target.value })}
                        />
                      </div>
                      <div className="md:col-span-2">
                        <Label htmlFor={`year-${document.id}`}>Year</Label>
                        <Input
                          id={`year-${document.id}`}
                          type="number"
                          min={1900}
                          max={2200}
                          value={metaDraft.year}
                          onChange={(event) => updateDraft({ year: event.target.value })}
                        />
                      </div>
                      <div className="md:col-span-2">
                        <Label htmlFor={`status-${document.id}`}>Status</Label>
                        <select
                          id={`status-${document.id}`}
                          className="input"
                          value={metaDraft.guidelineStatus}
                          onChange={(event) =>
                            updateDraft({
                              guidelineStatus: event.target.value as "final" | "draft",
                            })
                          }
                        >
                          <option value="final">Final</option>
                          <option value="draft">Draft</option>
                        </select>
                      </div>
                      <div className="md:col-span-2">
                        <Label htmlFor={`type-${document.id}`}>Document type</Label>
                        <select
                          id={`type-${document.id}`}
                          className="input"
                          value={metaDraft.documentType}
                          onChange={(event) =>
                            updateDraft({
                              documentType: event.target.value as
                                | "guideline"
                                | "local_policy",
                            })
                          }
                        >
                          <option value="guideline">Guideline</option>
                          <option value="local_policy">Local protocol</option>
                        </select>
                      </div>
                      <div className="md:col-span-2">
                        <Label htmlFor={`version-${document.id}`}>Version</Label>
                        <Input
                          id={`version-${document.id}`}
                          maxLength={60}
                          value={metaDraft.version}
                          onChange={(event) => updateDraft({ version: event.target.value })}
                        />
                      </div>
                      <div className="md:col-span-3">
                        <Label htmlFor={`pubdate-${document.id}`}>Publication date</Label>
                        <Input
                          id={`pubdate-${document.id}`}
                          type="date"
                          value={metaDraft.publicationDate}
                          onChange={(event) =>
                            updateDraft({ publicationDate: event.target.value })
                          }
                        />
                      </div>
                    </div>
                    <div className="mt-3 flex flex-wrap items-center gap-2">
                      <Button
                        size="sm"
                        onClick={() => saveMetadata.mutate(document.id)}
                        disabled={saveMetadata.isPending}
                      >
                        Save metadata
                      </Button>
                      <Button
                        size="sm"
                        variant="outline"
                        onClick={() => {
                          setEditingId(null);
                          setMetaDraft(null);
                        }}
                      >
                        Cancel
                      </Button>
                      {suggested && (suggested.society || suggested.year) && (
                        <Button
                          size="sm"
                          variant="ghost"
                          onClick={() =>
                            updateDraft({
                              society: suggested.society || metaDraft.society,
                              year: suggested.year ? String(suggested.year) : metaDraft.year,
                            })
                          }
                        >
                          Use profile suggestions
                          {suggested.society ? ` · ${suggested.society}` : ""}
                          {suggested.year ? ` · ${suggested.year}` : ""}
                        </Button>
                      )}
                      <span className="text-xs text-slate-500">
                        Saved values update citations and retrieval filters immediately.
                      </span>
                    </div>
                  </CardContent>
                )}
                {document.indexError && (
                  <CardContent className="pb-0">
                    <div className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
                      <span className="font-semibold">
                        {document.indexErrorRetryable
                          ? "Indexing stopped because the embedding provider was unavailable."
                          : "Indexing failed."}
                      </span>{" "}
                      {document.indexError}
                    </div>
                  </CardContent>
                )}
                {document.planSource === "fallback" && document.planError && (
                  <CardContent className="pb-0">
                    <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-800">
                      <span className="font-semibold">Chunk plan used the deterministic fallback.</span>{" "}
                      {document.planError}
                      <Link
                        to={`/w/${workspaceId}/documents/${document.id}/plan`}
                        className="ml-1 font-semibold underline"
                      >
                        Re-profile
                      </Link>
                    </div>
                  </CardContent>
                )}
                {busy && (
                  <CardContent className="pb-0">
                    <div className="rounded-lg border border-sky-200 bg-sky-50 p-3">
                      <div className="flex items-center justify-between gap-3 text-xs font-medium text-sky-800">
                        <span className="truncate">
                          {document.activeJob?.message ||
                            (document.status === "indexing" ? "Indexing…" : "Processing…")}{" "}
                          · {document.activeJob?.type || document.status}
                        </span>
                        <span className="flex shrink-0 items-center gap-2">
                          <span>{document.activeJob?.progress ?? 0}%</span>
                          {document.activeJob && (
                            <Button
                              size="sm"
                              variant="outline"
                              className="h-6 px-2 text-[11px]"
                              onClick={() =>
                                cancelJob.mutate({
                                  jobId: document.activeJob!.id,
                                  label: "Background job",
                                })
                              }
                              disabled={cancelJob.isPending}
                            >
                              <X className="h-3 w-3" /> Cancel
                            </Button>
                          )}
                        </span>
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
                {semanticJob && (
                  <CardContent className="pb-0">
                    <div className="rounded-lg border border-sky-200 bg-sky-50 p-3">
                      <div className="flex items-center justify-between gap-3 text-xs font-medium text-sky-800">
                        <span className="truncate">
                          {semanticJob.message || "Semantic enrichment"} ·{" "}
                          {semanticJob.type || "semantic"}
                        </span>
                        <span className="flex shrink-0 items-center gap-2">
                          <span>{semanticJob.progress ?? 0}%</span>
                          <Button
                            size="sm"
                            variant="outline"
                            className="h-6 px-2 text-[11px]"
                            onClick={() =>
                              cancelJob.mutate({
                                jobId: semanticJob.id,
                                label: "Semantic enrichment",
                              })
                            }
                            disabled={cancelJob.isPending}
                          >
                            <X className="h-3 w-3" />{" "}
                            {cancelJob.isPending ? "Canceling…" : "Cancel"}
                          </Button>
                        </span>
                      </div>
                      <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-sky-100">
                        <div
                          className="h-full rounded-full bg-sky-600 transition-all"
                          style={{ width: `${semanticJob.progress ?? 5}%` }}
                        />
                      </div>
                      <p className="mt-1.5 text-[11px] text-sky-700">
                        Optional LLM chunk summaries — non-blocking; you can review, profile, or index while it runs.
                      </p>
                    </div>
                  </CardContent>
                )}
                <CardContent className="flex flex-wrap items-center gap-2">
                  {!busy && !document.superseded && !document.supersededBy &&
                    !document.indexError &&
                    (document.status === "uploaded" || document.status === "failed") && (
                    <Button size="sm" onClick={() => parse.mutate(document.id)} disabled={parse.isPending}>
                      <Zap className="h-3.5 w-3.5" /> Parse document
                    </Button>
                  )}
                  {!busy && document.indexError && !document.superseded && !document.supersededBy && (
                    <Button size="sm" onClick={() => index.mutate(document.id)} disabled={index.isPending}>
                      <Zap className="h-3.5 w-3.5" /> Retry indexing
                    </Button>
                  )}
                  {!busy && document.status === "parsed" && !document.superseded && !document.supersededBy && (
                    <>
                      <Button asChild size="sm">
                        <Link to={`/w/${workspaceId}/documents/${document.id}/plan`}>
                          <ListChecks className="h-3.5 w-3.5" /> Choose chunking method
                        </Link>
                      </Button>
                      <Button asChild size="sm" variant="outline">
                        <Link to={`/w/${workspaceId}/documents/${document.id}/view`}>
                          <Eye className="h-3.5 w-3.5" /> View source
                        </Link>
                      </Button>
                    </>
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
                          <ListChecks className="h-3.5 w-3.5" /> Profile &amp; exclusions
                        </Link>
                      </Button>
                      <Button
                        size="sm"
                        variant="outline"
                        onClick={() => rechunk.mutate(document.id)}
                        disabled={rechunk.isPending}
                        title="Re-split stored pages with the saved plan and drop duplicate table fragments"
                      >
                        <RefreshCw className="h-3.5 w-3.5" /> Rebuild chunks
                      </Button>
                      {stats && stats.toIndex > 0 &&
                        !document.superseded && !document.supersededBy && (
                        <Button
                          size="sm"
                          variant="outline"
                          onClick={() => index.mutate(document.id)}
                          disabled={index.isPending}
                        >
                          <Zap className="h-3.5 w-3.5" /> Index accepted chunks ({stats.toIndex})
                        </Button>
                      )}
                      {stats && stats.toIndex === 0 && stats.acceptedIndexed > 0 && (
                        <Badge tone="success">All evidence chunks indexed</Badge>
                      )}
                      {stats && stats.pending > 0 && (
                        <Badge tone="warning">
                          {stats.pending.toLocaleString()} awaiting review
                        </Badge>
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
                    variant="outline"
                    disabled={busy}
                    onClick={() => startEditing(document)}
                  >
                    <Pencil className="h-3.5 w-3.5" /> Metadata
                  </Button>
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
