import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import {
  AlertTriangle,
  ArrowLeft,
  Check,
  FileText,
  ListChecks,
  Lock,
  RefreshCw,
  Save,
  Scissors,
} from "lucide-react";
import { get, patch, post } from "@/lib/api";
import type { DocumentItem, DocumentProfile, DocumentProfileUpdate } from "@/lib/types";
import { useJob } from "@/lib/useJob";
import { PageHeader } from "@/components/PageHeader";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { ErrorText, Spinner } from "@/components/ui/feedback";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";

interface JobRef {
  jobId: string;
}

const GRADE_SYSTEM_OPTIONS = ["idsa", "kdigo", "ssc", "esc", "grade", "nice", "generic"];

function parseExcluded(value: string): number[] {
  return Array.from(
    new Set(
      value
        .split(/[,\s]+/)
        .map((item) => Number.parseInt(item, 10))
        .filter((item) => Number.isFinite(item) && item > 0),
    ),
  ).sort((a, b) => a - b);
}

function FixedRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center justify-between gap-3 border-b border-slate-100 py-1.5 text-sm last:border-b-0">
      <span className="text-slate-500">{label}</span>
      <span className="font-mono text-xs font-medium text-slate-800">{value}</span>
    </div>
  );
}

export function DocumentPlanPage() {
  const { workspaceId, documentId } = useParams<{
    workspaceId: string;
    documentId: string;
  }>();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [title, setTitle] = useState("");
  const [society, setSociety] = useState("");
  const [year, setYear] = useState("");
  const [scope, setScope] = useState("");
  const [excluded, setExcluded] = useState("");
  const [gradeSystem, setGradeSystem] = useState("");
  const [notes, setNotes] = useState("");
  const [pageByPage, setPageByPage] = useState(false);
  const [chunkerStrategy, setChunkerStrategy] = useState<
    "structure_v3" | "whole_page" | "related_pages" | "tokenizer"
  >("structure_v3");
  const [error, setError] = useState("");

  const documentQuery = useQuery<DocumentItem>({
    queryKey: ["document", workspaceId, documentId],
    queryFn: () => get<DocumentItem>(`/workspaces/${workspaceId}/documents/${documentId}`),
    enabled: Boolean(workspaceId && documentId),
    refetchInterval: (query) => {
      const document = query.state.data;
      const job = document?.activeJob;
      return job && (job.status === "queued" || job.status === "running")
        ? 1500
        : false;
    },
  });
  const document = documentQuery.data;

  const profileQuery = useQuery<DocumentProfile>({
    queryKey: ["profile", workspaceId, documentId],
    queryFn: () =>
      get<DocumentProfile>(`/workspaces/${workspaceId}/documents/${documentId}/profile`),
    enabled: Boolean(workspaceId && documentId),
    retry: false,
  });
  const profile = profileQuery.data;

  const effectiveJobId = activeJobId || document?.activeJob?.id || null;
  const job = useJob(workspaceId, effectiveJobId);

  useEffect(() => {
    if (!profile) return;
    const suggested = profile.metadata.suggested || {};
    setTitle(document?.title || suggested.title || profile.metadata.title || "");
    setSociety(document?.society || suggested.society || "");
    setYear(
      document?.year
        ? String(document.year)
        : suggested.year
          ? String(suggested.year)
          : "",
    );
    setScope(profile.documentScope || "");
    setExcluded((profile.plan.excludePages || []).join(", "));
    setGradeSystem(profile.plan.gradeSystem || "");
    setNotes(profile.plan.notes || "");
    setPageByPage(Boolean(profile.plan.pageByPage));
    const method = profile.plan.chunkerStrategy;
    setChunkerStrategy(
      method === "whole_page" || method === "related_pages" || method === "tokenizer"
        ? method
        : "structure_v3",
    );
  }, [profile, document]);

  useEffect(() => {
    if (job.data?.status === "done") {
      queryClient.invalidateQueries({ queryKey: ["profile", workspaceId, documentId] });
      queryClient.invalidateQueries({ queryKey: ["document", workspaceId, documentId] });
      queryClient.invalidateQueries({ queryKey: ["documents", workspaceId] });
      toast.success(
        job.data.type === "chunk"
          ? "Chunks rebuilt with deterministic chunker"
          : "Document profile ready",
      );
      setActiveJobId(null);
      if (job.data.type === "chunk") {
        navigate(`/w/${workspaceId}/documents/${documentId}/chunks`);
      }
    }
    if (job.data?.status === "failed") {
      toast.error(job.data.error || "Profile job failed");
      setActiveJobId(null);
    }
    if (job.data?.status === "canceled") {
      toast.info("Job canceled");
      queryClient.invalidateQueries({ queryKey: ["profile", workspaceId, documentId] });
      queryClient.invalidateQueries({ queryKey: ["document", workspaceId, documentId] });
      queryClient.invalidateQueries({ queryKey: ["documents", workspaceId] });
      setActiveJobId(null);
    }
  }, [
    job.data?.status,
    job.data?.type,
    job.data?.error,
    queryClient,
    workspaceId,
    documentId,
    navigate,
  ]);

  const profileMutation = useMutation({
    mutationFn: () =>
      post<JobRef>(`/workspaces/${workspaceId}/documents/${documentId}/profile`, {}),
    onSuccess: (ref) => setActiveJobId(ref.jobId),
    onError: (err) => setError(err instanceof Error ? err.message : "Profile failed"),
  });

  const profilePayload = (): DocumentProfileUpdate => ({
    title: title.trim(),
    society: society.trim(),
    year: year.trim() ? Number(year) : null,
    documentScope: scope.trim(),
    excludePages: parseExcluded(excluded),
    gradeSystem: gradeSystem || "",
    notes,
    pageByPage,
    chunkerStrategy,
  });

  const saveMutation = useMutation({
    mutationFn: () =>
      patch<DocumentProfile>(
        `/workspaces/${workspaceId}/documents/${documentId}/profile`,
        profilePayload(),
      ),
    onSuccess: () => {
      setError("");
      toast.success("Profile saved");
      queryClient.invalidateQueries({ queryKey: ["profile", workspaceId, documentId] });
      queryClient.invalidateQueries({ queryKey: ["document", workspaceId, documentId] });
      queryClient.invalidateQueries({ queryKey: ["documents", workspaceId] });
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Could not save the profile"),
  });

  const chunkMutation = useMutation({
    mutationFn: async () => {
      await patch<DocumentProfile>(
        `/workspaces/${workspaceId}/documents/${documentId}/profile`,
        profilePayload(),
      );
      return post<JobRef>(`/workspaces/${workspaceId}/documents/${documentId}/chunk`, {});
    },
    onSuccess: (ref) => setActiveJobId(ref.jobId),
    onError: (err) => setError(err instanceof Error ? err.message : "Could not rebuild chunks"),
  });

  const suggested = useMemo(() => profile?.metadata.suggested || {}, [profile]);
  const canApplySuggested = Boolean(suggested.title || suggested.society || suggested.year);
  const busy = Boolean(activeJobId) || Boolean(document?.activeJob);
  const planSource = profile?.planSource || document?.planSource || "none";
  const parsedTitle =
    document?.title || suggested.title || profile?.metadata.title || document?.fileName || "";
  const targetTokens = profile?.plan.targetTokens ?? 220;
  const maxTokens = profile?.plan.maxTokens ?? 500;
  const headerContent = profile?.plan.embeddingHeaderContent || "basic";
  const parentExpansion = profile?.plan.parentExpansion ?? false;

  function applySuggested() {
    if (suggested.title) setTitle(suggested.title);
    if (suggested.society) setSociety(suggested.society);
    if (suggested.year) setYear(String(suggested.year));
  }

  return (
    <div>
      <PageHeader
        title="Document profile & chunking"
        description={document?.fileName || "Profile metadata/exclusions; chunking is deterministic structure_v3."}
        actions={
          <>
            <Button asChild variant="outline" size="sm">
              <Link to={`/w/${workspaceId}/documents`}>
                <ArrowLeft className="h-3.5 w-3.5" /> Documents
              </Link>
            </Button>
            <Button asChild variant="outline" size="sm">
              <Link to={`/w/${workspaceId}/documents/${documentId}/chunks`}>
                <ListChecks className="h-3.5 w-3.5" /> Review chunks
              </Link>
            </Button>
            <Button
              size="sm"
              variant="outline"
              onClick={() => profileMutation.mutate()}
              disabled={busy || profileMutation.isPending || !document?.pageCount}
            >
              {profileMutation.isPending ? (
                <Spinner />
              ) : (
                <RefreshCw className="h-3.5 w-3.5" />
              )}
              Re-profile
            </Button>
          </>
        }
      />

      <ErrorText>{error}</ErrorText>
      {busy && effectiveJobId && (
        <div className="mb-4 rounded-lg border border-sky-200 bg-sky-50 p-3">
          <div className="flex items-center justify-between gap-3 text-xs font-medium text-sky-800">
            <span className="truncate">
              {job.data?.message || "Working"} · {job.data?.type || "job"}
            </span>
            <span>{job.data?.progress ?? document?.activeJob?.progress ?? 0}%</span>
          </div>
          <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-sky-100">
            <div
              className="h-full rounded-full bg-sky-600 transition-all"
              style={{
                width: `${Math.max(5, job.data?.progress ?? document?.activeJob?.progress ?? 5)}%`,
              }}
            />
          </div>
        </div>
      )}

      {!profile ? (
        <Card>
          <CardHeader>
            <CardTitle>No document profile yet</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <p className="text-sm text-slate-600">
              Chunking is deterministic <span className="font-mono">structure_v3</span> (target 220,
              max 500, basic header, parent expansion off) and never changes with the LLM. Profile
              the document to let the LLM propose metadata, a short scope/excluded populations and
              non-clinical pages to exclude. The deterministic fallback is used if the LLM is
              unavailable.
            </p>
            <Button
              onClick={() => profileMutation.mutate()}
              disabled={busy || profileMutation.isPending || !document?.pageCount}
            >
              {profileMutation.isPending ? <Spinner /> : <ListChecks className="h-4 w-4" />}
              Profile document
            </Button>
            {!document?.pageCount && (
              <p className="text-xs text-amber-700">
                Parse the document first so pages are available.
              </p>
            )}
          </CardContent>
        </Card>
      ) : (
        <div className="grid gap-4 xl:grid-cols-12">
          <div className="space-y-4 xl:col-span-5">
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2 text-base">
                  <FileText className="h-4 w-4 text-slate-400" /> Document metadata
                </CardTitle>
              </CardHeader>
              <CardContent className="space-y-3">
                <div>
                  <Label htmlFor="doc-title">Title</Label>
                  <Input
                    id="doc-title"
                    value={title}
                    onChange={(event) => setTitle(event.target.value)}
                    placeholder={suggested.title || profile.metadata.title || "Guideline title"}
                  />
                  <p className="mt-1 text-[11px] text-slate-400">
                    File: {document?.fileName || "—"}
                  </p>
                </div>
                <div className="grid gap-3 sm:grid-cols-2">
                  <div>
                    <Label htmlFor="doc-society">Society / publisher</Label>
                    <Input
                      id="doc-society"
                      value={society}
                      onChange={(event) => setSociety(event.target.value)}
                    />
                  </div>
                  <div>
                    <Label htmlFor="doc-year">Year</Label>
                    <Input
                      id="doc-year"
                      type="number"
                      min={1900}
                      max={2200}
                      value={year}
                      onChange={(event) => setYear(event.target.value)}
                    />
                  </div>
                </div>
                <div>
                  <Label htmlFor="gradeSystem">Recommendation grade system (customizable)</Label>
                  <Input
                    id="gradeSystem"
                    list="grade-system-options"
                    value={gradeSystem}
                    onChange={(event) => setGradeSystem(event.target.value)}
                    placeholder="e.g. idsa, kdigo, ssc, esc, nice, grade, or any custom label"
                  />
                  <datalist id="grade-system-options">
                    {GRADE_SYSTEM_OPTIONS.map((value) => (
                      <option key={value} value={value} />
                    ))}
                  </datalist>
                  <p className="mt-1 text-[11px] text-slate-400">
                    Free text — works for any guideline's grading style (IDSA, KDIGO, ESC, SSC,
                    NICE, GRADE, or custom). Built-in adapters are only a hint; unknown labels are
                    kept as metadata and do not restrict chunking.
                  </p>
                </div>
                {canApplySuggested && (
                  <Button size="sm" variant="outline" onClick={applySuggested} disabled={busy}>
                    <Check className="h-3.5 w-3.5" /> Copy suggested values
                  </Button>
                )}
                <div className="text-xs text-slate-500">
                  Profile source:{" "}
                  <Badge
                    tone={
                      planSource === "llm"
                        ? "success"
                        : planSource === "manual"
                          ? "info"
                          : "warning"
                    }
                  >
                    {planSource}
                  </Badge>
                  {profile.model && <span className="ml-2">{profile.model}</span>}
                  {profile.confidence != null && (
                    <span className="ml-2">confidence {profile.confidence.toFixed(2)}</span>
                  )}
                </div>
                {profile.profileStale && (
                  <div className="rounded-md border border-amber-200 bg-amber-50 p-2 text-xs text-amber-800">
                    Re-profiling failed, so the last profile is kept.{" "}
                    {profile.profileError ? `Reason: ${profile.profileError}` : ""}
                  </div>
                )}
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle className="text-base">Detected document</CardTitle>
              </CardHeader>
              <CardContent className="space-y-2 text-sm text-slate-600">
                <div>
                  <span className="font-semibold text-slate-800">Parsed title: </span>
                  {suggested.title || profile.metadata.title || "Not detected"}
                </div>
                <div>
                  <span className="font-semibold text-slate-800">Pages: </span>
                  {profile.metadata.pageCount ?? "?"} ·{" "}
                  {profile.metadata.textPageCount ?? "?"} with text
                </div>
                <div>
                  <span className="font-semibold text-slate-800">Layout: </span>
                  {profile.layout || profile.metadata.layout || "unknown"}
                </div>
                <div>
                  <span className="font-semibold text-slate-800">Tables: </span>
                  {(profile.hasTables ?? profile.metadata.hasTables) ? "detected" : "not detected"}
                </div>
                {profile.metadata.emptyPages && profile.metadata.emptyPages.length > 0 && (
                  <div className="text-amber-700">
                    Empty pages: {profile.metadata.emptyPages.slice(0, 12).join(", ")}
                    {profile.metadata.emptyPages.length > 12 ? "…" : ""}
                  </div>
                )}
                <div className="text-xs text-slate-400">
                  Sample pages: {profile.samplePages.join(", ") || "none"}
                </div>
              </CardContent>
            </Card>

            {profile.risks.length > 0 && (
              <Card>
                <CardHeader>
                  <CardTitle className="flex items-center gap-2 text-base">
                    <AlertTriangle className="h-4 w-4 text-amber-500" /> Risks
                  </CardTitle>
                </CardHeader>
                <CardContent>
                  <ul className="list-disc space-y-1 pl-4 text-xs text-slate-600">
                    {profile.risks.map((risk, index) => (
                      <li key={`${risk}-${index}`}>{risk}</li>
                    ))}
                  </ul>
                </CardContent>
              </Card>
            )}
          </div>

          <div className="space-y-4 xl:col-span-7">
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2 text-base">
                  <Scissors className="h-4 w-4 text-slate-400" /> Chunker — deterministic
                </CardTitle>
              </CardHeader>
              <CardContent className="space-y-2">
                <div>
                  <Label htmlFor="chunkerStrategy">Chunking method</Label>
                  <select
                    id="chunkerStrategy"
                    className="input"
                    value={chunkerStrategy}
                    onChange={(event) =>
                      setChunkerStrategy(
                        event.target.value as
                          | "structure_v3"
                          | "whole_page"
                          | "related_pages"
                          | "tokenizer",
                      )
                    }
                    disabled={busy}
                  >
                    <option value="structure_v3">structure_v3 — recommendation / child / table / parent units</option>
                    <option value="whole_page">whole_page — one chunk per page (split within the page if too long)</option>
                    <option value="related_pages">related_pages — merge consecutive pages of the same section</option>
                    <option value="tokenizer">tokenizer — sliding token windows across pages</option>
                  </select>
                  <p className="mt-1 text-[11px] text-slate-500">
                    Deterministic and table/figure aware: tables become their own chunks and
                    figure captions stay intact. Pick the method, then click{" "}
                    {document?.chunkStats?.total ? "Rebuild chunks" : "Chunk document"}.
                  </p>
                </div>
                <div className="grid gap-x-8 md:grid-cols-2">
                  <FixedRow label="Target tokens" value={String(targetTokens)} />
                  <FixedRow label="Max tokens" value={String(maxTokens)} />
                  <FixedRow label="Embedding context header" value={headerContent} />
                  <FixedRow label="Parent expansion" value={parentExpansion ? "On" : "Off"} />
                  <FixedRow label="Table-row context" value="On (title + column headers)" />
                  <FixedRow label="Chunk text" value="Verbatim (never rewritten)" />
                  <FixedRow label="LLM chunking control" value="None" />
                </div>
                {chunkerStrategy === "structure_v3" && (
                  <div className="flex items-start gap-2 rounded-md border border-slate-200 bg-slate-50 p-3">
                    <input
                      id="pageByPage"
                      type="checkbox"
                      className="mt-0.5"
                      checked={pageByPage}
                      onChange={(event) => setPageByPage(event.target.checked)}
                      disabled={busy}
                    />
                    <div>
                      <Label htmlFor="pageByPage" className="mb-0">
                        Chunk page by page
                      </Label>
                      <p className="mt-0.5 text-[11px] text-slate-500">
                        Pages become a hard boundary: every chunk stays inside one page (long pages
                        are split within the page). Headings, tables and recommendation units are
                        still detected per page. Applies to structure_v3 only.
                      </p>
                    </div>
                  </div>
                )}
                <p className="flex items-start gap-1.5 text-xs text-slate-500">
                  <Lock className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                  The cut rules are fixed in code. The LLM profile can only change metadata,
                  documentScope and excludePages below; it never changes how structure_v3 cuts text.
                  Page-by-page is a manual boundary option you control.
                </p>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle className="text-base">Document profile — scope &amp; exclusions</CardTitle>
              </CardHeader>
              <CardContent className="space-y-4">
                <div>
                  <Label htmlFor="documentScope">Document scope &amp; excluded populations</Label>
                  <Textarea
                    id="documentScope"
                    rows={2}
                    value={scope}
                    onChange={(event) => setScope(event.target.value)}
                    placeholder="e.g. Adults with HAP/VAP; not intended for immunosuppressed patients"
                  />
                </div>
                <div>
                  <Label htmlFor="excludePages">Exclude pages (non-clinical only)</Label>
                  <Input
                    id="excludePages"
                    placeholder="1, 2, 3"
                    value={excluded}
                    onChange={(event) => setExcluded(event.target.value)}
                  />
                  <p className="mt-1 text-[11px] text-slate-400">
                    Pages with at least 2 recommendation matches are never excluded automatically
                    (server-side guardrail); only front matter/TOC/references should be listed.
                  </p>
                </div>
                <div>
                  <Label htmlFor="notes">Profile notes</Label>
                  <Textarea
                    id="notes"
                    rows={2}
                    value={notes}
                    onChange={(event) => setNotes(event.target.value)}
                  />
                </div>
                <div className="flex flex-wrap gap-2">
                  <Button
                    onClick={() => saveMutation.mutate()}
                    disabled={busy || saveMutation.isPending}
                    variant="outline"
                  >
                    {saveMutation.isPending ? <Spinner /> : <Save className="h-4 w-4" />} Save profile
                  </Button>
                  <Button
                    onClick={() => chunkMutation.mutate()}
                    disabled={busy || chunkMutation.isPending}
                  >
                    {chunkMutation.isPending ? <Spinner /> : <Scissors className="h-4 w-4" />}{" "}
                    {document?.chunkStats?.total ? "Rebuild chunks" : "Chunk document"}
                  </Button>
                </div>
                <p className="text-xs text-slate-400">
                  Saving updates the document profile (source: manual) and metadata; rebuilding
                  chunks replaces stored chunks and requires review/indexing. Semantic summaries, if
                  enabled, run as a separate non-blocking job and never replace verbatim text.
                </p>
              </CardContent>
            </Card>
          </div>
        </div>
      )}
    </div>
  );
}
