import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import {
  AlertTriangle,
  ArrowLeft,
  Check,
  ListChecks,
  RefreshCw,
  Save,
  Scissors,
} from "lucide-react";
import { get, patch, post } from "@/lib/api";
import type { ChunkingPlan, DocumentItem, DocumentProfile } from "@/lib/types";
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

const DEFAULT_PLAN: ChunkingPlan = {
  strategy: "page_bounded",
  maxTokens: 400,
  minTokens: 80,
  overlapTokens: 0,
  preserveTables: true,
  excludePages: [],
  detectHeadings: true,
  notes: "Deterministic fallback",
};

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

export function DocumentPlanPage() {
  const { workspaceId, documentId } = useParams<{
    workspaceId: string;
    documentId: string;
  }>();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [plan, setPlan] = useState<ChunkingPlan>(DEFAULT_PLAN);
  const [excluded, setExcluded] = useState("");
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
    setPlan(profile.plan);
    setExcluded(profile.plan.excludePages.join(", "));
  }, [profile]);

  useEffect(() => {
    if (job.data?.status === "done") {
      queryClient.invalidateQueries({ queryKey: ["profile", workspaceId, documentId] });
      queryClient.invalidateQueries({ queryKey: ["document", workspaceId, documentId] });
      toast.success(
        job.data.type === "chunk" ? "Chunks rebuilt from the plan" : "Document profile ready",
      );
      setActiveJobId(null);
      if (job.data.type === "chunk") {
        navigate(`/w/${workspaceId}/documents/${documentId}/chunks`);
      }
    }
    if (job.data?.status === "failed") {
      toast.error(job.data.error || "Plan job failed");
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

  const effectivePlan = (): ChunkingPlan => ({
    ...plan,
    excludePages: parseExcluded(excluded),
  });

  const saveMutation = useMutation({
    mutationFn: () =>
      patch<DocumentProfile>(
        `/workspaces/${workspaceId}/documents/${documentId}/chunking-plan`,
        effectivePlan(),
      ),
    onSuccess: () => {
      toast.success("Chunking plan saved");
      queryClient.invalidateQueries({ queryKey: ["profile", workspaceId, documentId] });
      queryClient.invalidateQueries({ queryKey: ["document", workspaceId, documentId] });
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Could not save the plan"),
  });

  const chunkMutation = useMutation({
    mutationFn: async () => {
      await patch<DocumentProfile>(
        `/workspaces/${workspaceId}/documents/${documentId}/chunking-plan`,
        effectivePlan(),
      );
      return post<JobRef>(`/workspaces/${workspaceId}/documents/${documentId}/chunk`, {});
    },
    onSuccess: (ref) => setActiveJobId(ref.jobId),
    onError: (err) => setError(err instanceof Error ? err.message : "Could not rebuild chunks"),
  });

  const metadataMutation = useMutation({
    mutationFn: (body: { society?: string; year?: number }) =>
      patch<DocumentItem>(`/workspaces/${workspaceId}/documents/${documentId}`, body),
    onSuccess: () => {
      toast.success("Document metadata applied");
      queryClient.invalidateQueries({ queryKey: ["document", workspaceId, documentId] });
      queryClient.invalidateQueries({ queryKey: ["profile", workspaceId, documentId] });
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Metadata update failed"),
  });

  const suggested = useMemo(
    () => profile?.metadata.suggested || {},
    [profile],
  );
  const canApplyMetadata = Boolean(suggested.society || suggested.year);
  const busy = Boolean(activeJobId) || Boolean(document?.activeJob);
  const planSource = profile?.planSource || document?.planSource || "none";

  function applyMetadata() {
    const body: { society?: string; year?: number } = {};
    if (suggested.society) body.society = suggested.society;
    if (suggested.year) body.year = suggested.year;
    metadataMutation.mutate(body);
  }

  return (
    <div>
      <PageHeader
        title="Chunking plan"
        description={document?.fileName || "Review how the document will be chunked before indexing."}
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
            <CardTitle>No chunking plan yet</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <p className="text-sm text-slate-600">
              Profile this document to let the LLM inspect metadata and a small
              page sample, then propose chunk boundaries. The deterministic
              fallback is used if the LLM is unavailable.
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
          <div className="space-y-4 xl:col-span-4">
            <Card>
              <CardHeader>
                <CardTitle className="text-base">Detected document</CardTitle>
              </CardHeader>
              <CardContent className="space-y-2 text-sm text-slate-600">
                <div>
                  <span className="font-semibold text-slate-800">Title: </span>
                  {profile.metadata.title || "Not detected"}
                </div>
                <div>
                  <span className="font-semibold text-slate-800">Pages: </span>
                  {profile.metadata.pageCount ?? "?"} ·{" "}
                  {profile.metadata.textPageCount ?? "?"} with text
                </div>
                <div>
                  <span className="font-semibold text-slate-800">Layout: </span>
                  {profile.metadata.layout || "unknown"}
                </div>
                <div>
                  <span className="font-semibold text-slate-800">Tables: </span>
                  {profile.metadata.hasTables ? "detected" : "not detected"}
                </div>
                {profile.metadata.emptyPages && profile.metadata.emptyPages.length > 0 && (
                  <div className="text-amber-700">
                    Empty pages: {profile.metadata.emptyPages.slice(0, 12).join(", ")}
                    {profile.metadata.emptyPages.length > 12 ? "…" : ""}
                  </div>
                )}
                <div className="pt-2">
                  <Badge tone={profile.planSource === "llm" ? "success" : "warning"}>
                    Plan source: {profile.planSource}
                  </Badge>
                  {profile.model && <span className="ml-2 text-xs">{profile.model}</span>}
                  {profile.confidence != null && (
                    <span className="ml-2 text-xs">
                      model self-rated confidence {profile.confidence.toFixed(2)}
                    </span>
                  )}
                </div>
                {profile.profileStale && (
                  <div className="rounded-md border border-amber-200 bg-amber-50 p-2 text-xs text-amber-800">
                    Re-profiling failed, so the last LLM plan is kept.{" "}
                    {profile.profileError ? `Reason: ${profile.profileError}` : ""}
                  </div>
                )}
                <div className="text-xs text-slate-400">
                  Sample pages: {profile.samplePages.join(", ") || "none"}
                </div>
              </CardContent>
            </Card>

            {(suggested.title || suggested.society || suggested.year) && (
              <Card>
                <CardHeader>
                  <CardTitle className="text-base">Suggested metadata</CardTitle>
                </CardHeader>
                <CardContent className="space-y-2 text-sm">
                  {suggested.title && <div>{suggested.title}</div>}
                  <div className="flex flex-wrap items-center gap-2">
                    {suggested.society && <Badge tone="neutral">{suggested.society}</Badge>}
                    {suggested.year && <Badge tone="neutral">{suggested.year}</Badge>}
                  </div>
                  <Button
                    size="sm"
                    variant="outline"
                    onClick={applyMetadata}
                    disabled={!canApplyMetadata || metadataMutation.isPending || busy}
                  >
                    <Check className="h-3.5 w-3.5" /> Apply society / year
                  </Button>
                </CardContent>
              </Card>
            )}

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

          <Card className="xl:col-span-8">
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-base">
                <Scissors className="h-4 w-4 text-slate-400" /> Chunking plan
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="grid gap-4 md:grid-cols-2">
                <div>
                  <Label htmlFor="strategy">Strategy</Label>
                  <select
                    id="strategy"
                    className="input"
                    value={plan.strategy}
                    onChange={(event) =>
                      setPlan((current) => ({
                        ...current,
                        strategy: event.target.value as ChunkingPlan["strategy"],
                      }))
                    }
                  >
                    <option value="page_bounded">Page bounded</option>
                    <option value="section_aware">Section aware</option>
                    <option value="table_aware">Table aware</option>
                  </select>
                </div>
                <div className="grid grid-cols-3 gap-3">
                  <div>
                    <Label htmlFor="maxTokens">Max tokens</Label>
                    <Input
                      id="maxTokens"
                      type="number"
                      min={100}
                      max={500}
                      value={plan.maxTokens}
                      onChange={(event) =>
                        setPlan((current) => ({
                          ...current,
                          maxTokens: Number(event.target.value),
                        }))
                      }
                    />
                  </div>
                  <div>
                    <Label htmlFor="minTokens">Min tokens</Label>
                    <Input
                      id="minTokens"
                      type="number"
                      min={0}
                      max={300}
                      value={plan.minTokens}
                      onChange={(event) =>
                        setPlan((current) => ({
                          ...current,
                          minTokens: Number(event.target.value),
                        }))
                      }
                    />
                  </div>
                  <div>
                    <Label htmlFor="overlapTokens">Overlap</Label>
                    <Input
                      id="overlapTokens"
                      type="number"
                      min={0}
                      max={300}
                      value={plan.overlapTokens}
                      onChange={(event) =>
                        setPlan((current) => ({
                          ...current,
                          overlapTokens: Number(event.target.value),
                        }))
                      }
                    />
                  </div>
                </div>
              </div>

              <div className="grid gap-4 md:grid-cols-2">
                <div>
                  <Label htmlFor="excludePages">Exclude pages</Label>
                  <Input
                    id="excludePages"
                    placeholder="1, 2, 3"
                    value={excluded}
                    onChange={(event) => setExcluded(event.target.value)}
                  />
                </div>
                <div className="flex flex-wrap items-center gap-4 pt-6 text-sm">
                  <label className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      checked={plan.detectHeadings}
                      onChange={(event) =>
                        setPlan((current) => ({
                          ...current,
                          detectHeadings: event.target.checked,
                        }))
                      }
                    />
                    Detect headings
                  </label>
                  <label className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      checked={plan.preserveTables}
                      onChange={(event) =>
                        setPlan((current) => ({
                          ...current,
                          preserveTables: event.target.checked,
                        }))
                      }
                    />
                    Preserve tables
                  </label>
                </div>
              </div>

              <div>
                <Label htmlFor="notes">Notes</Label>
                <Textarea
                  id="notes"
                  rows={3}
                  value={plan.notes}
                  onChange={(event) =>
                    setPlan((current) => ({ ...current, notes: event.target.value }))
                  }
                />
              </div>

              <div className="flex flex-wrap gap-2">
                <Button
                  onClick={() =>
                    saveMutation.mutate()
                  }
                  disabled={busy || saveMutation.isPending}
                  variant="outline"
                >
                  <Save className="h-4 w-4" /> Save plan
                </Button>
                <Button
                  onClick={() =>
                    chunkMutation.mutate()
                  }
                  disabled={busy || chunkMutation.isPending}
                >
                  <Scissors className="h-4 w-4" /> Rebuild chunks with this plan
                </Button>
                <Button
                  variant="ghost"
                  onClick={() => {
                    setPlan(DEFAULT_PLAN);
                    setExcluded("");
                  }}
                  disabled={busy}
                >
                  Use deterministic default
                </Button>
              </div>
              <p className="text-xs text-slate-400">
                Plan source: {planSource}. Rebuilding chunks replaces the existing
                chunks and requires review/indexing.
              </p>
            </CardContent>
          </Card>
        </div>
      )}
    </div>
  );
}
