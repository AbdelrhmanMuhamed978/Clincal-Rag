import { useEffect, useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import {
  AlertTriangle,
  Brain,
  CheckCircle2,
  ChevronDown,
  Clock,
  FileText,
  ShieldAlert,
  Sparkles,
  XCircle,
} from "lucide-react";
import { get, post } from "@/lib/api";
import type {
  AnalyzeResult,
  AnswerItem,
  InferenceHealth,
  InferenceSettings,
  PageResult,
  Problem,
  ProviderName,
  Run,
} from "@/lib/types";
import { PageHeader } from "@/components/PageHeader";
import { Button } from "@/components/ui/button";
import { Badge, StatusBadge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { ErrorText, Spinner } from "@/components/ui/feedback";
import { cn, formatDate, truncate } from "@/lib/utils";
import { useParams } from "react-router-dom";

const SAMPLE_CASE =
  "An 86-year-old woman is admitted with hypotension (BP 80/50), fever 38.5 °C, dyspnea and cough. " +
  "SpO2 85% on room air, HR 110, RR 30. CT chest shows right lower lobe consolidation. " +
  "Home medications include bisoprolol 2.5 mg, valsartan 80 mg, aspirin 75 mg and clopidogrel 75 mg daily. " +
  "Labs: Hb 9.5 g/dL, WBC 22,000/µL, platelets 25,000/µL, creatinine 2.5 mg/dL, potassium 3.0 mmol/L, magnesium 1.6 mg/dL, albumin 2.5 g/dL.";

export function AskPage() {
  const { workspaceId } = useParams<{ workspaceId: string }>();
  const queryClient = useQueryClient();
  const [message, setMessage] = useState("");
  const [provider, setProvider] = useState<ProviderName | "">("");
  const [model, setModel] = useState("");
  const [includeDraft, setIncludeDraft] = useState(false);
  const [runId, setRunId] = useState<string | null>(null);
  const [error, setError] = useState("");

  const settingsQuery = useQuery<InferenceSettings>({
    queryKey: ["inference-settings", workspaceId],
    queryFn: () => get<InferenceSettings>(`/workspaces/${workspaceId}/settings/inference`),
    enabled: Boolean(workspaceId),
  });
  const healthQuery = useQuery<InferenceHealth>({
    queryKey: ["inference-health", workspaceId],
    queryFn: () => get<InferenceHealth>(`/workspaces/${workspaceId}/inference/health`),
    enabled: Boolean(workspaceId),
    staleTime: 30_000,
  });
  const recentQuery = useQuery<PageResult<Run>>({
    queryKey: ["runs", workspaceId],
    queryFn: () => get<PageResult<Run>>(`/workspaces/${workspaceId}/runs?limit=8`),
    enabled: Boolean(workspaceId),
  });
  const runQuery = useQuery<Run>({
    queryKey: ["run", workspaceId, runId],
    queryFn: () => get<Run>(`/workspaces/${workspaceId}/analyze/${runId}`),
    enabled: Boolean(workspaceId && runId),
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      return status === "done" || status === "failed" ? false : 1500;
    },
  });

  useEffect(() => {
    if (runQuery.data?.status === "done") {
      toast.success("Analysis complete");
      queryClient.invalidateQueries({ queryKey: ["runs", workspaceId] });
    }
  }, [runQuery.data?.status, queryClient, workspaceId]);

  const selectedProvider = (provider || settingsQuery.data?.provider || "colab") as ProviderName;
  const externalModels = settingsQuery.data?.externalModels || [];
  const selectedModel =
    model || settingsQuery.data?.model || (externalModels.length ? externalModels[0] : "");

  const start = useMutation({
    mutationFn: () =>
      post<{ runId: string; jobId: string }>(`/workspaces/${workspaceId}/analyze`, {
        message,
        provider: selectedProvider,
        model: selectedProvider === "external" ? selectedModel : undefined,
        includeDraft,
      }),
    onSuccess: (data) => {
      setRunId(data.runId);
      setError("");
      queryClient.invalidateQueries({ queryKey: ["runs", workspaceId] });
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Analysis failed to start"),
  });

  const colabDown = Boolean(healthQuery.data && !healthQuery.data.colab.ok);
  const run = runQuery.data;
  const result = run?.result;

  return (
    <div>
      <PageHeader
        title="Ask the guidelines"
        description="Every recommendation is checked in code against a verbatim quote from the cited source."
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <Badge tone={healthQuery.data?.colab.ok ? "success" : "danger"}>
              Colab: {healthQuery.data?.colab.ok ? "online" : "offline"}
            </Badge>
            <Badge tone={healthQuery.data?.external.ok ? "info" : "neutral"}>
              External LLM: {healthQuery.data?.external.ok ? "configured" : "not configured"}
            </Badge>
          </div>
        }
      />

      {colabDown && (
        <div className="mb-4 flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-800">
          <AlertTriangle className="mt-0.5 h-4 w-4" />
          Colab inference is offline. Retrieval/embeddings need Colab even when the external LLM is
          selected. Start the Colab notebook and update COLAB_BASE_URL.
        </div>
      )}

      <Card className="mb-6">
        <CardContent className="pt-4">
          <Label htmlFor="case">Question or full case</Label>
          <Textarea
            id="case"
            rows={8}
            value={message}
            onChange={(event) => setMessage(event.target.value)}
            placeholder="Paste a full case with vitals, labs and medications, or ask a single guideline question…"
            className="font-mono text-xs"
          />
          <p className="mt-2 flex items-start gap-1.5 text-[11px] text-slate-500">
            <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600" />
            Use de-identified cases. Case text is stored in the workspace database and sent to
            the selected inference provider; structured identifiers (email, phone, SSN, MRN,
            URL) are redacted before inference when PHI redaction is enabled.
          </p>
          <div className="mt-3 flex flex-wrap items-end gap-4">
            <div className="min-w-44">
              <Label htmlFor="provider">Inference provider</Label>
              <select
                id="provider"
                className="input"
                value={selectedProvider}
                onChange={(event) => setProvider(event.target.value as ProviderName)}
              >
                <option value="colab">Colab (default)</option>
                <option value="external" disabled={!settingsQuery.data?.externalConfigured}>
                  External LLM {settingsQuery.data?.externalConfigured ? "" : "(not configured)"}
                </option>
              </select>
            </div>
            {selectedProvider === "external" && (
              <div className="min-w-48">
                <Label htmlFor="model">External model</Label>
                <select
                  id="model"
                  className="input"
                  value={selectedModel}
                  onChange={(event) => setModel(event.target.value)}
                >
                  {externalModels.map((name) => (
                    <option key={name} value={name}>
                      {name}
                    </option>
                  ))}
                </select>
              </div>
            )}
            <label className="flex items-center gap-2 pb-2 text-xs text-slate-600">
              <input
                type="checkbox"
                checked={includeDraft}
                onChange={(event) => setIncludeDraft(event.target.checked)}
              />
              Include draft guidelines (marked DRAFT)
            </label>
            <div className="ml-auto flex gap-2">
              <Button variant="outline" onClick={() => setMessage(SAMPLE_CASE)}>
                Load sample case
              </Button>
              <Button
                onClick={() => start.mutate()}
                disabled={!message.trim() || start.isPending || colabDown}
              >
                {start.isPending ? <Spinner /> : <Brain className="h-4 w-4" />}
                Analyze
              </Button>
            </div>
          </div>
          <div className="mt-3">
            <ErrorText>{error}</ErrorText>
          </div>

          {run && run.status !== "done" && (
            <div className="mt-4 rounded-lg border border-sky-200 bg-sky-50 p-3">
              <div className="flex items-center justify-between text-xs font-medium text-sky-800">
                <span className="flex items-center gap-1">
                  {run.status === "failed" ? <XCircle className="h-3.5 w-3.5" /> : <Clock className="h-3.5 w-3.5" />}
                  {run.stage || run.status}
                </span>
                <span>{run.progress}%</span>
              </div>
              <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-sky-100">
                <div
                  className="h-full rounded-full bg-sky-600 transition-all"
                  style={{ width: `${Math.max(5, run.progress)}%` }}
                />
              </div>
              {run.error && <p className="mt-2 text-xs text-rose-700">{run.error}</p>}
            </div>
          )}
        </CardContent>
      </Card>

      {result && <ResultView result={result} run={run} />}

      {(recentQuery.data?.items.length || 0) > 0 && (
        <Card className="mt-6">
          <CardHeader>
            <CardTitle>Recent runs</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="divide-y divide-slate-100">
              {recentQuery.data?.items.map((item) => (
                <button
                  key={item.id}
                  onClick={() => setRunId(item.id)}
                  className={cn(
                    "flex w-full items-center justify-between gap-3 py-2 text-left text-xs hover:bg-slate-50",
                    item.id === runId && "bg-slate-50",
                  )}
                >
                  <span className="flex min-w-0 items-center gap-2">
                    <StatusBadge status={item.status} />
                    <span className="truncate text-slate-600">
                      {truncate(
                        item.result?.problems?.[0]?.title || item.stage || item.id,
                        70,
                      )}
                    </span>
                  </span>
                  <span className="shrink-0 text-slate-400">
                    {item.provider} · {formatDate(item.createdAt)}
                  </span>
                </button>
              ))}
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  );
}

function ResultView({ result, run }: { result: AnalyzeResult; run?: Run }) {
  return (
    <div className="space-y-4">
      <Card>
        <CardContent className="flex flex-wrap items-center gap-2 pt-4 text-xs">
          <Badge tone="info">provider: {result.provider}</Badge>
          {result.model && <Badge tone="neutral">model: {result.model}</Badge>}
          {result.configVersion != null && (
            <Badge tone="neutral">config v{result.configVersion}</Badge>
          )}
          <Badge tone="neutral">pipeline {result.version}</Badge>
          {run?.timings?.seconds != null && (
            <Badge tone="neutral">{String(run.timings.seconds)} s</Badge>
          )}
          <span className="ml-auto text-slate-400">Run {run?.id?.slice(0, 10)}</span>
        </CardContent>
      </Card>

      {result.chat && (
        <Card>
          <CardContent className="pt-4 text-sm text-slate-700">{result.chat}</CardContent>
        </Card>
      )}

      {result.summary && <SummaryCard result={result} />}

      {result.warnings?.length > 0 && (
        <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-800">
          <div className="mb-1 flex items-center gap-1 font-semibold">
            <AlertTriangle className="h-3.5 w-3.5" /> Warnings
          </div>
          <ul className="list-disc pl-5">
            {result.warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </div>
      )}

      {result.facts && (
        <details className="rounded-xl border border-slate-200 bg-white p-4">
          <summary className="flex cursor-pointer items-center gap-2 text-sm font-semibold text-slate-800">
            <ChevronDown className="h-4 w-4" /> Case facts and flags
          </summary>
          <div className="mt-3 space-y-2 text-xs text-slate-600">
            {result.facts.summary && <p className="font-mono">{result.facts.summary}</p>}
            <div className="flex flex-wrap gap-1">
              {result.facts.flags?.map((flag) => (
                <Badge key={flag.id} tone="warning">
                  {flag.label}: {flag.value}
                </Badge>
              ))}
            </div>
            {result.facts.med_flags?.map((flag, index) => (
              <div key={String(flag.id || index)} className="rounded-md bg-amber-50 p-2 text-amber-800">
                <strong>{String(flag.title || flag.id)}</strong>
                {Array.isArray(flag.reasons) && <span> — {flag.reasons.join(", ")}</span>}
              </div>
            ))}
          </div>
        </details>
      )}

      {result.problems.map((problem) => (
        <ProblemView key={problem.title} problem={problem} />
      ))}

      {result.not_covered?.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <AlertTriangle className="h-4 w-4 text-amber-600" /> Not covered
            </CardTitle>
          </CardHeader>
          <CardContent className="text-sm text-slate-600">
            <ul className="list-disc pl-5">
              {result.not_covered.map((title) => (
                <li key={title}>{title}</li>
              ))}
            </ul>
            <p className="mt-2 text-xs text-slate-500">
              “Not covered” means the loaded guidelines gave no verifiable answer. It does not mean
              the topic is unimportant or safe.
            </p>
          </CardContent>
        </Card>
      )}

      <p className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs text-slate-500">
        {result.disclaimer}
      </p>
    </div>
  );
}

function SummaryCard({ result }: { result: AnalyzeResult }) {
  const source = result.summary_source || "summary";
  const tone: "success" | "warning" | "neutral" =
    source === "llm" ? "success" : source === "deterministic" ? "warning" : "neutral";
  const label =
    source === "llm"
      ? "LLM summary"
      : source === "deterministic"
        ? "Not covered summary"
        : "Fallback summary";
  return (
    <Card className={source === "llm" ? "border-teal-200" : "border-amber-200"}>
      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
        <CardTitle className="flex items-center gap-2 text-base">
          <Sparkles className="h-4 w-4 text-teal-600" /> Summary
        </CardTitle>
        <Badge tone={tone}>{label}</Badge>
      </CardHeader>
      <CardContent className="space-y-2">
        <p className="whitespace-pre-wrap text-sm leading-relaxed text-slate-800">
          {result.summary}
        </p>
        {result.summary_citations && result.summary_citations.length > 0 && (
          <div className="flex flex-wrap gap-1.5">
            {result.summary_citations.map((citation) => (
              <Badge key={citation} tone="info">
                {citation}
              </Badge>
            ))}
          </div>
        )}
        <p className="text-[11px] text-slate-400">
          {source === "llm"
            ? "Synthesized only from verified recommendations; read the evidence below."
            : "Generated deterministically from verified recommendations; it is not a substitute for the evidence below."}
        </p>
      </CardContent>
    </Card>
  );
}

function ProblemEvidence({ problem }: { problem: Problem }) {
  if (!problem.sources?.length && !problem.queries?.length) return null;
  return (
    <details
      open={problem.status !== "ok"}
      className="rounded-lg border border-slate-200 bg-slate-50 p-3"
    >
      <summary className="flex cursor-pointer items-center gap-2 text-xs font-semibold text-slate-700">
        <FileText className="h-3.5 w-3.5" /> Retrieved evidence
        {problem.sources?.length ? ` (${problem.sources.length})` : ""}
      </summary>
      <div className="mt-3 space-y-2">
        {problem.queries && problem.queries.length > 0 && (
          <div className="text-[11px] text-slate-500">
            <span className="font-semibold text-slate-700">Queries: </span>
            {problem.queries.join(" · ")}
          </div>
        )}
        {problem.sources?.map((source) => (
          <div key={source.id} className="rounded-md border border-slate-200 bg-white p-2">
            <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
              <Badge tone="info">{source.id}</Badge>
              <Badge tone="neutral">{source.label}</Badge>
              {source.section && <span className="text-slate-500">{source.section}</span>}
              {source.page && <span className="text-slate-500">p.{source.page}</span>}
              {source.score != null && (
                <span className="text-slate-500">score {source.score.toFixed(3)}</span>
              )}
              {source.strength && <Badge tone="neutral">{source.strength}</Badge>}
              {source.draft && <Badge tone="draft">DRAFT</Badge>}
            </div>
            {source.excerpt && (
              <p className="mt-1.5 text-[11px] leading-relaxed text-slate-600">
                {source.excerpt}
              </p>
            )}
          </div>
        ))}
        {(!problem.sources || problem.sources.length === 0) && (
          <p className="text-xs text-slate-500">No sources were retrieved for this problem.</p>
        )}
      </div>
    </details>
  );
}

function ProblemView({ problem }: { problem: Problem }) {
  return (
    <Card>
      <CardHeader className="flex flex-row items-center justify-between">
        <CardTitle className="text-base">{problem.title}</CardTitle>
        <StatusBadge status={problem.status} />
      </CardHeader>
      <CardContent className="space-y-3">
        {problem.items.length === 0 && problem.status !== "ok" && (
          <p className="text-sm text-slate-500">No verified statement for this problem.</p>
        )}
        {problem.items.map((item, index) => (
          <ItemView key={`${item.quote}-${index}`} item={item} />
        ))}
        {problem.unverified.length > 0 && (
          <div className="rounded-lg border border-rose-200 bg-rose-50/60 p-3">
            <div className="mb-2 flex items-center gap-1 text-xs font-semibold text-rose-800">
              <XCircle className="h-3.5 w-3.5" /> Rejected by the verifier
            </div>
            <div className="space-y-3">
              {problem.unverified.map((item, index) => (
                <div key={`${item.quote}-${index}`}>
                  <p className="text-xs text-slate-700">{item.recommendation}</p>
                  {item.quote && (
                    <p className="mt-1 font-mono text-[11px] text-slate-500">“{item.quote}”</p>
                  )}
                  <ul className="mt-1 list-disc pl-4 text-[11px] text-rose-700">
                    {item.issues?.map((issue) => (
                      <li key={issue}>{issue}</li>
                    ))}
                  </ul>
                </div>
              ))}
            </div>
          </div>
        )}
        <ProblemEvidence problem={problem} />
      </CardContent>
    </Card>
  );
}

function ItemView({ item }: { item: AnswerItem }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-white p-3">
      <div className="flex items-start gap-2">
        <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
        <div className="min-w-0">
          <p className="text-sm text-slate-800">{item.recommendation}</p>
          <blockquote className="mt-2 border-l-2 border-teal-400 bg-teal-50/50 px-3 py-2 font-mono text-[11px] leading-relaxed text-slate-600">
            “{item.quote}”
          </blockquote>
          {item.citation && (
            <div className="mt-2 flex flex-wrap items-center gap-1.5 text-[11px]">
              <Badge tone="info">{item.citation.id}</Badge>
              <Badge tone="neutral">{item.citation.label}</Badge>
              {item.citation.section && <span className="text-slate-500">{item.citation.section}</span>}
              <span className="text-slate-500">p.{item.citation.page}</span>
              {item.citation.strength && <Badge tone="neutral">{item.citation.strength}</Badge>}
              {item.citation.draft && <Badge tone="draft">DRAFT</Badge>}
            </div>
          )}
          {item.patient_notes && item.patient_notes.length > 0 && (
            <div className="mt-2 rounded-md border border-amber-200 bg-amber-50 p-2 text-[11px] text-amber-800">
              <strong>Check against this patient:</strong>
              <ul className="mt-1 list-disc pl-4">
                {item.patient_notes.map((note) => (
                  <li key={note.id}>
                    {note.title} — {note.reasons.join(", ")}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
