import { useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import {
  AlertTriangle,
  ArrowRight,
  Brain,
  CheckCircle2,
  ChevronDown,
  Clock,
  ExternalLink,
  FileText,
  LocateFixed,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  Stethoscope,
  X,
  XCircle,
} from "lucide-react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { get, post, streamGet } from "@/lib/api";
import type {
  AnalyzeResult,
  AnswerItem,
  CaseSnapshot,
  Citation,
  InferenceHealth,
  InferenceSettings,
  LabInterpretation,
  ModelCatalog,
  PageResult,
  PatientSnapshot,
  Problem,
  ProviderName,
  Run,
} from "@/lib/types";
import { PageHeader } from "@/components/PageHeader";
import { AbbreviationCard } from "@/components/AbbreviationCard";
import { ErrorBoundary } from "@/components/ErrorBoundary";
import { normalizeAnswer } from "@/lib/answer";
import { Button } from "@/components/ui/button";
import { Badge, StatusBadge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { ErrorText, Spinner } from "@/components/ui/feedback";
import { cn, formatDate, truncate } from "@/lib/utils";

const SAMPLE_CASE =
  "An 86-year-old woman is admitted with hypotension (BP 80/50), fever 38.5 °C, dyspnea and cough. " +
  "SpO2 85% on room air, HR 110, RR 30. CT chest shows right lower lobe consolidation. " +
  "Home medications include bisoprolol 2.5 mg, valsartan 80 mg, aspirin 75 mg and clopidogrel 75 mg daily. " +
  "Labs: Hb 9.5 g/dL, WBC 22,000/µL, platelets 25,000/µL, creatinine 2.5 mg/dL, potassium 3.0 mmol/L, magnesium 1.6 mg/dL, albumin 2.5 g/dL.";

const CASE_MODE_WORDS = 25;

function requestKey(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return crypto.randomUUID();
  }
  return `${Date.now()}-${Math.random().toString(36).slice(2)}`;
}

const LAB_FIELDS: Array<[string, string]> = [
  ["cd4", "CD4 (cells/µL)"],
  ["viralLoad", "Viral load (copies/mL)"],
  ["hemoglobin", "Hemoglobin (g/dL)"],
  ["wbc", "WBC (/µL)"],
  ["platelets", "Platelets (/µL)"],
  ["creatinine", "Creatinine (mg/dL)"],
  ["eGFR", "eGFR (mL/min)"],
  ["potassium", "Potassium (mmol/L)"],
  ["magnesium", "Magnesium (mg/dL)"],
  ["sodium", "Sodium (mmol/L)"],
  ["glucose", "Glucose (mg/dL)"],
  ["lactate", "Lactate (mmol/L)"],
];

interface PlanSubQuery {
  query: string;
  route: string;
  params?: Record<string, unknown>;
}

interface PlanProblem {
  title: string;
  queries: string[];
  subQueries?: PlanSubQuery[];
}

const SUBQUERY_ROUTES: Array<{ value: string; label: string; tone: "neutral" | "info" | "warning" | "success" | "danger" | "draft" }> = [
  { value: "guideline_rag", label: "GUIDELINE", tone: "info" },
  { value: "drug_section_rag", label: "DRUG SECTION", tone: "warning" },
  { value: "drug_dosing", label: "DRUG LABEL", tone: "warning" },
  { value: "ddi_check", label: "DDI CHECK", tone: "danger" },
  { value: "local_product", label: "PRODUCT", tone: "neutral" },
  { value: "checklist", label: "CHECKLIST", tone: "neutral" },
  { value: "calculator", label: "CALCULATOR", tone: "success" },
];

function routeLabel(route: string): string {
  return SUBQUERY_ROUTES.find((item) => item.value === route)?.label || route.toUpperCase();
}

interface PlanPreviewResponse {
  problems: Array<{
    title: string;
    queries: string[];
    facets?: unknown[];
    subQueries?: PlanSubQuery[];
  }>;
  planSource?: string;
  smalltalk?: boolean;
  caseMode?: boolean;
  provider?: string;
  model?: string | null;
  drugKbEnabled?: boolean;
  limits?: {
    maxQueriesPerProblem?: number;
    maxProblems?: number;
    maxTotalQueries?: number;
  };
}

interface RetrievedChunk {
  chunkId?: string | null;
  documentId?: string | null;
  label?: string;
  section?: string;
  page?: string | number | null;
  strength?: string;
  score?: number | null;
  text?: string;
  table?: boolean;
  unitType?: string;
  evidenceEligible?: boolean;
}

interface RetrievedQuery {
  query: string;
  chunks: RetrievedChunk[];
  count: number;
  gateZone?: string | null;
  degraded?: boolean;
  error?: string;
}

interface DrugSectionHit {
  drugId?: string | null;
  canonicalName?: string | null;
  source?: string | null;
  sourceDocId?: string | number | null;
  sectionLabel?: string | null;
  population?: string | null;
  evidenceClass?: string | null;
  reviewStatus?: string | null;
  text?: string | null;
  rrfScore?: number | null;
  route?: string | null;
}

interface DdiPairPreview {
  pairKey?: string;
  candidateDrugId?: string;
  activeDrugId?: string;
  status?: string;
  foundIn?: string[];
  records?: Array<{
    interactionId?: string;
    severityLabel?: string;
    summary?: string;
    management?: string;
  }>;
  lxpEvidence?: Array<{ sectionLabel?: string; text?: string }>;
}

interface DdiScreenPreview {
  problem?: string;
  status?: string;
  pairs?: DdiPairPreview[];
  unknownPairs?: string[];
  warnings?: string[];
}

interface DrugPlanePreview {
  drugSectionEvidence?: DrugSectionHit[];
  drugSafetyChecks?: DdiScreenPreview[];
  checklistItems?: Array<{ conditionId?: string; name?: string; icd10?: string[]; use?: string }>;
  calculatorResults?: Array<{
    calculator?: string;
    status?: string;
    score?: number | null;
    value?: number | null;
    units?: string | null;
    missing_fields?: string[];
  }>;
  localProducts?: Array<{
    drugId?: string;
    products?: Array<{
      name?: string;
      form?: string;
      price?: number | null;
      currency?: string;
      snapshotDate?: string;
    }>;
  }>;
  errors?: Array<{ route?: string; error?: string }>;
}

interface RetrievalPreviewResponse {
  problems: Array<{ title: string; queries: RetrievedQuery[]; drugPlane?: DrugPlanePreview }>;
  retrieval?: {
    topK?: number;
    minRerank?: number;
    includeDraft?: boolean;
    llmCalls?: number;
  };
  drugKbEnabled?: boolean;
}

export function AskPage() {
  const { workspaceId } = useParams<{ workspaceId: string }>();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const [message, setMessage] = useState("");
  const [provider, setProvider] = useState<ProviderName | "">("");
  const [model, setModel] = useState("");
  const [includeDraft, setIncludeDraft] = useState(false);
  const [reasoningEffort, setReasoningEffort] = useState("");
  const [maxQueries, setMaxQueries] = useState("4");
  const [runId, setRunId] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [snapshot, setSnapshot] = useState<CaseSnapshot | null>(null);
  const [snapshotMessage, setSnapshotMessage] = useState("");
  const [planDraft, setPlanDraft] = useState<PlanProblem[] | null>(null);
  const [planInfo, setPlanInfo] = useState<{
    planSource?: string;
    provider?: string;
    model?: string | null;
    maxQueries: number;
  } | null>(null);
  const [retrievalPreview, setRetrievalPreview] = useState<RetrievalPreviewResponse | null>(null);
  const [selectedCitation, setSelectedCitation] = useState<Citation | null>(null);
  const [highlightedCitation, setHighlightedCitation] = useState<string | null>(null);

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
  const catalogQuery = useQuery<ModelCatalog>({
    queryKey: ["models", workspaceId],
    queryFn: () => get<ModelCatalog>(`/workspaces/${workspaceId}/models`),
    enabled: Boolean(workspaceId),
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
  });
  const runStreamRef = useRef<AbortController | null>(null);

  useEffect(() => {
    if (!workspaceId || !runId) return;
    const controller = new AbortController();
    runStreamRef.current?.abort();
    runStreamRef.current = controller;
    streamGet(
      `/workspaces/${workspaceId}/analyze/${runId}/events`,
      (event, data) => {
        if (event === "update" && data && typeof data === "object") {
          queryClient.setQueryData(["run", workspaceId, runId], data as Run);
        } else if (
          event === "error" &&
          data &&
          typeof data === "object" &&
          "detail" in data
        ) {
          setError(String((data as { detail: unknown }).detail || "Analysis stream failed"));
        }
      },
      controller.signal,
    ).catch((err) => {
      if ((err as Error)?.name !== "AbortError") {
        setError(err instanceof Error ? err.message : "Analysis stream failed");
      }
    });
    return () => controller.abort();
  }, [runId, workspaceId, queryClient]);

  useEffect(() => {
    if (runQuery.data?.status === "done") {
      toast.success("Analysis complete");
      queryClient.invalidateQueries({ queryKey: ["runs", workspaceId] });
    }
  }, [runQuery.data?.status, queryClient, workspaceId]);

  const selectedProvider = (provider || settingsQuery.data?.provider || "colab") as ProviderName;
  const externalModels = settingsQuery.data?.externalModels || [];
  const groqModels = settingsQuery.data?.groqModels || [];
  const providerModels =
    selectedProvider === "colab" ? [] : selectedProvider === "groq" ? groqModels : externalModels;
  const catalog = catalogQuery.data;
  // Persisted workspace selection only; no auto-picked hardcoded fallback model.
  const selectedModel = model || settingsQuery.data?.model || "";
  const catalogError =
    selectedProvider === "groq"
      ? settingsQuery.data?.groqModelsError
      : settingsQuery.data?.externalModelsError;
  const modelReady =
    selectedProvider === "colab" ||
    (providerModels.length > 0 && Boolean(selectedModel) && providerModels.includes(selectedModel));
  const activeModel = catalog?.models.find((item) => item.id === selectedModel);
  const reasoningOptions = activeModel?.reasoningEfforts?.length
    ? activeModel.reasoningEfforts
    : ["low", "default", "high", "max"];
  const isCase = message.trim().split(/\s+/).filter(Boolean).length >= CASE_MODE_WORDS;

  const extract = useMutation({
    mutationFn: () =>
      post<CaseSnapshot>(`/workspaces/${workspaceId}/analyze/extract`, {
        message,
        provider: selectedProvider,
        model: selectedProvider !== "colab" ? selectedModel : undefined,
      }),
    onSuccess: (data) => {
      setSnapshot(data);
      setSnapshotMessage(message);
      setError("");
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Case review failed"),
  });

  const start = useMutation({
    mutationFn: (payload: {
      message: string;
      caseSnapshot?: CaseSnapshot | null;
      approvedPlan?: PlanProblem[];
    }) =>
      post<{ runId: string; jobId?: string | null }>(`/workspaces/${workspaceId}/analyze`, {
        message: payload.message,
        provider: selectedProvider,
        model: selectedProvider !== "colab" ? selectedModel : undefined,
        includeDraft,
        caseSnapshot: payload.caseSnapshot ?? undefined,
        maxQueries: maxQueries.trim() ? Number(maxQueries) : undefined,
        approvedPlan:
          payload.approvedPlan && payload.approvedPlan.length
            ? payload.approvedPlan
            : undefined,
        reasoningEffort: reasoningEffort || undefined,
        idempotencyKey: requestKey(),
      }),
    onSuccess: (data) => {
      setRunId(data.runId);
      setError("");
      setSnapshot(null);
      setPlanDraft(null);
      setPlanInfo(null);
      setRetrievalPreview(null);
      queryClient.invalidateQueries({ queryKey: ["runs", workspaceId] });
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Analysis failed to start"),
  });

  const plan = useMutation({
    mutationFn: (payload: { message: string; caseSnapshot?: CaseSnapshot | null }) =>
      post<PlanPreviewResponse>(`/workspaces/${workspaceId}/analyze/plan`, {
        message: payload.message,
        provider: selectedProvider,
        model: selectedProvider !== "colab" ? selectedModel : undefined,
        caseSnapshot: payload.caseSnapshot ?? undefined,
        maxQueries: maxQueries.trim() ? Number(maxQueries) : undefined,
      }),
    onSuccess: (data, variables) => {
      setError("");
      setRetrievalPreview(null);
      if (data.smalltalk || !data.problems || data.problems.length === 0) {
        // Smalltalk has no search plan; let the pipeline return its fixed reply.
        start.mutate({
          message: variables.message,
          caseSnapshot: variables.caseSnapshot,
        });
        return;
      }
      setPlanDraft(
        data.problems.map((problem) => ({
          title: problem.title,
          queries: [...problem.queries],
          subQueries: problem.subQueries
            ? problem.subQueries.map((sq) => ({
                query: sq.query,
                route: sq.route || "guideline_rag",
                params: { ...(sq.params || {}) },
              }))
            : undefined,
        })),
      );
      setPlanInfo({
        planSource: data.planSource,
        provider: data.provider,
        model: data.model,
        maxQueries:
          data.limits?.maxQueriesPerProblem ||
          (maxQueries.trim() ? Number(maxQueries) : 4),
      });
    },
    onError: (err) =>
      setError(err instanceof Error ? err.message : "Could not generate the search plan"),
  });

  const retrieve = useMutation({
    mutationFn: (payload: { problems: PlanProblem[] }) =>
      post<RetrievalPreviewResponse>(`/workspaces/${workspaceId}/analyze/retrieve`, {
        problems: payload.problems,
        includeDraft,
      }),
    onSuccess: (data) => {
      setRetrievalPreview(data);
      setError("");
    },
    onError: (err) =>
      setError(err instanceof Error ? err.message : "Retrieval preview failed"),
  });

  const cancelRun = useMutation({
    mutationFn: () => {
      if (!runId) throw new Error("No analysis run to cancel");
      return post<Run>(`/workspaces/${workspaceId}/analyze/${runId}/cancel`, {});
    },
    onSuccess: (data) => {
      if (runId) queryClient.setQueryData(["run", workspaceId, runId], data);
      toast("Analysis canceled");
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Could not cancel the run"),
  });

  const handleAnalyze = () => {
    if (isCase && (!snapshot || snapshotMessage !== message)) {
      extract.mutate();
      return;
    }
    plan.mutate({ message, caseSnapshot: snapshot });
  };

  const confirmSnapshot = () => {
    plan.mutate({ message: snapshotMessage || message, caseSnapshot: snapshot });
  };

  const normalizedPlan = (): PlanProblem[] =>
    (planDraft || [])
      .map((problem) => {
        const title = problem.title.trim() || "Problem";
        if (problem.subQueries && problem.subQueries.length > 0) {
          const subQueries = problem.subQueries
            .map((sq) => ({
              query: sq.query.trim(),
              route: sq.route || "guideline_rag",
              params: { ...(sq.params || {}) },
            }))
            .filter((sq) => sq.query.length > 0);
          const guidelineQueries = subQueries
            .filter((sq) => sq.route === "guideline_rag")
            .map((sq) => sq.query);
          return {
            title,
            queries: (guidelineQueries.length
              ? guidelineQueries
              : subQueries.slice(0, 1).map((sq) => sq.query)
            ).slice(0, 20),
            subQueries,
          };
        }
        return {
          title,
          queries: problem.queries.map((query) => query.trim()).filter(Boolean),
        };
      })
      .filter((problem) =>
        problem.subQueries ? problem.subQueries.length > 0 : problem.queries.length > 0,
      );

  const approvePlan = () => {
    const approved = normalizedPlan();
    if (approved.length === 0) {
      setError("Add at least one query before retrieving chunks.");
      return;
    }
    retrieve.mutate({ problems: approved });
  };

  const continueToLlm = () => {
    const approved = normalizedPlan();
    if (approved.length === 0) {
      setError("Add at least one query before running the analysis.");
      return;
    }
    start.mutate({
      message: snapshotMessage || message,
      caseSnapshot: snapshot,
      approvedPlan: approved,
    });
  };

  const handleMessageChange = (value: string) => {
    setMessage(value);
    setPlanDraft(null);
    setPlanInfo(null);
    setRetrievalPreview(null);
    if (snapshot && value !== snapshotMessage) {
      setSnapshot(null);
    }
  };

  const colabDown = Boolean(healthQuery.data && !healthQuery.data.colab.ok);
  const run = runQuery.data;
  const result = run?.result;

  return (
    <div>
      <PageHeader
        title="Ask the guidelines"
        description="Case understanding first, then evidence-grounded answers with run-scoped citations."
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <Badge tone={healthQuery.data?.colab.ok ? "success" : "danger"}>
              Colab: {healthQuery.data?.colab.ok ? "online" : "offline"}
            </Badge>
            <Badge tone={healthQuery.data?.external.ok ? "info" : "neutral"}>
              External LLM: {healthQuery.data?.external.ok ? "configured" : "not configured"}
            </Badge>
            <Badge tone={healthQuery.data?.groq?.ok ? "info" : "neutral"}>
              Groq: {healthQuery.data?.groq?.ok ? "configured" : "not configured"}
            </Badge>
            <Button asChild variant="outline" size="sm">
              <Link to={`/w/${workspaceId}/assistant`}>
                Assistant mode <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            </Button>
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
            onChange={(event) => handleMessageChange(event.target.value)}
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
                onChange={(event) => {
                  const next = event.target.value as ProviderName;
                  setProvider(next);
                  setModel(
                    settingsQuery.data?.provider === next
                      ? settingsQuery.data?.model || ""
                      : "",
                  );
                  setReasoningEffort("");
                }}
              >
                <option value="colab">Colab (default)</option>
                <option value="external" disabled={!settingsQuery.data?.externalConfigured}>
                  External LLM {settingsQuery.data?.externalConfigured ? "" : "(not configured)"}
                </option>
                <option value="groq" disabled={!settingsQuery.data?.groqConfigured}>
                  Groq {settingsQuery.data?.groqConfigured ? "" : "(not configured)"}
                </option>
              </select>
            </div>
            {selectedProvider !== "colab" && (
              <div className="min-w-56">
                <Label htmlFor="model">{selectedProvider === "groq" ? "Groq model" : "External model"}</Label>
                <select
                  id="model"
                  className="input"
                  value={selectedModel}
                  onChange={(event) => {
                    setModel(event.target.value);
                    setReasoningEffort("");
                  }}
                  disabled={providerModels.length === 0}
                >
                  <option value="">
                    {providerModels.length === 0 ? "No models discovered" : "Select a model…"}
                  </option>
                  {selectedModel && !providerModels.includes(selectedModel) && (
                    <option value={selectedModel}>{selectedModel} (not available)</option>
                  )}
                  {providerModels.map((name) => (
                    <option key={name} value={name}>
                      {name}
                    </option>
                  ))}
                </select>
              </div>
            )}
            <div className="min-w-36">
              <Label htmlFor="reasoning">Reasoning</Label>
              <select
                id="reasoning"
                className="input"
                value={reasoningEffort}
                onChange={(event) => setReasoningEffort(event.target.value)}
              >
                <option value="">Auto</option>
                {reasoningOptions.map((level) => (
                  <option key={level} value={level}>
                    {level}
                  </option>
                ))}
              </select>
            </div>
            <div className="min-w-28">
              <Label htmlFor="max-queries">Max queries</Label>
              <Input
                id="max-queries"
                type="number"
                min={1}
                max={20}
                value={maxQueries}
                onChange={(event) => setMaxQueries(event.target.value)}
                title="Upper bound on the number of search queries per problem. The LLM decides how many it needs (1..max)."
              />
            </div>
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
              {snapshot ? (
                <>
                  <Button variant="outline" onClick={() => extract.mutate()} disabled={extract.isPending || !modelReady}>
                    {extract.isPending ? <Spinner /> : <Stethoscope className="h-4 w-4" />}
                    Re-extract
                  </Button>
                  <Button onClick={confirmSnapshot} disabled={start.isPending || plan.isPending || colabDown || !modelReady}>
                    {start.isPending || plan.isPending ? <Spinner /> : <Brain className="h-4 w-4" />}
                    Confirm &amp; generate plan
                  </Button>
                </>
              ) : (
                <Button
                  onClick={handleAnalyze}
                  disabled={!message.trim() || start.isPending || plan.isPending || extract.isPending || colabDown || !modelReady}
                >
                  {start.isPending || plan.isPending || extract.isPending ? (
                    <Spinner />
                  ) : (
                    <Brain className="h-4 w-4" />
                  )}
                  {isCase ? "Review case" : "Generate plan"}
                </Button>
              )}
            </div>
          </div>
          {!modelReady && (
            <div className="mt-3 flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-800">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>
                {providerModels.length === 0
                  ? `No models discovered for ${selectedProvider} from GET /v1/models. ${
                      catalogError || "Configure the provider and refresh models in Settings."
                    }`
                  : `No model is selected for ${selectedProvider}. Choose a discovered model or set the default in Settings.`}
              </span>
            </div>
          )}
          <div className="mt-3">
            <ErrorText>{error}</ErrorText>
          </div>

          {run && run.status !== "done" && (
            <div className="mt-4 rounded-lg border border-sky-200 bg-sky-50 p-3">
              <div className="flex items-center justify-between text-xs font-medium text-sky-800">
                <span className="flex items-center gap-1">
                  {run.status === "failed" || run.status === "canceled" ? (
                    <XCircle className="h-3.5 w-3.5" />
                  ) : (
                    <Clock className="h-3.5 w-3.5" />
                  )}
                  {run.stage || run.status}
                </span>
                <span className="flex items-center gap-2">
                  {run.progress}%
                  {run.status === "queued" || run.status === "running" ? (
                    <Button
                      variant="outline"
                      size="sm"
                      className="h-6 px-2 text-[11px]"
                      onClick={() => cancelRun.mutate()}
                      disabled={cancelRun.isPending}
                    >
                      {cancelRun.isPending ? <Spinner /> : "Cancel"}
                    </Button>
                  ) : null}
                </span>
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

      {snapshot && (
        <CaseSnapshotEditor
          snapshot={snapshot}
          onChange={(next) => {
            setSnapshot(next);
            setPlanDraft(null);
            setPlanInfo(null);
            setRetrievalPreview(null);
          }}
          onConfirm={confirmSnapshot}
          onReextract={() => extract.mutate()}
          busy={extract.isPending || start.isPending || plan.isPending || retrieve.isPending}
        />
      )}

      {planDraft && planInfo && (
        <PlanValidationCard
          problems={planDraft}
          onChange={(next) => {
            setPlanDraft(next);
            setRetrievalPreview(null);
          }}
          onApprove={approvePlan}
          onRegenerate={() => {
            setRetrievalPreview(null);
            plan.mutate({ message: snapshotMessage || message, caseSnapshot: snapshot });
          }}
          onCancel={() => {
            setPlanDraft(null);
            setPlanInfo(null);
            setRetrievalPreview(null);
          }}
          busy={plan.isPending || start.isPending || retrieve.isPending}
          maxQueries={planInfo.maxQueries}
          planSource={planInfo.planSource}
          provider={planInfo.provider}
          model={planInfo.model}
        />
      )}

      {planDraft && retrievalPreview && (
        <RetrievalPreviewCard
          preview={retrievalPreview}
          onBack={() => setRetrievalPreview(null)}
          onContinue={continueToLlm}
          busy={start.isPending}
        />
      )}

      {result && (
        <ResultView
          result={result}
          run={run}
          workspaceId={workspaceId || ""}
          highlightedCitation={highlightedCitation}
          onCitation={setSelectedCitation}
          onGoToCitation={(citationId) => {
            const element = document.getElementById(`citation-${citationId}`);
            if (!element) return;
            element.scrollIntoView({ behavior: "smooth", block: "center" });
            setHighlightedCitation(citationId);
            window.setTimeout(() => setHighlightedCitation(null), 2500);
          }}
        />
      )}

      {selectedCitation && (
        <CitationModal
          citation={selectedCitation}
          workspaceId={workspaceId || ""}
          onClose={() => setSelectedCitation(null)}
          onGoToAnswer={(citationId) => {
            setSelectedCitation(null);
            const element = document.getElementById(`citation-${citationId}`);
            if (element) {
              element.scrollIntoView({ behavior: "smooth", block: "center" });
              setHighlightedCitation(citationId);
              window.setTimeout(() => setHighlightedCitation(null), 2500);
            }
          }}
          onOpenChunk={() => {
            const citation = selectedCitation;
            setSelectedCitation(null);
            if (citation.documentId && citation.chunkId) {
              navigate(
                `/w/${workspaceId}/documents/${citation.documentId}/chunks?chunkId=${citation.chunkId}`,
              );
            }
          }}
          onOpenPdf={() => {
            const citation = selectedCitation;
            setSelectedCitation(null);
            if (citation.documentId && citation.page) {
              navigate(
                `/w/${workspaceId}/documents/${citation.documentId}/view?page=${citation.page}` +
                  (citation.chunkId ? `&chunk=${citation.chunkId}` : ""),
              );
            }
          }}
        />
      )}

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

function ResultView({
  result,
  run,
  workspaceId,
  highlightedCitation,
  onCitation,
  onGoToCitation,
}: {
  result: AnalyzeResult;
  run?: Run;
  workspaceId: string;
  highlightedCitation: string | null;
  onCitation: (citation: Citation) => void;
  onGoToCitation: (citationId: string) => void;
}) {
  const citations = result.citations || [];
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
          {result.reasoningEffort && (
            <Badge tone="neutral">reasoning: {result.reasoningEffort}</Badge>
          )}
          {result.usage?.totalTokens != null && (
            <Badge tone="neutral">{Number(result.usage.totalTokens).toLocaleString()} tokens</Badge>
          )}
          {result.usage?.estimatedCost != null && (
            <Badge tone="neutral">${Number(result.usage.estimatedCost).toFixed(4)}</Badge>
          )}
          {run?.timings?.seconds != null && (
            <Badge tone="neutral">{String(run.timings.seconds)} s</Badge>
          )}
          {result.evidenceSummary && (
            <Badge tone="neutral">
              evidence: {String(result.evidenceSummary.covered ?? 0)} covered /{" "}
              {String(result.evidenceSummary.problems ?? result.problems.length)} problems
            </Badge>
          )}
          <span className="ml-auto text-slate-400">Run {run?.id?.slice(0, 10)}</span>
        </CardContent>
      </Card>

      {result.chat && (
        <Card>
          <CardContent className="pt-4 text-sm text-slate-700">{result.chat}</CardContent>
        </Card>
      )}

      {result.answer ? (
        <ErrorBoundary
          label="answer-card"
          resetKey={`${run?.id ?? ""}:${result.answer.source ?? ""}`}
          fallback={
            <Card className="border-rose-200">
              <CardContent className="pt-4 text-sm text-rose-700">
                The structured answer could not be rendered. The verified problem-level evidence
                below is still complete and can be used directly.
              </CardContent>
            </Card>
          }
        >
          <AnswerCard
            result={result}
            workspaceId={workspaceId}
            citations={citations}
            onCitation={onCitation}
            onGoToCitation={onGoToCitation}
          />
        </ErrorBoundary>
      ) : (
        result.summary && <SummaryCard result={result} />
      )}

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

      {result.caseSnapshot && <CaseSnapshotCard snapshot={result.caseSnapshot} />}

      {result.labInterpretation && result.labInterpretation.length > 0 && (
        <LabPanel labs={result.labInterpretation} />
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

      {(result.problems || []).map((problem) => (
        <ProblemView
          key={problem.title}
          problem={problem}
          workspaceId={workspaceId}
          citations={citations}
          highlightedCitation={highlightedCitation}
          onCitation={onCitation}
        />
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
              “Not covered” means the loaded guidelines gave no verifiable answer. Read the
              problem-level evidence status to see whether this was a retrieval gap or a guideline
              that was retrieved but did not contain a verifiable recommendation.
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

function AnswerCard({
  result,
  workspaceId,
  citations,
  onCitation,
  onGoToCitation,
}: {
  result: AnalyzeResult;
  workspaceId: string;
  citations: Citation[];
  onCitation: (citation: Citation) => void;
  onGoToCitation: (citationId: string) => void;
}) {
  const answer = normalizeAnswer(result.answer);
  if (!answer) return null;
  return (
    <Card className="border-teal-200">
      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
        <CardTitle className="flex items-center gap-2 text-base">
          <Sparkles className="h-4 w-4 text-teal-600" /> Clinical answer
        </CardTitle>
        <span className="flex flex-wrap items-center gap-2">
          {result.degraded && <Badge tone="warning">degraded ranking</Badge>}
          {answer.mode === "lookup" && <Badge tone="info">verified quote</Badge>}
          <Badge tone={answer.source === "llm" ? "success" : "warning"}>
            {answer.source === "llm" ? "evidence-grounded" : "deterministic fallback"}
          </Badge>
        </span>
      </CardHeader>
      <CardContent className="space-y-4">
        <section>
          <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-500">
            Bottom line
          </h3>
          <CitationText
            text={answer.bottomLine}
            citations={citations}
            onCitation={onCitation}
            className="text-sm leading-relaxed text-slate-800"
          />
        </section>

        {answer.patientApplication && (
          <section>
            <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-500">
              How this applies to the case
            </h3>
            <CitationText
              text={answer.patientApplication}
              citations={citations}
              onCitation={onCitation}
              className="text-sm leading-relaxed text-slate-700"
            />
          </section>
        )}

        {answer.rationale.length > 0 && (
          <section>
            <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-500">
              Clinical rationale
            </h3>
            <ul className="list-disc space-y-1 pl-5 text-sm text-slate-700">
              {answer.rationale.map((item, index) => (
                <li key={`${item.text}-${index}`}>
                  <CitationText
                    text={item.text}
                    citations={citations}
                    onCitation={onCitation}
                  />
                </li>
              ))}
            </ul>
          </section>
        )}

        {answer.medications && answer.medications.length > 0 && (
          <section>
            <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-500">
              Medications and doses
            </h3>
            <div className="overflow-x-auto rounded-lg border border-slate-200">
              <table className="w-full text-xs">
                <thead className="bg-slate-50 text-left text-slate-500">
                  <tr>
                    <th className="p-2">Drug</th>
                    <th className="p-2">Dose</th>
                    <th className="p-2">Route</th>
                    <th className="p-2">Frequency</th>
                    <th className="p-2">Duration</th>
                    <th className="p-2">Monitoring</th>
                  </tr>
                </thead>
                <tbody>
                  {answer.medications.map((medication, index) => (
                    <tr key={`${medication.drug}-${index}`} className="border-t border-slate-100">
                      <td className="p-2 font-medium text-slate-800">{medication.drug}</td>
                      <td className="p-2">{medication.dose || "not specified"}</td>
                      <td className="p-2">{medication.route || "not specified"}</td>
                      <td className="p-2">{medication.frequency || "not specified"}</td>
                      <td className="p-2">{medication.duration || "not specified"}</td>
                      <td className="p-2 text-slate-600">{medication.monitoring || "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {answer.empiricTherapy && answer.empiricTherapy.length > 0 && (
          <section className="rounded-lg border border-amber-200 bg-amber-50 p-3">
            <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-amber-800">
              Empiric therapy
            </h3>
            <ul className="list-disc space-y-1 pl-5 text-xs text-amber-900">
              {answer.empiricTherapy.map((item, index) => (
                <li key={`${item.text}-${index}`}>
                  <CitationText text={item.text} citations={citations} onCitation={onCitation} />
                  <span className="ml-1 text-[10px] uppercase opacity-70">
                    ({item.label.replaceAll("_", " ")})
                  </span>
                  {item.evidenceType === "local_policy" ? (
                    <span className="ml-1 rounded bg-amber-200 px-1 text-[10px] font-semibold uppercase text-amber-900">
                      Local policy
                    </span>
                  ) : null}
                  {item.condition ? (
                    <span className="ml-1 block text-[10px] text-amber-800">
                      Condition: {item.condition}
                    </span>
                  ) : null}
                  {item.sourceTitle ? (
                    <span className="ml-1 block text-[10px] text-amber-700">
                      {item.sourceTitle}
                      {item.section ? ` · ${item.section}` : ""}
                      {item.page ? ` · p.${item.page}` : ""}
                    </span>
                  ) : null}
                  {item.sourceNote ? (
                    <span className="ml-1 block text-[10px] italic text-amber-700">
                      {item.sourceNote}
                    </span>
                  ) : null}
                </li>
              ))}
            </ul>
            <p className="mt-2 text-[10px] text-amber-800">
              Susceptibility, formulary, allergy, renal/hepatic function and local resistance may change the choice.
            </p>
          </section>
        )}

        {answer.conflicts && answer.conflicts.length > 0 && (
          <section className="rounded-lg border border-rose-200 bg-rose-50 p-3">
            <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-rose-800">
              Guideline conflicts
            </h3>
            <ul className="list-disc space-y-1 pl-5 text-xs text-rose-900">
              {answer.conflicts.map((conflict, index) => (
                <li key={`${conflict.topic}-${index}`}>
                  <span className="font-medium">{conflict.topic}</span>
                  {conflict.problem ? ` · ${conflict.problem}` : ""}
                  <span className="block text-[10px]">
                    Supports: {conflict.supports.recommendation}
                    {conflict.supports.citation ? ` [${conflict.supports.citation}]` : ""}
                  </span>
                  <span className="block text-[10px]">
                    Opposes: {conflict.opposes.recommendation}
                    {conflict.opposes.citation ? ` [${conflict.opposes.citation}]` : ""}
                  </span>
                </li>
              ))}
            </ul>
            <p className="mt-2 text-[10px] text-rose-800">
              Both passages passed verification. Resolve using the newer, more specific guideline and local protocol.
            </p>
          </section>
        )}

        <AbbreviationCard entries={answer.abbreviations} workspaceId={workspaceId} />

        {answer.uncertainty.length > 0 && (
          <section className="rounded-lg border border-amber-200 bg-amber-50 p-3">
            <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-amber-800">
              Uncertainty and evidence limits
            </h3>
            <ul className="list-disc space-y-1 pl-5 text-xs text-amber-900">
              {answer.uncertainty.map((item, index) => (
                <li key={`${item}-${index}`}>{item}</li>
              ))}
            </ul>
          </section>
        )}

        {answer.missingData.length > 0 && (
          <section>
            <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-500">
              Missing data
            </h3>
            <ul className="list-disc space-y-1 pl-5 text-xs text-slate-600">
              {answer.missingData.map((item, index) => (
                <li key={`${item}-${index}`}>{item}</li>
              ))}
            </ul>
          </section>
        )}

        {answer.nextSteps.length > 0 && (
          <section>
            <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-500">
              Next steps
            </h3>
            <ul className="list-disc space-y-1 pl-5 text-sm text-slate-700">
              {answer.nextSteps.map((item, index) => (
                <li key={`${item}-${index}`}>
                  <CitationText text={item} citations={citations} onCitation={onCitation} />
                </li>
              ))}
            </ul>
          </section>
        )}

        <div className="flex flex-wrap items-center gap-2 border-t border-slate-100 pt-3">
          <span className="text-[11px] font-semibold text-slate-500">Citations</span>
          {answer.citations.map((citationId) => {
            const citation = citations.find((item) => item.id === citationId);
            return citation ? (
              <Button
                key={citationId}
                type="button"
                variant="outline"
                size="sm"
                className="h-6 px-2 text-[11px]"
                onClick={() => onCitation(citation)}
              >
                {citationId}
              </Button>
            ) : (
              <Badge key={citationId} tone="danger">
                {citationId} unresolved
              </Badge>
            );
          })}
          <span className="ml-auto text-[11px] text-slate-400">
            Click a citation to jump to the evidence card or open the indexed chunk.
          </span>
        </div>
        <p className="text-[11px] text-slate-400">
          Generated only from verified guideline items and the confirmed case snapshot. Unsupported
          claims are removed or flagged. This is decision support, not a substitute for clinical
          judgement.
        </p>
        <div className="flex flex-wrap gap-2">
          {answer.citations.slice(0, 3).map((citationId) => (
            <Button
              key={`jump-${citationId}`}
              type="button"
              variant="ghost"
              size="sm"
              className="h-6 px-2 text-[11px]"
              onClick={() => onGoToCitation(citationId)}
            >
              <LocateFixed className="mr-1 h-3 w-3" /> Jump to {citationId}
            </Button>
          ))}
        </div>
      </CardContent>
    </Card>
  );
}

function CitationText({
  text,
  citations,
  onCitation,
  className,
}: {
  text: unknown;
  citations: Citation[];
  onCitation: (citation: Citation) => void;
  className?: string;
}) {
  // Models sometimes emit full-width 【C1】 brackets instead of [C1].
  const parts = String(text ?? "").split(/(\[C\d+\]|【C\d+】)/g);
  return (
    <span className={cn("whitespace-pre-wrap", className)}>
      {parts.map((part, index) => {
        const match = /^(?:\[|【)(C\d+)(?:\]|】)$/.exec(part);
        if (!match) return <span key={index}>{part}</span>;
        const citation = citations.find((item) => item.id === match[1]);
        if (!citation) {
          return (
            <span key={index} className="text-rose-600">
              {part}
            </span>
          );
        }
        return (
          <button
            key={index}
            type="button"
            onClick={() => onCitation(citation)}
            className="mx-0.5 inline-flex items-center rounded bg-teal-100 px-1.5 py-0.5 text-[11px] font-semibold text-teal-800 hover:bg-teal-200"
            title={`${citation.label} · ${citation.section} · p.${citation.page}`}
          >
            {match[1]}
          </button>
        );
      })}
    </span>
  );
}

function CitationModal({
  citation,
  workspaceId,
  onClose,
  onGoToAnswer,
  onOpenChunk,
  onOpenPdf,
}: {
  citation: Citation;
  workspaceId: string;
  onClose: () => void;
  onGoToAnswer: (citationId: string) => void;
  onOpenChunk: () => void;
  onOpenPdf: () => void;
}) {
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/30 p-4"
      role="dialog"
      aria-modal="true"
      aria-label={`Citation ${citation.id}`}
    >
      <Card className="w-full max-w-lg">
        <CardHeader className="flex flex-row items-start justify-between gap-3">
          <div>
            <CardTitle className="text-base">Citation {citation.id}</CardTitle>
            <p className="mt-1 text-xs text-slate-500">
              {citation.label} · {citation.section || "General"} · p.{citation.page || "—"}
            </p>
          </div>
          <Button variant="ghost" size="sm" onClick={onClose} aria-label="Close citation">
            <X className="h-4 w-4" />
          </Button>
        </CardHeader>
        <CardContent className="space-y-3">
          <div className="flex flex-wrap gap-1.5 text-[11px]">
            {citation.sourceStatus && <Badge tone="neutral">{citation.sourceStatus}</Badge>}
            {citation.indexStatus && (
              <Badge tone={citation.indexStatus === "indexed" ? "success" : "warning"}>
                {citation.indexStatus}
              </Badge>
            )}
            {citation.table && <Badge tone="info">TABLE</Badge>}
            {citation.score != null && <Badge tone="neutral">score {citation.score.toFixed(3)}</Badge>}
            {citation.draft && <Badge tone="draft">DRAFT</Badge>}
          </div>
          {citation.excerpt && (
            <p className="rounded-md bg-slate-50 p-3 font-mono text-[11px] leading-relaxed text-slate-600">
              {citation.excerpt}
            </p>
          )}
          {citation.indexStatus !== "indexed" && (
            <p className="text-xs text-amber-700">
              This source is not currently indexed. It may not be retrievable in future searches.
            </p>
          )}
          <div className="grid gap-2">
            <Button variant="outline" onClick={() => onGoToAnswer(citation.id)}>
              <LocateFixed className="mr-2 h-4 w-4" /> In this answer
            </Button>
            <Button
              variant="outline"
              onClick={onOpenChunk}
              disabled={!citation.documentId || !citation.chunkId}
            >
              <FileText className="mr-2 h-4 w-4" /> Open indexed chunk
            </Button>
            <Button
              variant="outline"
              onClick={onOpenPdf}
              disabled={!citation.documentId || !citation.page}
            >
              <ExternalLink className="mr-2 h-4 w-4" /> Open PDF page
            </Button>
          </div>
          <p className="text-[11px] text-slate-400">Workspace {workspaceId}</p>
        </CardContent>
      </Card>
    </div>
  );
}

function ProblemView({
  problem,
  workspaceId,
  citations,
  highlightedCitation,
  onCitation,
}: {
  problem: Problem;
  workspaceId: string;
  citations: Citation[];
  highlightedCitation: string | null;
  onCitation: (citation: Citation) => void;
}) {
  const statusTone =
    problem.status === "ok"
      ? "success"
      : problem.status === "partial"
        ? "warning"
        : problem.status === "no_evidence"
          ? "danger"
          : problem.status === "unverified"
            ? "warning"
            : "neutral";
  return (
    <Card>
      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
        <CardTitle className="text-base">{problem.title}</CardTitle>
        <div className="flex flex-wrap items-center gap-1.5">
          <Badge tone={statusTone}>{problem.status.replaceAll("_", " ")}</Badge>
          {problem.missingFacets && problem.missingFacets.length > 0 && (
            <Badge tone="warning">missing: {problem.missingFacets.join(", ")}</Badge>
          )}
        </div>
      </CardHeader>
      <CardContent className="space-y-3">
        {problem.notCoveredReason && problem.status !== "ok" && (
          <p className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
            {notCoveredMessage(problem)}
          </p>
        )}
        {problem.status === "partial" && (
          <p className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
            The answer below is based on partial evidence. Missing facets:{" "}
            {(problem.missingFacets || []).join(", ") || "not specified"}.
          </p>
        )}
        {problem.items.length === 0 && problem.status !== "ok" && (
          <p className="text-sm text-slate-500">No verified statement for this problem.</p>
        )}
        {problem.items.map((item, index) => (
          <ItemView key={`${item.quote}-${index}`} item={item} citations={citations} onCitation={onCitation} />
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
        <ProblemEvidence
          problem={problem}
          workspaceId={workspaceId}
          highlightedCitation={highlightedCitation}
          onCitation={onCitation}
        />
      </CardContent>
    </Card>
  );
}

function notCoveredMessage(problem: Problem): string {
  if (problem.notCoveredReason === "no_evidence") {
    return "No relevant guideline passage was retrieved for this problem. This is a retrieval gap, not proof that the guideline is silent.";
  }
  if (problem.notCoveredReason === "no_verified_quote") {
    return "Guideline passages were retrieved, but none contained a verifiable recommendation for this problem.";
  }
  if (problem.notCoveredReason === "retrieval_error") {
    return "Retrieval failed for this problem. No conclusion can be drawn.";
  }
  if (problem.notCoveredReason === "partial_evidence") {
    return "The evidence set is incomplete. Read the missing facets before acting.";
  }
  return "No verified statement for this problem.";
}

function ProblemEvidence({
  problem,
  workspaceId,
  highlightedCitation,
  onCitation,
}: {
  problem: Problem;
  workspaceId: string;
  highlightedCitation: string | null;
  onCitation: (citation: Citation) => void;
}) {
  if (!problem.sources?.length && !problem.queries?.length) return null;
  return (
    <details
      open={problem.status !== "ok"}
      className="rounded-lg border border-slate-200 bg-slate-50 p-3"
    >
      <summary className="flex cursor-pointer items-center gap-2 text-xs font-semibold text-slate-700">
        <FileText className="h-3.5 w-3.5" /> Retrieved evidence
        {problem.sources?.length ? ` (${problem.sources.length})` : ""}
        {problem.diagnostic && <Badge tone="warning">diagnostic only</Badge>}
      </summary>
      <div className="mt-3 space-y-2">
        {problem.queries && problem.queries.length > 0 && (
          <div className="text-[11px] text-slate-500">
            <span className="font-semibold text-slate-700">Queries: </span>
            {problem.queries.join(" · ")}
          </div>
        )}
        {problem.facets && problem.facets.length > 0 && (
          <div className="flex flex-wrap gap-1.5 text-[11px]">
            {problem.facets.map((facet) => (
              <Badge key={`${facet.name}-${facet.query}`} tone={facet.covered ? "success" : "warning"}>
                {facet.name}
              </Badge>
            ))}
          </div>
        )}
        {problem.sources?.map((source) => {
          const citationId = source.citationId || source.id;
          const citation: Citation = {
            id: citationId,
            chunkId: source.chunkId,
            documentId: source.documentId,
            label: source.label,
            section: source.section,
            page: source.page,
            strength: source.strength,
            draft: source.draft,
            score: source.score ?? undefined,
            sourceStatus: source.sourceStatus,
            indexStatus: source.indexStatus,
            table: source.table,
            bbox: source.bbox,
            excerpt: source.excerpt,
            diagnostic: source.diagnostic,
          };
          return (
            <div
              key={`${source.id}-${source.chunkId || source.excerpt}`}
              id={`citation-${citationId}`}
              className={cn(
                "rounded-md border border-slate-200 bg-white p-2 transition-shadow",
                highlightedCitation === citationId && "ring-2 ring-teal-400",
              )}
            >
              <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                <button
                  type="button"
                  onClick={() => onCitation(citation)}
                  className="rounded bg-teal-100 px-1.5 py-0.5 font-semibold text-teal-800 hover:bg-teal-200"
                >
                  {citationId}
                </button>
                <Badge tone="neutral">{source.label}</Badge>
                {source.section && <span className="text-slate-500">{source.section}</span>}
                {source.page && <span className="text-slate-500">p.{source.page}</span>}
                {source.score != null && (
                  <span className="text-slate-500">score {source.score.toFixed(3)}</span>
                )}
                {source.strength && <Badge tone="neutral">{source.strength}</Badge>}
                {source.draft && <Badge tone="draft">DRAFT</Badge>}
                {source.table && <Badge tone="info">TABLE</Badge>}
                {source.diagnostic && <Badge tone="warning">diagnostic only</Badge>}
              </div>
              {source.excerpt && (
                <p className="mt-1.5 text-[11px] leading-relaxed text-slate-600">
                  {source.excerpt}
                </p>
              )}
              {source.documentId && source.chunkId && (
                <a
                  href={`/w/${workspaceId}/documents/${source.documentId}/chunks?chunkId=${source.chunkId}`}
                  className="mt-1.5 inline-flex items-center gap-1 text-[11px] text-teal-700 hover:underline"
                >
                  <ExternalLink className="h-3 w-3" /> Open indexed chunk
                </a>
              )}
            </div>
          );
        })}
        {(!problem.sources || problem.sources.length === 0) && (
          <p className="text-xs text-slate-500">No sources were retrieved for this problem.</p>
        )}
      </div>
    </details>
  );
}

function ItemView({
  item,
  citations,
  onCitation,
}: {
  item: AnswerItem;
  citations: Citation[];
  onCitation: (citation: Citation) => void;
}) {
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
              <button
                type="button"
                onClick={() => onCitation(item.citation!)}
                className="rounded bg-teal-100 px-1.5 py-0.5 font-semibold text-teal-800 hover:bg-teal-200"
              >
                {item.citation.id}
              </button>
              <Badge tone="neutral">{item.citation.label}</Badge>
              {item.citation.section && <span className="text-slate-500">{item.citation.section}</span>}
              <span className="text-slate-500">p.{item.citation.page}</span>
              {item.citation.strength && <Badge tone="neutral">{item.citation.strength}</Badge>}
              {item.citation.draft && <Badge tone="draft">DRAFT</Badge>}
              {item.citation.indexStatus && (
                <Badge tone={item.citation.indexStatus === "indexed" ? "success" : "warning"}>
                  {item.citation.indexStatus}
                </Badge>
              )}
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
  const verifiedItems = result.problems.reduce(
    (total, problem) => total + (problem.items?.length || 0),
    0,
  );
  const rejectedItems = result.problems.reduce(
    (total, problem) => total + (problem.unverified?.length || 0),
    0,
  );
  const coveredProblems = result.problems.filter(
    (problem) => problem.status === "ok" || problem.status === "partial",
  ).length;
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
        <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
          <Badge tone={coveredProblems === result.problems.length ? "success" : "warning"}>
            Problems covered: {coveredProblems}/{result.problems.length}
          </Badge>
          <Badge tone="success">Verified items: {verifiedItems}</Badge>
          <Badge tone={rejectedItems > 0 ? "danger" : "neutral"}>
            Rejected by verifier: {rejectedItems}
          </Badge>
          {result.citations && (
            <Badge tone="info">Cited sources: {result.citations.length}</Badge>
          )}
        </div>
        {result.summary_citations && result.summary_citations.length > 0 && (
          <div className="flex flex-wrap gap-1.5">
            {result.summary_citations.map((citation) => (
              <Badge key={citation} tone="info">
                {citation}
              </Badge>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  );
}

function LabPanel({ labs }: { labs: LabInterpretation[] }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2 text-base">
          <Stethoscope className="h-4 w-4 text-teal-600" /> Lab interpretation
        </CardTitle>
      </CardHeader>
      <CardContent className="overflow-x-auto">
        <table className="w-full text-xs">
          <thead className="text-left text-slate-500">
            <tr>
              <th className="py-1 pr-3">Test</th>
              <th className="py-1 pr-3">Value</th>
              <th className="py-1 pr-3">Range</th>
              <th className="py-1 pr-3">Flag</th>
              <th className="py-1">Interpretation / drug link</th>
            </tr>
          </thead>
          <tbody>
            {labs.map((lab, index) => (
              <tr key={`${lab.test}-${index}`} className="border-t border-slate-100">
                <td className="py-1 pr-3 font-medium text-slate-800">{lab.label}</td>
                <td className="py-1 pr-3">
                  {lab.value} {lab.unit}
                </td>
                <td className="py-1 pr-3 text-slate-500">
                  {lab.referenceLow != null && lab.referenceHigh != null
                    ? `${lab.referenceLow}–${lab.referenceHigh}`
                    : "—"}
                </td>
                <td className="py-1 pr-3">
                  <Badge
                    tone={
                      lab.critical
                        ? "danger"
                        : lab.flag === "normal"
                          ? "success"
                          : "warning"
                    }
                  >
                    {lab.flag}
                  </Badge>
                </td>
                <td className="py-1 text-slate-600">
                  {lab.interpretation || "Within the reference range."}
                  {lab.drugLinks.length > 0 && (
                    <span className="block text-[11px] text-amber-700">
                      {lab.drugLinks.join("; ")}
                    </span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="mt-2 text-[11px] text-slate-400">
          Reference ranges are adult ranges; confirm pediatric, pregnancy and laboratory-specific
          ranges locally.
        </p>
      </CardContent>
    </Card>
  );
}

function CaseSnapshotCard({ snapshot }: { snapshot: CaseSnapshot }) {  return (
    <details className="rounded-xl border border-teal-200 bg-teal-50/40 p-4">
      <summary className="flex cursor-pointer items-center gap-2 text-sm font-semibold text-teal-900">
        <Stethoscope className="h-4 w-4" /> Confirmed case understanding
      </summary>
      <div className="mt-3 space-y-2 text-xs text-slate-700">
        {snapshot.summary && <p>{snapshot.summary}</p>}
        {snapshot.patients.map((patient, index) => (
          <PatientSummary key={`${patient.label}-${index}`} patient={patient} />
        ))}
        {snapshot.warnings.length > 0 && (
          <ul className="list-disc pl-5 text-amber-800">
            {snapshot.warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        )}
      </div>
    </details>
  );
}

function PatientSummary({ patient }: { patient: PatientSnapshot }) {
  const vitals = Object.entries(patient.vitals || {}).filter(
    ([, value]) => value != null && value !== "",
  );
  const labs = Object.entries(patient.labs || {}).filter(
    ([key, value]) => key !== "other" && value != null && value !== "",
  );
  return (
    <div className="rounded-lg border border-teal-100 bg-white p-3">
      <div className="flex flex-wrap items-center gap-2">
        <Badge tone="info">{patient.label}</Badge>
        <span>
          {patient.age.value ?? "?"} {patient.age.unit || "years"} · {patient.sexAtBirth || "sex unknown"}
        </span>
        {patient.pregnant != null && (
          <Badge tone={patient.pregnant ? "warning" : "neutral"}>
            {patient.pregnant ? "pregnant" : "not pregnant"}
          </Badge>
        )}
      </div>
      {patient.conditions.length > 0 && (
        <p className="mt-1">
          <span className="font-semibold">Conditions: </span>
          {patient.conditions.join(", ")}
        </p>
      )}
      {patient.redFlags.length > 0 && (
        <p className="mt-1">
          <span className="font-semibold">Red flags: </span>
          {patient.redFlags.join(", ")}
        </p>
      )}
      {(patient.symptoms || []).length > 0 && (
        <p className="mt-1">
          <span className="font-semibold">Symptoms: </span>
          {(patient.symptoms || []).join(", ")}
        </p>
      )}
      {(patient.availableResources || []).length > 0 && (
        <p className="mt-1">
          <span className="font-semibold">Available: </span>
          {(patient.availableResources || []).join(", ")}
        </p>
      )}
      {vitals.length > 0 && (
        <p className="mt-1">
          <span className="font-semibold">Vitals: </span>
          {vitals.map(([key, value]) => `${key} ${value}`).join(", ")}
        </p>
      )}
      {labs.length > 0 && (
        <p className="mt-1">
          <span className="font-semibold">Labs: </span>
          {labs.map(([key, value]) => `${key} ${String(value)}`).join(", ")}
        </p>
      )}
      {patient.medications.length > 0 && (
        <p className="mt-1">
          <span className="font-semibold">Medications: </span>
          {patient.medications.map((med) => med.name).join(", ")}
        </p>
      )}
      {patient.missing.length > 0 && (
        <p className="mt-1 text-amber-800">
          <span className="font-semibold">Missing: </span>
          {patient.missing.join(", ")}
        </p>
      )}
    </div>
  );
}

function DdiStatusBadge({ status }: { status?: string }) {
  const tone =
    status === "found_ddi_and_lxp" || status === "found_ddi"
      ? "danger"
      : status === "found_lxp_only"
        ? "warning"
        : "neutral";
  return (
    <Badge tone={tone}>
      {status === "unknown_not_found"
        ? "unknown — not found"
        : (status || "unknown").replaceAll("_", " ")}
    </Badge>
  );
}

function DrugPlaneEvidenceCard({ plane }: { plane: DrugPlanePreview }) {
  const sections = plane.drugSectionEvidence || [];
  const screens = plane.drugSafetyChecks || [];
  const checklists = plane.checklistItems || [];
  const calculators = plane.calculatorResults || [];
  const products = (plane.localProducts || []).flatMap((bundle) => bundle.products || []);
  const errors = plane.errors || [];
  if (
    !sections.length &&
    !screens.length &&
    !checklists.length &&
    !calculators.length &&
    !products.length &&
    !errors.length
  ) {
    return null;
  }
  return (
    <div className="mt-2 space-y-2 rounded-lg border border-amber-200 bg-amber-50/40 p-3">
      <div className="flex flex-wrap items-center gap-2 text-[11px] font-semibold uppercase tracking-wide text-amber-800">
        Drug plane evidence
        <Badge tone="warning">not guideline evidence</Badge>
      </div>
      {sections.length > 0 && (
        <div className="space-y-1">
          <div className="text-[11px] font-semibold text-slate-600">
            DRUG SECTION / DRUG LABEL ({sections.length})
          </div>
          <div className="space-y-1">
            {sections.map((hit, index) => (
              <details
                key={index}
                className="rounded border border-amber-200 bg-white px-2 py-1 text-xs"
              >
                <summary className="flex cursor-pointer flex-wrap items-center gap-1.5">
                  <Badge tone="warning">
                    {(hit.evidenceClass || "drug_section").toUpperCase()}
                  </Badge>
                  <span className="font-semibold text-slate-800">
                    {hit.canonicalName || hit.drugId}
                  </span>
                  <span className="text-slate-500">{hit.sectionLabel}</span>
                  {hit.source && (
                    <span className="text-slate-400">
                      {hit.source}:{hit.sourceDocId}
                    </span>
                  )}
                  {hit.population && <span className="text-slate-400">{hit.population}</span>}
                  <Badge
                    tone={
                      hit.reviewStatus === "pharmacist_approved" ? "success" : "neutral"
                    }
                  >
                    {hit.reviewStatus || "unreviewed"}
                  </Badge>
                </summary>
                <pre className="mt-1 max-h-48 overflow-auto whitespace-pre-wrap break-words rounded bg-slate-50 p-2 font-mono text-[11px] text-slate-700">
                  {hit.text}
                </pre>
              </details>
            ))}
          </div>
        </div>
      )}
      {screens.length > 0 && (
        <div className="space-y-1">
          <div className="text-[11px] font-semibold text-slate-600">
            DDI CHECK (unknown ≠ safe)
          </div>
          {screens.map((screen, index) => (
            <div
              key={index}
              className="space-y-1 rounded border border-amber-200 bg-white p-2 text-xs"
            >
              {screen.status === "blocked_missing_medications" && (
                <Badge tone="danger">blocked: medication list missing</Badge>
              )}
              {(screen.pairs || []).map((pair) => (
                <div key={pair.pairKey} className="rounded bg-slate-50 p-1.5">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="font-mono">{pair.pairKey}</span>
                    <DdiStatusBadge status={pair.status} />
                    {(pair.foundIn || []).map((source) => (
                      <Badge key={source} tone="neutral">
                        {source}
                      </Badge>
                    ))}
                  </div>
                  {(pair.records || []).map((record, rIndex) => (
                    <div key={rIndex} className="mt-1 text-slate-600">
                      <Badge tone={record.severityLabel === "Major" ? "danger" : "warning"}>
                        {record.severityLabel}
                      </Badge>{" "}
                      {record.summary}
                      {record.management ? ` Management: ${record.management}` : ""}
                    </div>
                  ))}
                  {(pair.lxpEvidence || []).slice(0, 1).map((section, sIndex) => (
                    <div key={sIndex} className="mt-1 text-slate-600">
                      LXP {section.sectionLabel}: {(section.text || "").slice(0, 240)}
                    </div>
                  ))}
                </div>
              ))}
              {(screen.unknownPairs || []).length > 0 && (
                <div className="text-slate-500">
                  Unknown pairs: {(screen.unknownPairs || []).join(", ")}
                </div>
              )}
              {(screen.warnings || []).map((warning, wIndex) => (
                <div key={wIndex} className="text-amber-700">
                  {warning}
                </div>
              ))}
            </div>
          ))}
        </div>
      )}
      {checklists.length > 0 && (
        <div className="text-xs">
          <span className="text-[11px] font-semibold text-slate-600">
            CHECKLIST (5MCC — plan structure only){" "}
          </span>
          {checklists.map((item, index) => (
            <Badge key={index} tone="neutral" className="mr-1">
              cco:{item.conditionId} {item.name}
            </Badge>
          ))}
        </div>
      )}
      {calculators.length > 0 && (
        <div className="space-y-1 text-xs">
          <div className="text-[11px] font-semibold text-slate-600">
            CALCULATOR (deterministic)
          </div>
          {calculators.map((calc, index) => (
            <div key={index} className="rounded border border-emerald-200 bg-white px-2 py-1">
              <span className="font-mono">{calc.calculator}</span>{" "}
              <Badge
                tone={
                  calc.status === "ok"
                    ? "success"
                    : calc.status === "incomplete"
                      ? "warning"
                      : "danger"
                }
              >
                {calc.status}
              </Badge>{" "}
              {calc.score != null && <span>score {calc.score}</span>}
              {calc.value != null && (
                <span>
                  value {calc.value} {calc.units}
                </span>
              )}
              {(calc.missing_fields || []).length > 0 && (
                <span className="text-slate-500">
                  {" "}
                  missing: {(calc.missing_fields || []).join(", ")}
                </span>
              )}
            </div>
          ))}
        </div>
      )}
      {products.length > 0 && (
        <div className="text-xs">
          <div className="text-[11px] font-semibold text-slate-600">
            PRODUCT (Egypt catalog — availability only)
          </div>
          {products.slice(0, 8).map((product, index) => (
            <div key={index} className="text-slate-600">
              {product.name} · {product.form} · {product.price} {product.currency || "EGP"}
            </div>
          ))}
        </div>
      )}
      {errors.length > 0 && (
        <div className="text-xs text-rose-600">
          {errors.map((error, index) => (
            <div key={index}>
              {error.route}: {error.error}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function RetrievalPreviewCard({
  preview,
  onBack,
  onContinue,
  busy,
}: {
  preview: RetrievalPreviewResponse;
  onBack: () => void;
  onContinue: () => void;
  busy: boolean;
}) {
  return (
    <Card className="mb-6 border-indigo-200">
      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
        <CardTitle className="flex items-center gap-2 text-base">
          <FileText className="h-4 w-4 text-indigo-600" /> Retrieved chunks per query
        </CardTitle>
        <div className="flex flex-wrap items-center gap-1.5 text-xs">
          <Badge tone="success">LLM calls: 0</Badge>
          {preview.drugKbEnabled && <Badge tone="warning">drug plane on</Badge>}
          {preview.retrieval?.topK != null && (
            <Badge tone="neutral">topK {preview.retrieval.topK}</Badge>
          )}
          <Badge tone="neutral">local embeddings only</Badge>
        </div>
      </CardHeader>
      <CardContent className="space-y-4">
        <p className="text-xs text-slate-500">
          These are the chunks retrieved for each approved sub-query (no LLM has been called yet).
          Review them, go back to edit queries, or continue to the LLM drafting step.
        </p>
        {preview.problems.map((problem, pIndex) => (
          <div key={pIndex} className="space-y-2">
            <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
              Problem {pIndex + 1}
            </div>
            <div className="text-sm font-semibold text-slate-800">{problem.title}</div>
            {problem.queries.map((item, qIndex) => (
              <div
                key={qIndex}
                className="overflow-hidden rounded-lg border border-slate-200 bg-white"
              >
                <div className="flex flex-wrap items-center gap-2 bg-slate-50 px-3 py-2 text-xs">
                  <span className="font-mono text-slate-800">{item.query}</span>
                  <Badge tone="neutral">{item.count} chunks</Badge>
                  {item.gateZone && (
                    <Badge
                      tone={
                        item.gateZone === "pass"
                          ? "success"
                          : item.gateZone === "gray"
                            ? "warning"
                            : "danger"
                      }
                    >
                      gate: {item.gateZone}
                    </Badge>
                  )}
                  {item.error && <Badge tone="danger">{item.error}</Badge>}
                </div>
                {item.chunks.length === 0 ? (
                  <p className="px-3 py-2 text-xs text-slate-500">
                    No chunks retrieved for this query.
                  </p>
                ) : (
                  <div className="divide-y divide-slate-100">
                    {item.chunks.map((chunk, cIndex) => (
                      <details key={cIndex} className="px-3 py-2 text-xs">
                        <summary className="flex cursor-pointer flex-wrap items-center gap-2">
                          <span className="font-mono font-semibold text-slate-500">
                            #{cIndex + 1}
                          </span>
                          <span className="font-medium text-slate-800">{chunk.label}</span>
                          <span className="text-slate-500">
                            {chunk.section} · p.{chunk.page}
                          </span>
                          {chunk.table && <Badge tone="info">TABLE</Badge>}
                          {typeof chunk.score === "number" && (
                            <Badge tone="neutral">score {chunk.score.toFixed(3)}</Badge>
                          )}
                        </summary>
                        <pre className="mt-2 max-h-56 overflow-auto whitespace-pre-wrap break-words rounded bg-slate-50 p-2 font-mono text-[11px] text-slate-700">
                          {chunk.text}
                        </pre>
                      </details>
                    ))}
                  </div>
                )}
              </div>
            ))}
            {problem.drugPlane && <DrugPlaneEvidenceCard plane={problem.drugPlane} />}
          </div>
        ))}
        <div className="flex flex-wrap justify-end gap-2">
          <Button variant="outline" onClick={onBack} disabled={busy}>
            Back to plan
          </Button>
          <Button onClick={onContinue} disabled={busy}>
            {busy ? <Spinner /> : <CheckCircle2 className="h-4 w-4" />} Continue to LLM answer
          </Button>
        </div>
      </CardContent>
    </Card>
  );
}

function PlanValidationCard({
  problems,
  onChange,
  onApprove,
  onRegenerate,
  onCancel,
  busy,
  maxQueries,
  planSource,
  provider,
  model,
}: {
  problems: PlanProblem[];
  onChange: (problems: PlanProblem[]) => void;
  onApprove: () => void;
  onRegenerate: () => void;
  onCancel: () => void;
  busy: boolean;
  maxQueries: number;
  planSource?: string;
  provider?: string;
  model?: string | null;
}) {
  const update = (index: number, updater: (problem: PlanProblem) => void) => {
    const next = problems.map((problem) => ({
      title: problem.title,
      queries: [...problem.queries],
      subQueries: problem.subQueries
        ? problem.subQueries.map((sq) => ({
            query: sq.query,
            route: sq.route,
            params: { ...(sq.params || {}) },
          }))
        : undefined,
    }));
    updater(next[index]);
    onChange(next);
  };
  const invalid = problems.some((problem) =>
    problem.subQueries
      ? problem.subQueries.filter((sq) => sq.query.trim()).length === 0
      : problem.queries.map((query) => query.trim()).filter(Boolean).length === 0,
  );
  const overLimit = problems.some((problem) =>
    problem.subQueries
      ? problem.subQueries.filter((sq) => sq.route === "guideline_rag").length > maxQueries ||
        problem.subQueries.length > 20
      : problem.queries.length > maxQueries,
  );
  return (
    <Card className="mb-6 border-sky-200">
      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
        <CardTitle className="flex items-center gap-2 text-base">
          <Brain className="h-4 w-4 text-sky-600" /> Validate search plan
        </CardTitle>
        <div className="flex flex-wrap items-center gap-1.5 text-xs">
          {planSource && <Badge tone="info">plan: {planSource}</Badge>}
          {provider && (
            <Badge tone="neutral">
              {provider}
              {model ? ` · ${model}` : ""}
            </Badge>
          )}
          <Badge tone="neutral">max {maxQueries} queries/problem</Badge>
        </div>
      </CardHeader>
      <CardContent className="space-y-4">
        <p className="text-xs text-slate-500">
          The LLM proposed these problems and sub-queries. Edit, remove or add queries, then
          approve to start retrieval and drafting. Retrieval uses exactly the queries below.
        </p>
        {problems.map((problem, pIndex) => (
          <div
            key={pIndex}
            className="rounded-lg border border-slate-200 bg-white p-3"
          >
            <div className="mb-1 flex items-center justify-between gap-2">
              <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                Problem {pIndex + 1}
              </div>
              {problems.length > 1 && (
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => onChange(problems.filter((_, index) => index !== pIndex))}
                  disabled={busy}
                  title="Remove problem"
                >
                  <X className="h-4 w-4" />
                </Button>
              )}
            </div>
            <div className="mb-3">
              <Label
                htmlFor={`problem-title-${pIndex}`}
                className="text-[11px] text-slate-500"
              >
                Problem title
              </Label>
              <Input
                id={`problem-title-${pIndex}`}
                value={problem.title}
                className="font-semibold"
                onChange={(event) =>
                  update(pIndex, (item) => {
                    item.title = event.target.value;
                  })
                }
                disabled={busy}
                aria-label={`Problem ${pIndex + 1} title`}
              />
            </div>
            <div className="border-l-2 border-sky-100 pl-3">
              <div className="mb-1 flex flex-wrap items-center gap-2 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                Sub-queries for this problem
                <Badge tone="neutral">
                  {(problem.subQueries ? problem.subQueries.length : problem.queries.length)}/
                  {problem.subQueries ? 20 : maxQueries}
                </Badge>
                {problem.subQueries && (
                  <span className="normal-case tracking-normal text-slate-400">
                    route badges are editable
                  </span>
                )}
              </div>
              {problem.subQueries ? (
                <div className="space-y-2">
                  {problem.subQueries.map((sq, qIndex) => (
                    <div key={qIndex} className="flex flex-wrap items-center gap-2">
                      <Input
                        value={sq.query}
                        onChange={(event) =>
                          update(pIndex, (item) => {
                            if (item.subQueries) {
                              item.subQueries[qIndex].query = event.target.value;
                            }
                          })
                        }
                        disabled={busy}
                        placeholder="Search query…"
                        className="min-w-[220px] flex-1"
                        aria-label={`Problem ${pIndex + 1} sub-query ${qIndex + 1}`}
                      />
                      <select
                        value={sq.route}
                        onChange={(event) =>
                          update(pIndex, (item) => {
                            if (item.subQueries) {
                              item.subQueries[qIndex].route = event.target.value;
                            }
                          })
                        }
                        disabled={busy}
                        aria-label={`Problem ${pIndex + 1} sub-query ${qIndex + 1} route`}
                        className="h-9 rounded-md border border-slate-200 bg-white px-2 text-xs font-semibold text-slate-700"
                      >
                        {SUBQUERY_ROUTES.map((route) => (
                          <option key={route.value} value={route.value}>
                            {route.label}
                          </option>
                        ))}
                      </select>
                      <Badge
                        tone={
                          SUBQUERY_ROUTES.find((route) => route.value === sq.route)?.tone ||
                          "neutral"
                        }
                      >
                        {routeLabel(sq.route)}
                      </Badge>
                      <Button
                        variant="ghost"
                        size="sm"
                        onClick={() =>
                          update(pIndex, (item) => {
                            item.subQueries?.splice(qIndex, 1);
                          })
                        }
                        disabled={busy || (problem.subQueries?.length || 0) <= 1}
                        title="Remove sub-query"
                      >
                        <X className="h-4 w-4" />
                      </Button>
                    </div>
                  ))}
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() =>
                      update(pIndex, (item) => {
                        item.subQueries?.push({
                          query: "",
                          route: "guideline_rag",
                          params: {},
                        });
                      })
                    }
                    disabled={busy || (problem.subQueries?.length || 0) >= 20}
                  >
                    + Add sub-query
                  </Button>
                </div>
              ) : (
                <div className="space-y-2">
                  {problem.queries.map((query, qIndex) => (
                    <div key={qIndex} className="flex items-center gap-2">
                      <Input
                        value={query}
                        onChange={(event) =>
                          update(pIndex, (item) => {
                            item.queries[qIndex] = event.target.value;
                          })
                        }
                        disabled={busy}
                        placeholder="Search query…"
                        aria-label={`Problem ${pIndex + 1} query ${qIndex + 1}`}
                      />
                      <Button
                        variant="ghost"
                        size="sm"
                        onClick={() =>
                          update(pIndex, (item) => {
                            item.queries.splice(qIndex, 1);
                          })
                        }
                        disabled={busy || problem.queries.length <= 1}
                        title="Remove query"
                      >
                        <X className="h-4 w-4" />
                      </Button>
                    </div>
                  ))}
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() =>
                      update(pIndex, (item) => {
                        item.queries.push("");
                      })
                    }
                    disabled={busy || problem.queries.length >= maxQueries}
                  >
                    + Add query
                  </Button>
                </div>
              )}
            </div>
          </div>
        ))}
        {(invalid || overLimit) && (
          <p className="text-xs text-rose-600">
            {invalid
              ? "Every problem needs at least one non-empty query."
              : `Each problem can have at most ${maxQueries} queries.`}
          </p>
        )}
        <div className="flex flex-wrap justify-end gap-2">
          <Button variant="ghost" onClick={onCancel} disabled={busy}>
            Cancel
          </Button>
          <Button variant="outline" onClick={onRegenerate} disabled={busy}>
            {busy ? <Spinner /> : <RefreshCw className="h-4 w-4" />} Regenerate plan
          </Button>
          <Button onClick={onApprove} disabled={busy || invalid || overLimit}>
            {busy ? <Spinner /> : <CheckCircle2 className="h-4 w-4" />} Approve &amp; retrieve chunks
          </Button>
        </div>
      </CardContent>
    </Card>
  );
}

function CaseSnapshotEditor({
  snapshot,
  onChange,
  onConfirm,
  onReextract,
  busy,
}: {
  snapshot: CaseSnapshot;
  onChange: (snapshot: CaseSnapshot) => void;
  onConfirm: () => void;
  onReextract: () => void;
  busy: boolean;
}) {
  const updatePatient = (index: number, updater: (patient: PatientSnapshot) => void) => {
    const next = JSON.parse(JSON.stringify(snapshot)) as CaseSnapshot;
    updater(next.patients[index]);
    onChange(next);
  };
  return (
    <Card className="mb-6 border-teal-200">
      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
        <CardTitle className="flex items-center gap-2 text-base">
          <Stethoscope className="h-4 w-4 text-teal-600" /> Case understanding
        </CardTitle>
        <Badge tone={snapshot.source === "llm" ? "success" : "warning"}>
          {snapshot.source === "llm" ? "LLM extraction" : "deterministic fallback"}
        </Badge>
      </CardHeader>
      <CardContent className="space-y-4">
        <p className="text-xs text-slate-500">
          Confirm or correct the structured case before retrieval. Unknown values stay unknown;
          they are never invented.
        </p>
        {snapshot.warnings.map((warning) => (
          <p key={warning} className="rounded-lg border border-amber-200 bg-amber-50 p-2 text-xs text-amber-800">
            {warning}
          </p>
        ))}
        {snapshot.patients.map((patient, index) => (
          <div key={`${patient.label}-${index}`} className="rounded-lg border border-slate-200 bg-white p-3">
            <div className="mb-3 flex flex-wrap items-center gap-2">
              <Input
                value={patient.label}
                onChange={(event) =>
                  updatePatient(index, (item) => {
                    item.label = event.target.value;
                  })
                }
                className="h-8 w-40 text-xs"
                disabled={busy}
              />
              <Badge tone="info">{patient.conditions.join(", ") || "conditions not extracted"}</Badge>
              <Badge tone="neutral">{patient.age.band || "age band unknown"}</Badge>
              {snapshot.patients.length > 1 && (
                <Button
                  variant="ghost"
                  size="sm"
                  className="ml-auto h-7 px-2 text-[11px] text-rose-600"
                  onClick={() => {
                    const next = JSON.parse(JSON.stringify(snapshot)) as CaseSnapshot;
                    next.patients.splice(index, 1);
                    onChange(next);
                  }}
                  disabled={busy}
                >
                  Remove patient
                </Button>
              )}
            </div>
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <Field label="Age (years)">
                <Input
                  type="number"
                  value={patient.age.value ?? ""}
                  onChange={(event) =>
                    updatePatient(index, (item) => {
                      item.age.value = event.target.value === "" ? null : Number(event.target.value);
                      item.age.band =
                        item.age.value == null
                          ? null
                          : item.age.value < 1
                            ? "infant"
                            : item.age.value < 12
                              ? "child"
                              : item.age.value < 18
                                ? "adolescent"
                                : item.age.value < 65
                                  ? "adult"
                                  : "older_adult";
                    })
                  }
                  disabled={busy}
                />
              </Field>
              <Field label="Sex at birth">
                <select
                  className="input"
                  value={patient.sexAtBirth || ""}
                  onChange={(event) =>
                    updatePatient(index, (item) => {
                      item.sexAtBirth = event.target.value || null;
                    })
                  }
                  disabled={busy}
                >
                  <option value="">unknown</option>
                  <option value="female">female</option>
                  <option value="male">male</option>
                </select>
              </Field>
              <Field label="Pregnant">
                <select
                  className="input"
                  value={patient.pregnant == null ? "" : patient.pregnant ? "yes" : "no"}
                  onChange={(event) =>
                    updatePatient(index, (item) => {
                      item.pregnant =
                        event.target.value === "" ? null : event.target.value === "yes";
                    })
                  }
                  disabled={busy}
                >
                  <option value="">unknown</option>
                  <option value="yes">yes</option>
                  <option value="no">no</option>
                </select>
              </Field>
              <Field label="Weight (kg)">
                <Input
                  type="number"
                  value={patient.weightKg ?? ""}
                  onChange={(event) =>
                    updatePatient(index, (item) => {
                      item.weightKg = event.target.value === "" ? null : Number(event.target.value);
                    })
                  }
                  disabled={busy}
                />
              </Field>
              <Field label="Blood pressure">
                <Input
                  value={String(patient.vitals.bloodPressure ?? "")}
                  onChange={(event) =>
                    updatePatient(index, (item) => {
                      item.vitals.bloodPressure = event.target.value || null;
                    })
                  }
                  disabled={busy}
                />
              </Field>
              <Field label="Heart rate">
                <Input
                  type="number"
                  value={patient.vitals.heartRate ?? ""}
                  onChange={(event) =>
                    updatePatient(index, (item) => {
                      item.vitals.heartRate = event.target.value === "" ? null : Number(event.target.value);
                    })
                  }
                  disabled={busy}
                />
              </Field>
              <Field label="Respiratory rate">
                <Input
                  type="number"
                  value={patient.vitals.respiratoryRate ?? ""}
                  onChange={(event) =>
                    updatePatient(index, (item) => {
                      item.vitals.respiratoryRate =
                        event.target.value === "" ? null : Number(event.target.value);
                    })
                  }
                  disabled={busy}
                />
              </Field>
              <Field label="Temperature (°C)">
                <Input
                  type="number"
                  step="0.1"
                  value={patient.vitals.temperatureC ?? ""}
                  onChange={(event) =>
                    updatePatient(index, (item) => {
                      item.vitals.temperatureC =
                        event.target.value === "" ? null : Number(event.target.value);
                    })
                  }
                  disabled={busy}
                />
              </Field>
              <Field label="SpO₂ (%)">
                <Input
                  type="number"
                  value={patient.vitals.spo2 ?? ""}
                  onChange={(event) =>
                    updatePatient(index, (item) => {
                      item.vitals.spo2 = event.target.value === "" ? null : Number(event.target.value);
                    })
                  }
                  disabled={busy}
                />
              </Field>
              {LAB_FIELDS.map(([key, label]) => (
                <Field key={key} label={label}>
                  <Input
                    type="number"
                    step="any"
                    value={patient.labs[key] == null ? "" : String(patient.labs[key])}
                    onChange={(event) =>
                      updatePatient(index, (item) => {
                        item.labs[key] =
                          event.target.value === "" ? null : Number(event.target.value);
                      })
                    }
                    disabled={busy}
                  />
                </Field>
              ))}
            </div>
            <div className="mt-4">
              <div className="mb-2 flex items-center justify-between">
                <span className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                  Medications
                </span>
                <Button
                  variant="outline"
                  size="sm"
                  className="h-7 px-2 text-[11px]"
                  onClick={() =>
                    updatePatient(index, (item) => {
                      item.medications.push({
                        name: "",
                        dose: null,
                        route: null,
                        frequency: null,
                        indication: null,
                        confidence: "manual",
                      });
                    })
                  }
                  disabled={busy}
                >
                  Add medication
                </Button>
              </div>
              {(patient.medications || []).length === 0 ? (
                <p className="text-xs text-slate-400">No medications extracted.</p>
              ) : (
                <div className="space-y-2">
                  {(patient.medications || []).map((medication, medIndex) => (
                    <div
                      key={`${medication.name}-${medIndex}`}
                      className="grid gap-2 rounded-md border border-slate-100 p-2 sm:grid-cols-2 lg:grid-cols-5"
                    >
                      <Input
                        value={medication.name}
                        placeholder="Drug"
                        onChange={(event) =>
                          updatePatient(index, (item) => {
                            item.medications[medIndex].name = event.target.value;
                          })
                        }
                        disabled={busy}
                      />
                      <Input
                        value={medication.dose || ""}
                        placeholder="Dose"
                        onChange={(event) =>
                          updatePatient(index, (item) => {
                            item.medications[medIndex].dose = event.target.value || null;
                          })
                        }
                        disabled={busy}
                      />
                      <Input
                        value={medication.route || ""}
                        placeholder="Route"
                        onChange={(event) =>
                          updatePatient(index, (item) => {
                            item.medications[medIndex].route = event.target.value || null;
                          })
                        }
                        disabled={busy}
                      />
                      <Input
                        value={medication.frequency || ""}
                        placeholder="Frequency"
                        onChange={(event) =>
                          updatePatient(index, (item) => {
                            item.medications[medIndex].frequency = event.target.value || null;
                          })
                        }
                        disabled={busy}
                      />
                      <div className="flex gap-2">
                        <Input
                          value={medication.indication || ""}
                          placeholder="Indication"
                          onChange={(event) =>
                            updatePatient(index, (item) => {
                              item.medications[medIndex].indication =
                                event.target.value || null;
                            })
                          }
                          disabled={busy}
                        />
                        <Button
                          variant="ghost"
                          size="sm"
                          className="h-9 px-2 text-[11px] text-rose-600"
                          onClick={() =>
                            updatePatient(index, (item) => {
                              item.medications.splice(medIndex, 1);
                            })
                          }
                          disabled={busy}
                        >
                          Remove
                        </Button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
            <div className="mt-3 grid gap-3 sm:grid-cols-3">
              <Field label="Conditions (comma separated)">
                <Input
                  value={patient.conditions.join(", ")}
                  onChange={(event) =>
                    updatePatient(index, (item) => {
                      item.conditions = splitList(event.target.value);
                    })
                  }
                  disabled={busy}
                />
              </Field>
              <Field label="Red flags (comma separated)">
                <Input
                  value={patient.redFlags.join(", ")}
                  onChange={(event) =>
                    updatePatient(index, (item) => {
                      item.redFlags = splitList(event.target.value);
                    })
                  }
                  disabled={busy}
                />
              </Field>
              <Field label="Symptoms (comma separated)">
                <Input
                  value={(patient.symptoms || []).join(", ")}
                  onChange={(event) =>
                    updatePatient(index, (item) => {
                      item.symptoms = splitList(event.target.value);
                    })
                  }
                  disabled={busy}
                />
              </Field>
              <Field label="Available resources (comma separated)">
                <Input
                  value={(patient.availableResources || []).join(", ")}
                  onChange={(event) =>
                    updatePatient(index, (item) => {
                      item.availableResources = splitList(event.target.value);
                    })
                  }
                  disabled={busy}
                />
              </Field>
              <Field label="Missing data (comma separated)">
                <Input
                  value={patient.missing.join(", ")}
                  onChange={(event) =>
                    updatePatient(index, (item) => {
                      item.missing = splitList(event.target.value);
                    })
                  }
                  disabled={busy}
                />
              </Field>
            </div>
          </div>
        ))}
        <details className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs">
          <summary className="cursor-pointer font-semibold text-slate-700">
            Full extracted snapshot
          </summary>
          <pre className="mt-2 max-h-64 overflow-auto whitespace-pre-wrap text-[11px] text-slate-600">
            {JSON.stringify(snapshot, null, 2)}
          </pre>
        </details>
        <div className="flex flex-wrap justify-between gap-2">
          <Button
            variant="outline"
            onClick={() => {
              const next = JSON.parse(JSON.stringify(snapshot)) as CaseSnapshot;
              next.patients.push({
                label: `Patient ${next.patients.length + 1}`,
                age: { value: null, unit: "years", band: null },
                sexAtBirth: null,
                pregnant: null,
                postpartum: null,
                weightKg: null,
                vitals: {},
                labs: {},
                medications: [],
                conditions: [],
                symptoms: [],
                redFlags: [],
                availableResources: [],
                careContext: null,
                missing: [],
                confidence: 0,
              });
              onChange(next);
            }}
            disabled={busy}
          >
            Add patient
          </Button>
          <div className="flex gap-2">
            <Button variant="outline" onClick={onReextract} disabled={busy}>
              {busy ? <Spinner /> : <Stethoscope className="h-4 w-4" />} Re-extract
            </Button>
            <Button onClick={onConfirm} disabled={busy}>
              {busy ? <Spinner /> : <CheckCircle2 className="h-4 w-4" />} Confirm &amp; generate plan
            </Button>
          </div>
        </div>
      </CardContent>
    </Card>
  );
}

function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="space-y-1">
      <Label className="text-[11px] text-slate-500">{label}</Label>
      {children}
    </div>
  );
}

function splitList(value: string): string[] {  return value
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean);
}
