import { useState } from "react";
import type { ReactNode } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import {
  AlertTriangle,
  ClipboardCopy,
  FileSearch,
  Play,
  ShieldOff,
  Upload,
} from "lucide-react";
import { useParams } from "react-router-dom";
import { ApiError, get, post, postForm } from "@/lib/api";
import type { DocumentItem, PageResult } from "@/lib/types";
import { PageHeader } from "@/components/PageHeader";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { EmptyState, ErrorText, Spinner } from "@/components/ui/feedback";
import { cn } from "@/lib/utils";

// ---------------------------------------------------------------------------
// Response types (dev inspector endpoints)
// ---------------------------------------------------------------------------

interface OutboundPreview {
  phase: string;
  provider: string;
  model: string | null;
  endpoint: string;
  method: string;
  headers: Record<string, string>;
  payload: Record<string, unknown>;
  prompt_raw: string;
  prompt_redacted: string;
  redaction_changed: boolean;
  notes: string[];
}

interface NetworkCalls {
  llm: number;
  llm_attempts_blocked: number;
  embed: number;
  rerank: number;
}

interface InspectorStatus {
  enabled: boolean;
  env: string;
  workspaceId: string;
  workspaceProvider: string;
  workspaceModel?: string | null;
  llmProvider: string;
  externalBaseUrl?: string | null;
  externalConfigured: boolean;
  groqConfigured: boolean;
  inferenceMode: string;
  semanticEnabled: boolean;
  verifierEnabled: boolean;
  verifierLocked: boolean;
  semanticGateEnabled: boolean;
  parentExpansion: boolean;
  phiRedactionEnabled: boolean;
  embeddingProfile: string;
  embeddingModel: string;
  embeddingDim: number;
  rerankerProfile: string;
  retrievalMode: string;
  assistantEnabled: boolean;
  chunkSemanticBatchSize: number;
  defaults: {
    maxProblems: number;
    queriesPerProblem: number;
    maxQueriesPerProblem: number;
    maxChunks: number;
    minRerank: number | null;
  };
}

interface SampledPage {
  page: number;
  titleBlock: boolean;
  chars: number;
  empty: boolean;
  text: string;
}

interface ProfileResult {
  documentId: string;
  fileName: string;
  pageCount: number;
  textPageCount: number;
  sampledPages: SampledPage[];
  metadata: Record<string, unknown>;
  toc: unknown[];
  prompt: string;
  outbound: OutboundPreview;
  maxTokens: number;
  provider: string;
  model: string | null;
  llmCalls: number;
  chunksStored?: number;
  documentStatus?: string;
  note?: string;
  existingProfile?: { planSource?: string | null; planError?: string | null };
}

interface SemanticBatch {
  index: number;
  chunkIds: string[];
  passages: Array<{
    chunkId: string;
    page?: number | null;
    section?: string | null;
    chars: number;
    includedChars: number;
    truncated: boolean;
  }>;
  prompt: string;
  outbound: OutboundPreview;
  maxTokens: number;
}

interface SemanticResult {
  documentId: string;
  semanticEnabled: boolean;
  batchSize: number;
  totalChunks: number;
  parentUnits: number;
  nonEvidence: number;
  alreadyDone: number;
  eligibleTargets: number;
  batches: SemanticBatch[];
  provider: string;
  model: string | null;
  llmCalls: number;
  note?: string;
}

interface ChunkQaIssue {
  type: string;
  chunkIds: string[];
  suggestion?: string | null;
  reason?: string | null;
}

interface ChunkQaResult {
  documentId: string;
  stats: Record<string, number>;
  sample: Array<Record<string, unknown>>;
  prompt: string;
  outbound: OutboundPreview;
  maxTokens: number;
  deterministicFallbackIssues: ChunkQaIssue[];
  provider: string;
  model: string | null;
  llmCalls: number;
}

interface SnapshotResult {
  prompt: string;
  outbound: OutboundPreview;
  maxTokens: number;
  provider: string;
  model: string | null;
  redactionCounts: Record<string, number>;
  deterministicPatient: Record<string, unknown>;
  llmCalls: number;
  notes: string[];
}

interface RetrievalChunk {
  id?: string | null;
  chunkId?: string | null;
  documentId?: string | null;
  label?: string | null;
  section?: string | null;
  page?: string | number | null;
  strength?: string | null;
  score?: number | null;
  diagnostic?: boolean;
  text?: string | null;
  excerpt?: string | null;
  parentIncluded?: boolean;
}

interface RetrievalStep {
  kind: "retrieval";
  phase: "retrieval";
  title: string;
  problem: Record<string, unknown>;
  queries: string[];
  facets: Array<Record<string, unknown>>;
  missingFacets: string[];
  gateZone?: string | null;
  gate?: Record<string, unknown> | null;
  caution?: boolean;
  lowConfidence?: boolean;
  degraded?: boolean;
  rerankFailed?: boolean;
  errored?: boolean;
  error?: string | null;
  retrievalTrace: Array<Record<string, unknown>>;
  chunks: RetrievalChunk[];
  contextText: string;
  parentExpansionApplied: boolean;
}

interface PromptStep {
  kind: "prompt";
  phase: string;
  title: string;
  prompt: string;
  outbound: OutboundPreview;
  maxTokens?: number;
  template?: string;
  problemTitle?: string;
  gateZone?: string | null;
  grayGuardApplied?: boolean;
  note?: string;
}

interface NoteStep {
  kind: "note";
  phase: string;
  title: string;
  text: string;
}

interface PostPrompt {
  phase: string;
  title: string;
  prompt: string;
  outbound: OutboundPreview;
  maxTokens?: number;
  notes?: string[];
}

interface PostDraftStep {
  kind: "post_draft";
  phase: "post_draft";
  title: string;
  problemTitle?: string;
  draftSource: string;
  draftText: string;
  parsedItems: Array<Record<string, unknown>>;
  verifierEnabled: boolean;
  status?: string;
  notCoveredReason?: string | null;
  verifiedItems: Array<Record<string, unknown>>;
  unverifiedItems: Array<Record<string, unknown>>;
  prompts: PostPrompt[];
  notes: string[];
}

interface ToolStep {
  kind: "tool";
  phase: "tool_routing";
  title: string;
  tool: string;
  args: Record<string, unknown>;
  executed: boolean;
  note?: string;
}

type InspectorStep = RetrievalStep | PromptStep | NoteStep | PostDraftStep | ToolStep;

interface ConsultantResult {
  mode: string;
  provider: string;
  model: string | null;
  reasoningEffort?: string;
  retrievalConfig: Record<string, unknown>;
  planSource?: string;
  problems?: Array<{
    title: string;
    queries: string[];
    gateZone?: string | null;
    chunkCount: number;
    errored: boolean;
  }>;
  steps: InspectorStep[];
  networkCalls: NetworkCalls;
  llmCalls: number;
  redactionCounts: Record<string, number>;
  notes: string[];
}

interface AssistantResult {
  provider: string;
  model: string | null;
  reasoningEffort?: string;
  conversationId?: string | null;
  toolPreview?: {
    tool: string;
    args: Record<string, unknown>;
    executed: boolean;
    note: string;
  } | null;
  queries: string[];
  pinnedFacts: string;
  memoryText: string;
  steps: InspectorStep[];
  networkCalls: NetworkCalls;
  llmCalls: number;
  notes: string[];
}

// ---------------------------------------------------------------------------
// Shared building blocks
// ---------------------------------------------------------------------------

function errorMessage(error: unknown): string {
  if (error instanceof Error) return error.message;
  return String(error);
}

function gateTone(zone?: string | null): "success" | "warning" | "danger" | "neutral" {
  if (zone === "pass") return "success";
  if (zone === "gray") return "warning";
  if (zone === "hard_reject") return "danger";
  return "neutral";
}

function CallsBadge({
  calls,
  llmCalls = 0,
}: {
  calls?: NetworkCalls;
  llmCalls?: number;
}) {
  return (
    <div className="flex flex-wrap items-center gap-1.5">
      <Badge tone="success">LLM calls: {llmCalls}</Badge>
      {calls && calls.llm_attempts_blocked > 0 && (
        <Badge tone="danger">LLM attempts blocked: {calls.llm_attempts_blocked}</Badge>
      )}
      {calls && <Badge tone="neutral">embed: {calls.embed}</Badge>}
      {calls && <Badge tone="neutral">rerank: {calls.rerank}</Badge>}
    </div>
  );
}

function CopyButton({ text }: { text: string }) {
  return (
    <Button
      size="sm"
      variant="ghost"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text);
          toast.success("Copied to clipboard");
        } catch {
          toast.error("Clipboard is not available");
        }
      }}
    >
      <ClipboardCopy className="h-3.5 w-3.5" /> Copy
    </Button>
  );
}

function JsonDetails({
  title,
  value,
  defaultOpen = false,
}: {
  title: string;
  value: unknown;
  defaultOpen?: boolean;
}) {
  return (
    <details
      className="rounded-lg border border-slate-200 bg-white"
      open={defaultOpen}
    >
      <summary className="cursor-pointer select-none px-3 py-2 text-xs font-semibold text-slate-700">
        {title}
      </summary>
      <pre className="max-h-80 overflow-auto border-t border-slate-200 p-3 font-mono text-[11px] leading-relaxed text-slate-700">
        {JSON.stringify(value, null, 2)}
      </pre>
    </details>
  );
}

function PromptViewer({
  title,
  prompt,
  outbound,
  maxTokens,
  notes,
  badges,
}: {
  title?: string;
  prompt: string;
  outbound: OutboundPreview;
  maxTokens?: number;
  notes?: string[];
  badges?: ReactNode;
}) {
  const [view, setView] = useState<"raw" | "redacted" | "outbound">("raw");
  const canRedacted = outbound.redaction_changed;
  const outboundText = JSON.stringify(
    {
      method: outbound.method,
      url: outbound.endpoint,
      headers: outbound.headers,
      body: outbound.payload,
    },
    null,
    2,
  );
  const active =
    view === "raw"
      ? prompt
      : view === "redacted"
        ? outbound.prompt_redacted
        : outboundText;
  const allNotes = [...(notes || []), ...(outbound.notes || [])];
  const limit = maxTokens ?? Number(outbound.payload.max_tokens ?? outbound.payload.max_new_tokens ?? 0);

  const tab = (key: "raw" | "redacted" | "outbound", label: string, disabled = false) => (
    <button
      type="button"
      disabled={disabled}
      onClick={() => setView(key)}
      className={cn(
        "rounded-md px-2 py-1 text-[11px] font-semibold transition",
        view === key
          ? "bg-teal-700 text-white"
          : "text-slate-600 hover:bg-slate-200",
        disabled && "cursor-not-allowed opacity-40",
      )}
    >
      {label}
    </button>
  );

  return (
    <div className="overflow-hidden rounded-lg border border-slate-200 bg-white">
      <div className="flex flex-wrap items-center gap-2 border-b border-slate-200 bg-slate-50 px-3 py-2">
        <span className="text-xs font-semibold text-slate-800">
          {title || outbound.phase}
        </span>
        <Badge tone="info">{outbound.phase}</Badge>
        <Badge tone="neutral">
          {outbound.provider}
          {outbound.model ? ` · ${outbound.model}` : ""}
        </Badge>
        {limit > 0 && <Badge tone="neutral">max_tokens {limit}</Badge>}
        <Badge tone="neutral">{prompt.length.toLocaleString()} chars</Badge>
        {outbound.redaction_changed && <Badge tone="warning">PHI redacted</Badge>}
        {badges}
        <div className="ml-auto flex items-center gap-1">
          {tab("raw", "Prompt")}
          {tab("redacted", "Sent (redacted)", !canRedacted)}
          {tab("outbound", "Outbound HTTP")}
          <CopyButton text={active} />
        </div>
      </div>
      {view === "outbound" ? (
        <div className="space-y-3 p-3">
          <div className="font-mono text-xs font-semibold text-slate-800">
            {outbound.method} {outbound.endpoint}
          </div>
          <div className="overflow-hidden rounded-md border border-slate-200">
            <table className="w-full text-left text-[11px]">
              <tbody>
                {Object.entries(outbound.headers).map(([key, value]) => (
                  <tr key={key} className="border-b border-slate-100 last:border-0">
                    <th className="w-44 bg-slate-50 px-2 py-1 font-mono font-medium text-slate-500">
                      {key}
                    </th>
                    <td className="px-2 py-1 font-mono text-slate-800">{value}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <pre className="max-h-[420px] overflow-auto whitespace-pre-wrap break-words rounded-md bg-slate-900 p-3 font-mono text-[11px] leading-relaxed text-slate-100">
            {JSON.stringify(outbound.payload, null, 2)}
          </pre>
        </div>
      ) : (
        <pre className="max-h-[460px] overflow-auto whitespace-pre-wrap break-words p-3 font-mono text-xs leading-relaxed text-slate-800">
          {active}
        </pre>
      )}
      {allNotes.length > 0 && (
        <ul className="list-disc space-y-1 border-t border-slate-200 bg-amber-50/70 px-3 py-2 pl-7 text-[11px] text-amber-800">
          {allNotes.map((note, index) => (
            <li key={index}>{note}</li>
          ))}
        </ul>
      )}
    </div>
  );
}

function ChunkTable({ chunks }: { chunks: RetrievalChunk[] }) {
  if (chunks.length === 0) {
    return (
      <p className="text-xs text-slate-500">No retrieved chunks for this problem.</p>
    );
  }
  return (
    <div className="overflow-x-auto rounded-lg border border-slate-200">
      <table className="w-full text-left text-xs">
        <thead className="bg-slate-50 text-[11px] uppercase tracking-wide text-slate-500">
          <tr>
            <th className="px-2 py-1.5">#</th>
            <th className="px-2 py-1.5">Label / section</th>
            <th className="px-2 py-1.5">Page</th>
            <th className="px-2 py-1.5">Score</th>
            <th className="px-2 py-1.5">Chunk text (sent as context)</th>
          </tr>
        </thead>
        <tbody>
          {chunks.map((chunk, index) => (
            <tr
              key={`${chunk.id || index}-${chunk.chunkId || index}`}
              className="border-t border-slate-100 align-top"
            >
              <td className="px-2 py-1.5 font-mono font-semibold text-slate-700">
                {chunk.id || `#${index + 1}`}
              </td>
              <td className="px-2 py-1.5">
                <div className="font-medium text-slate-800">{chunk.label || "—"}</div>
                <div className="text-[11px] text-slate-500">{chunk.section || "—"}</div>
                <div className="mt-1 flex flex-wrap gap-1">
                  {chunk.strength && <Badge tone="neutral">{chunk.strength}</Badge>}
                  {chunk.diagnostic && <Badge tone="warning">diagnostic</Badge>}
                  {chunk.parentIncluded && <Badge tone="info">parent context</Badge>}
                </div>
              </td>
              <td className="px-2 py-1.5 font-mono text-slate-600">
                {chunk.page ?? "—"}
              </td>
              <td className="px-2 py-1.5 font-mono text-slate-600">
                {typeof chunk.score === "number" ? chunk.score.toFixed(3) : "—"}
              </td>
              <td className="max-w-xl px-2 py-1.5">
                <details>
                  <summary className="cursor-pointer text-[11px] text-teal-700">
                    {(chunk.text || chunk.excerpt || "").length.toLocaleString()} chars — show text
                  </summary>
                  <pre className="mt-1 max-h-60 overflow-auto whitespace-pre-wrap break-words rounded bg-slate-50 p-2 font-mono text-[11px] text-slate-700">
                    {chunk.text || chunk.excerpt || ""}
                  </pre>
                </details>
                <div className="mt-1 line-clamp-2 text-[11px] text-slate-500">
                  {(chunk.excerpt || chunk.text || "").slice(0, 180)}
                </div>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function NoteCard({ title, text }: { title: string; text: string }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-600">
      <div className="font-semibold text-slate-800">{title}</div>
      <div className="mt-0.5">{text}</div>
    </div>
  );
}

function RetrievalCard({ step }: { step: RetrievalStep }) {
  return (
    <Card>
      <CardHeader className="flex flex-wrap items-center gap-2 pb-1">
        <CardTitle className="mr-auto">{step.title}</CardTitle>
        <Badge tone={gateTone(step.gateZone)}>gate: {step.gateZone || "n/a"}</Badge>
        <Badge tone="neutral">{step.chunks.length} chunks</Badge>
        <Badge tone="neutral">{step.queries.length} queries</Badge>
        {step.degraded && <Badge tone="warning">degraded</Badge>}
        {step.rerankFailed && <Badge tone="warning">rerank failed</Badge>}
        {step.parentExpansionApplied && <Badge tone="info">parent context</Badge>}
        {step.errored && <Badge tone="danger">errored</Badge>}
      </CardHeader>
      <CardContent className="space-y-3">
        {step.error && <ErrorText>{step.error}</ErrorText>}
        <div className="flex flex-wrap gap-1.5">
          {step.queries.map((query, index) => (
            <span
              key={index}
              className="rounded-md border border-slate-200 bg-slate-50 px-2 py-1 font-mono text-[11px] text-slate-700"
            >
              {query}
            </span>
          ))}
        </div>
        {step.missingFacets.length > 0 && (
          <div className="text-xs text-amber-700">
            Missing facets: {step.missingFacets.join(", ")}
          </div>
        )}
        <div className="grid gap-2 sm:grid-cols-2">
          <JsonDetails title="Facets" value={step.facets} />
          <JsonDetails title="Gate / trace" value={{ gate: step.gate, trace: step.retrievalTrace }} />
        </div>
        <ChunkTable chunks={step.chunks} />
        <JsonDetails
          title={`Context text sent to the LLM (${step.contextText.length.toLocaleString()} chars)`}
          value={step.contextText}
        />
      </CardContent>
    </Card>
  );
}

function PostDraftCard({ step }: { step: PostDraftStep }) {
  return (
    <Card>
      <CardHeader className="flex flex-wrap items-center gap-2 pb-1">
        <CardTitle className="mr-auto">{step.title}</CardTitle>
        <Badge tone={step.draftSource === "mock" ? "info" : "neutral"}>
          draft: {step.draftSource}
        </Badge>
        <Badge tone={step.status === "ok" ? "success" : step.status === "partial" ? "warning" : "danger"}>
          status: {step.status || "n/a"}
        </Badge>
        <Badge tone="neutral">verifier {step.verifierEnabled ? "on" : "off"}</Badge>
        <Badge tone="neutral">{step.parsedItems.length} parsed items</Badge>
      </CardHeader>
      <CardContent className="space-y-3">
        {step.notes.length > 0 && (
          <ul className="list-disc space-y-1 rounded-md border border-amber-200 bg-amber-50/70 px-3 py-2 pl-7 text-[11px] text-amber-800">
            {step.notes.map((note, index) => (
              <li key={index}>{note}</li>
            ))}
          </ul>
        )}
        <div>
          <div className="mb-1 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
            Draft text fed to the deterministic parser
          </div>
          <pre className="max-h-60 overflow-auto whitespace-pre-wrap break-words rounded-md border border-slate-200 bg-slate-50 p-2 font-mono text-[11px] text-slate-800">
            {step.draftText || "(empty draft)"}
          </pre>
        </div>
        <div className="grid gap-2 sm:grid-cols-2">
          <JsonDetails title={`Verified items (${step.verifiedItems.length})`} value={step.verifiedItems} />
          <JsonDetails title={`Unverified items (${step.unverifiedItems.length})`} value={step.unverifiedItems} />
        </div>
        {step.prompts.length === 0 ? (
          <p className="text-xs text-slate-500">
            No post-draft LLM prompts (deterministic answer path).
          </p>
        ) : (
          <div className="space-y-3">
            {step.prompts.map((item, index) => (
              <PromptViewer
                key={`${item.phase}-${index}`}
                title={item.title}
                prompt={item.prompt}
                outbound={item.outbound}
                maxTokens={item.maxTokens}
                notes={item.notes}
              />
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  );
}

function StepCard({ step }: { step: InspectorStep }) {
  if (step.kind === "note") {
    return <NoteCard title={step.title} text={step.text} />;
  }
  if (step.kind === "tool") {
    return (
      <Card>
        <CardHeader className="pb-1">
          <CardTitle>{step.title}</CardTitle>
        </CardHeader>
        <CardContent className="space-y-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <Badge tone="info">tool: {step.tool}</Badge>
            <Badge tone="neutral">executed: {String(step.executed)}</Badge>
          </div>
          {step.note && <p className="text-xs text-slate-600">{step.note}</p>}
          <JsonDetails title="Tool arguments" value={step.args} defaultOpen />
        </CardContent>
      </Card>
    );
  }
  if (step.kind === "retrieval") {
    return <RetrievalCard step={step} />;
  }
  if (step.kind === "post_draft") {
    return <PostDraftCard step={step} />;
  }
  return (
    <Card>
      <CardHeader className="pb-1">
        <CardTitle className="flex flex-wrap items-center gap-2">
          {step.title}
          {step.gateZone && <Badge tone={gateTone(step.gateZone)}>gate: {step.gateZone}</Badge>}
          {step.grayGuardApplied && <Badge tone="warning">gray-zone guard</Badge>}
          {step.template && <Badge tone="neutral">template: {step.template}</Badge>}
        </CardTitle>
      </CardHeader>
      <CardContent>
        <PromptViewer
          prompt={step.prompt}
          outbound={step.outbound}
          maxTokens={step.maxTokens}
          notes={step.note ? [step.note] : undefined}
        />
      </CardContent>
    </Card>
  );
}

function StepsList({ steps }: { steps: InspectorStep[] }) {
  if (steps.length === 0) {
    return <EmptyState title="No steps returned" />;
  }
  return (
    <div className="space-y-3">
      {steps.map((step, index) => (
        <StepCard key={`${step.kind}-${step.phase}-${index}`} step={step} />
      ))}
    </div>
  );
}

function DocumentSelect({
  documents,
  value,
  onChange,
  loading,
}: {
  documents: DocumentItem[];
  value: string;
  onChange: (value: string) => void;
  loading?: boolean;
}) {
  return (
    <select
      className="input"
      value={value}
      onChange={(event) => onChange(event.target.value)}
      disabled={loading}
    >
      <option value="">{loading ? "Loading documents…" : "Select a document…"}</option>
      {documents.map((document) => (
        <option key={document.id} value={document.id}>
          {document.fileName} · {document.status}
          {document.pageCount ? ` · ${document.pageCount} pages` : ""}
        </option>
      ))}
    </select>
  );
}

// ---------------------------------------------------------------------------
// Tab: document profile
// ---------------------------------------------------------------------------

function ProfileTab({
  workspaceId,
  documents,
  documentsLoading,
}: {
  workspaceId: string;
  documents: DocumentItem[];
  documentsLoading: boolean;
}) {
  const queryClient = useQueryClient();
  const [file, setFile] = useState<File | null>(null);
  const [society, setSociety] = useState("");
  const [year, setYear] = useState("");
  const [guidelineStatus, setGuidelineStatus] = useState("final");
  const [documentType, setDocumentType] = useState("guideline");
  const [selectedDocument, setSelectedDocument] = useState("");
  const [result, setResult] = useState<ProfileResult | null>(null);

  const previewMutation = useMutation<ProfileResult, unknown, void>({
    mutationFn: () => {
      if (!file) throw new Error("Choose a PDF first");
      const form = new FormData();
      form.append("file", file);
      if (society.trim()) form.append("society", society.trim());
      if (year.trim()) form.append("year", year.trim());
      form.append("guidelineStatus", guidelineStatus);
      form.append("documentType", documentType);
      return postForm<ProfileResult>(
        `/workspaces/${workspaceId}/dev/llm-inspector/profile-preview`,
        form,
      );
    },
    onSuccess: (data) => {
      setResult(data);
      queryClient.invalidateQueries({ queryKey: ["documents", workspaceId] });
      toast.success("Profile preview rendered (0 LLM calls)");
    },
  });

  const existingMutation = useMutation<ProfileResult, unknown, void>({
    mutationFn: () => {
      if (!selectedDocument) throw new Error("Select a document first");
      return post<ProfileResult>(
        `/workspaces/${workspaceId}/dev/llm-inspector/documents/${selectedDocument}/profile-prompt`,
      );
    },
    onSuccess: (data) => {
      setResult(data);
      toast.success("Profile prompt rendered (0 LLM calls)");
    },
  });

  const error = previewMutation.error || existingMutation.error;
  const pending = previewMutation.isPending || existingMutation.isPending;

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <CardTitle>1 · Upload a PDF (saved to the dev DB, profiled without an LLM)</CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          <div className="grid gap-3 md:grid-cols-2">
            <div className="md:col-span-2">
              <Label htmlFor="inspector-file">PDF file</Label>
              <input
                id="inspector-file"
                type="file"
                accept="application/pdf"
                className="input"
                onChange={(event) => setFile(event.target.files?.[0] || null)}
              />
            </div>
            <div>
              <Label htmlFor="inspector-society">Society (optional)</Label>
              <Input
                id="inspector-society"
                value={society}
                onChange={(event) => setSociety(event.target.value)}
                placeholder="e.g. ESC"
              />
            </div>
            <div>
              <Label htmlFor="inspector-year">Year (optional)</Label>
              <Input
                id="inspector-year"
                value={year}
                onChange={(event) => setYear(event.target.value)}
                placeholder="e.g. 2021"
                inputMode="numeric"
              />
            </div>
            <div>
              <Label htmlFor="inspector-status">Guideline status</Label>
              <select
                id="inspector-status"
                className="input"
                value={guidelineStatus}
                onChange={(event) => setGuidelineStatus(event.target.value)}
              >
                <option value="final">final</option>
                <option value="draft">draft</option>
              </select>
            </div>
            <div>
              <Label htmlFor="inspector-type">Document type</Label>
              <select
                id="inspector-type"
                className="input"
                value={documentType}
                onChange={(event) => setDocumentType(event.target.value)}
              >
                <option value="guideline">guideline</option>
                <option value="local_policy">local_policy</option>
              </select>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Button
              onClick={() => previewMutation.mutate()}
              disabled={!file || pending}
            >
              {previewMutation.isPending ? <Spinner /> : <Upload className="h-4 w-4" />}
              Render profile preview (0 LLM calls)
            </Button>
            <span className="text-xs text-slate-500">
              Parses the PDF, stores pages + deterministic structure_v3 chunks, shows the
              sampled pages and the exact profiler prompt.
            </span>
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>2 · Or render the profile prompt for an existing document</CardTitle>
        </CardHeader>
        <CardContent className="flex flex-wrap items-end gap-2">
          <div className="min-w-64 flex-1">
            <Label>Document</Label>
            <DocumentSelect
              documents={documents}
              value={selectedDocument}
              onChange={setSelectedDocument}
              loading={documentsLoading}
            />
          </div>
          <Button
            variant="outline"
            onClick={() => existingMutation.mutate()}
            disabled={!selectedDocument || pending}
          >
            {existingMutation.isPending ? <Spinner /> : <FileSearch className="h-4 w-4" />}
            Render profile prompt
          </Button>
        </CardContent>
      </Card>

      {error ? <ErrorText>{errorMessage(error)}</ErrorText> : null}

      {result && (
        <div className="space-y-4">
          <Card>
            <CardHeader className="flex flex-wrap items-center gap-2">
              <CardTitle className="mr-auto">Profile preview · {result.fileName}</CardTitle>
              <Badge tone="neutral">doc {result.documentId}</Badge>
              {result.documentStatus && <Badge tone="info">{result.documentStatus}</Badge>}
              <Badge tone="neutral">{result.pageCount} pages</Badge>
              <Badge tone="neutral">{result.textPageCount} text pages</Badge>
              {typeof result.chunksStored === "number" && (
                <Badge tone="success">{result.chunksStored} chunks stored</Badge>
              )}
              <Badge tone="neutral">
                {result.provider}
                {result.model ? ` · ${result.model}` : ""}
              </Badge>
              <CallsBadge llmCalls={result.llmCalls} />
            </CardHeader>
            <CardContent className="space-y-2">
              {result.note && <p className="text-xs text-slate-600">{result.note}</p>}
              {result.existingProfile && (
                <div className="flex flex-wrap gap-1.5">
                  <Badge tone="neutral">
                    planSource: {result.existingProfile.planSource || "n/a"}
                  </Badge>
                  {result.existingProfile.planError && (
                    <Badge tone="warning">planError: {result.existingProfile.planError}</Badge>
                  )}
                </div>
              )}
              <div className="grid gap-2 sm:grid-cols-2">
                <JsonDetails title="Deterministic metadata" value={result.metadata} />
                <JsonDetails title="Table of contents" value={result.toc} />
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>
                Sampled pages sent to the profiler ({result.sampledPages.length})
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-2">
              {result.sampledPages.map((page) => (
                <details
                  key={page.page}
                  className="rounded-lg border border-slate-200 bg-white"
                  open={page.page <= 2}
                >
                  <summary className="flex cursor-pointer flex-wrap items-center gap-2 px-3 py-2 text-xs">
                    <span className="font-semibold text-slate-800">Page {page.page}</span>
                    {page.titleBlock && <Badge tone="info">title block</Badge>}
                    {page.empty && <Badge tone="warning">empty</Badge>}
                    <Badge tone="neutral">{page.chars} chars</Badge>
                  </summary>
                  <pre className="max-h-72 overflow-auto whitespace-pre-wrap break-words border-t border-slate-200 p-3 font-mono text-[11px] text-slate-700">
                    {page.text || "(no text on this page)"}
                  </pre>
                </details>
              ))}
            </CardContent>
          </Card>

          <PromptViewer
            title="Document profile prompt (exactly what would be sent)"
            prompt={result.prompt}
            outbound={result.outbound}
            maxTokens={result.maxTokens}
          />
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tab: semantic enrichment
// ---------------------------------------------------------------------------

function SemanticTab({
  workspaceId,
  documents,
  documentsLoading,
}: {
  workspaceId: string;
  documents: DocumentItem[];
  documentsLoading: boolean;
}) {
  const [selectedDocument, setSelectedDocument] = useState("");
  const [result, setResult] = useState<SemanticResult | null>(null);
  const mutation = useMutation<SemanticResult, unknown, void>({
    mutationFn: () =>
      post<SemanticResult>(
        `/workspaces/${workspaceId}/dev/llm-inspector/documents/${selectedDocument}/semantic-prompts`,
      ),
    onSuccess: (data) => {
      setResult(data);
      toast.success("Semantic prompts rendered (0 LLM calls)");
    },
  });

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <CardTitle>Semantic enrichment prompts (optional job)</CardTitle>
        </CardHeader>
        <CardContent className="flex flex-wrap items-end gap-2">
          <div className="min-w-64 flex-1">
            <Label>Document</Label>
            <DocumentSelect
              documents={documents}
              value={selectedDocument}
              onChange={setSelectedDocument}
              loading={documentsLoading}
            />
          </div>
          <Button onClick={() => mutation.mutate()} disabled={!selectedDocument || mutation.isPending}>
            {mutation.isPending ? <Spinner /> : <Play className="h-4 w-4" />}
            Render semantic prompts
          </Button>
        </CardContent>
      </Card>

      {mutation.error ? <ErrorText>{errorMessage(mutation.error)}</ErrorText> : null}

      {result && (
        <div className="space-y-4">
          <Card>
            <CardHeader className="flex flex-wrap items-center gap-2">
              <CardTitle className="mr-auto">Semantic preview</CardTitle>
              <Badge tone={result.semanticEnabled ? "success" : "warning"}>
                semantic enrichment {result.semanticEnabled ? "ON" : "OFF"}
              </Badge>
              <Badge tone="neutral">{result.totalChunks} chunks</Badge>
              <Badge tone="neutral">{result.parentUnits} parent units</Badge>
              <Badge tone="neutral">{result.nonEvidence} non-evidence</Badge>
              <Badge tone="neutral">{result.alreadyDone} already done</Badge>
              <Badge tone="info">{result.eligibleTargets} targets</Badge>
              <Badge tone="neutral">batch size {result.batchSize}</Badge>
              <CallsBadge llmCalls={result.llmCalls} />
            </CardHeader>
            <CardContent>
              {result.note && <p className="text-xs text-slate-600">{result.note}</p>}
            </CardContent>
          </Card>
          {result.batches.length === 0 ? (
            <EmptyState
              title="No eligible chunks"
              description="Every evidence-eligible chunk is already enriched (or there are no chunks yet)."
            />
          ) : (
            result.batches.map((batch) => (
              <Card key={batch.index}>
                <CardHeader className="flex flex-wrap items-center gap-2">
                  <CardTitle className="mr-auto">
                    Batch {batch.index} · {batch.chunkIds.length} chunks
                  </CardTitle>
                  <Badge tone="neutral">max_tokens {batch.maxTokens}</Badge>
                </CardHeader>
                <CardContent className="space-y-3">
                  <div className="overflow-x-auto rounded-lg border border-slate-200">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-50 text-[11px] uppercase tracking-wide text-slate-500">
                        <tr>
                          <th className="px-2 py-1.5">Chunk</th>
                          <th className="px-2 py-1.5">Page</th>
                          <th className="px-2 py-1.5">Section</th>
                          <th className="px-2 py-1.5">Chars</th>
                          <th className="px-2 py-1.5">Included</th>
                        </tr>
                      </thead>
                      <tbody>
                        {batch.passages.map((passage) => (
                          <tr key={passage.chunkId} className="border-t border-slate-100">
                            <td className="px-2 py-1.5 font-mono">{passage.chunkId}</td>
                            <td className="px-2 py-1.5">{passage.page ?? "—"}</td>
                            <td className="px-2 py-1.5">{passage.section || "—"}</td>
                            <td className="px-2 py-1.5">{passage.chars}</td>
                            <td className="px-2 py-1.5">
                              {passage.includedChars}
                              {passage.truncated && (
                                <Badge tone="warning" className="ml-1">
                                  truncated
                                </Badge>
                              )}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <PromptViewer
                    prompt={batch.prompt}
                    outbound={batch.outbound}
                    maxTokens={batch.maxTokens}
                  />
                </CardContent>
              </Card>
            ))
          )}
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tab: chunk QA
// ---------------------------------------------------------------------------

function ChunkQaTab({
  workspaceId,
  documents,
  documentsLoading,
}: {
  workspaceId: string;
  documents: DocumentItem[];
  documentsLoading: boolean;
}) {
  const [selectedDocument, setSelectedDocument] = useState("");
  const [result, setResult] = useState<ChunkQaResult | null>(null);
  const mutation = useMutation<ChunkQaResult, unknown, void>({
    mutationFn: () =>
      post<ChunkQaResult>(
        `/workspaces/${workspaceId}/dev/llm-inspector/documents/${selectedDocument}/chunk-qa-prompt`,
      ),
    onSuccess: (data) => {
      setResult(data);
      toast.success("Chunk QA prompt rendered (0 LLM calls)");
    },
  });

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <CardTitle>Chunk QA prompt (stats + 12-chunk sample)</CardTitle>
        </CardHeader>
        <CardContent className="flex flex-wrap items-end gap-2">
          <div className="min-w-64 flex-1">
            <Label>Document</Label>
            <DocumentSelect
              documents={documents}
              value={selectedDocument}
              onChange={setSelectedDocument}
              loading={documentsLoading}
            />
          </div>
          <Button onClick={() => mutation.mutate()} disabled={!selectedDocument || mutation.isPending}>
            {mutation.isPending ? <Spinner /> : <Play className="h-4 w-4" />}
            Render chunk QA prompt
          </Button>
        </CardContent>
      </Card>

      {mutation.error ? <ErrorText>{errorMessage(mutation.error)}</ErrorText> : null}

      {result && (
        <div className="space-y-4">
          <Card>
            <CardHeader className="flex flex-wrap items-center gap-2">
              <CardTitle className="mr-auto">Chunk QA preview</CardTitle>
              <Badge tone="neutral">doc {result.documentId}</Badge>
              <Badge tone="neutral">
                {result.provider}
                {result.model ? ` · ${result.model}` : ""}
              </Badge>
              <CallsBadge llmCalls={result.llmCalls} />
            </CardHeader>
            <CardContent className="space-y-3">
              <div className="flex flex-wrap gap-1.5">
                {Object.entries(result.stats).map(([key, value]) => (
                  <Badge key={key} tone="neutral">
                    {key}: {value}
                  </Badge>
                ))}
              </div>
              <div className="grid gap-2 sm:grid-cols-2">
                <JsonDetails title={`Sample sent to the LLM (${result.sample.length})`} value={result.sample} />
                <JsonDetails
                  title={`Deterministic fallback issues (${result.deterministicFallbackIssues.length})`}
                  value={result.deterministicFallbackIssues}
                />
              </div>
            </CardContent>
          </Card>
          <PromptViewer
            title="Chunk QA prompt"
            prompt={result.prompt}
            outbound={result.outbound}
            maxTokens={result.maxTokens}
          />
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tab: case snapshot
// ---------------------------------------------------------------------------

function SnapshotTab({ workspaceId }: { workspaceId: string }) {
  const [message, setMessage] = useState("");
  const [result, setResult] = useState<SnapshotResult | null>(null);
  const mutation = useMutation<SnapshotResult, unknown, void>({
    mutationFn: () =>
      post<SnapshotResult>(`/workspaces/${workspaceId}/dev/llm-inspector/snapshot-prompt`, {
        message,
      }),
    onSuccess: (data) => {
      setResult(data);
      toast.success("Snapshot prompt rendered (0 LLM calls)");
    },
  });

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <CardTitle>Case snapshot prompt (case mode step 1)</CardTitle>
        </CardHeader>
        <CardContent className="space-y-2">
          <Label htmlFor="inspector-snapshot">Case text</Label>
          <Textarea
            id="inspector-snapshot"
            rows={5}
            value={message}
            onChange={(event) => setMessage(event.target.value)}
            placeholder="72M with septic shock, MAP 55 mmHg, lactate 4.2 mmol/L, creatinine 2.1 mg/dL…"
          />
          <Button
            onClick={() => mutation.mutate()}
            disabled={!message.trim() || mutation.isPending}
          >
            {mutation.isPending ? <Spinner /> : <Play className="h-4 w-4" />}
            Render snapshot prompt
          </Button>
        </CardContent>
      </Card>

      {mutation.error ? <ErrorText>{errorMessage(mutation.error)}</ErrorText> : null}

      {result && (
        <div className="space-y-4">
          <Card>
            <CardHeader className="flex flex-wrap items-center gap-2">
              <CardTitle className="mr-auto">Snapshot preview</CardTitle>
              <Badge tone="neutral">
                {result.provider}
                {result.model ? ` · ${result.model}` : ""}
              </Badge>
              {Object.entries(result.redactionCounts).map(([key, value]) => (
                <Badge key={key} tone="warning">
                  {key}: {value} redacted
                </Badge>
              ))}
              <CallsBadge llmCalls={result.llmCalls} />
            </CardHeader>
            <CardContent className="space-y-2">
              <JsonDetails
                title="Deterministic patient extraction (no LLM)"
                value={result.deterministicPatient}
                defaultOpen
              />
              {result.notes.length > 0 && (
                <ul className="list-disc space-y-1 rounded-md border border-amber-200 bg-amber-50/70 px-3 py-2 pl-7 text-[11px] text-amber-800">
                  {result.notes.map((note, index) => (
                    <li key={index}>{note}</li>
                  ))}
                </ul>
              )}
            </CardContent>
          </Card>
          <PromptViewer
            title="Case snapshot prompt"
            prompt={result.prompt}
            outbound={result.outbound}
            maxTokens={result.maxTokens}
          />
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tab: consultant dry-run
// ---------------------------------------------------------------------------

function ConsultantTab({
  workspaceId,
  status,
}: {
  workspaceId: string;
  status: InspectorStatus;
}) {
  const [message, setMessage] = useState("");
  const [mode, setMode] = useState<"question" | "case">("question");
  const [speedMode, setSpeedMode] = useState("moderate");
  const [includeDraft, setIncludeDraft] = useState(false);
  const [mockPlan, setMockPlan] = useState("");
  const [mockDraft, setMockDraft] = useState("");
  const [result, setResult] = useState<ConsultantResult | null>(null);

  const mutation = useMutation<ConsultantResult, unknown, void>({
    mutationFn: () =>
      post<ConsultantResult>(`/workspaces/${workspaceId}/dev/llm-inspector/consultant/dry-run`, {
        message,
        mode,
        speedMode,
        includeDraft,
        mockPlan: mockPlan.trim() || undefined,
        mockDraft: mockDraft.trim() || undefined,
      }),
    onSuccess: (data) => {
      setResult(data);
      toast.success("Consultant dry-run finished (0 LLM calls)");
    },
  });

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <CardTitle>Consultant dry-run · retrieval + every prompt</CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          <div>
            <Label htmlFor="inspector-consultant-message">Question or case</Label>
            <Textarea
              id="inspector-consultant-message"
              rows={4}
              value={message}
              onChange={(event) => setMessage(event.target.value)}
              placeholder="e.g. Initial management of septic shock in adults"
            />
          </div>
          <div className="grid gap-3 sm:grid-cols-3">
            <div>
              <Label htmlFor="inspector-consultant-mode">Mode</Label>
              <select
                id="inspector-consultant-mode"
                className="input"
                value={mode}
                onChange={(event) => setMode(event.target.value as "question" | "case")}
              >
                <option value="question">question</option>
                <option value="case">case</option>
              </select>
            </div>
            <div>
              <Label htmlFor="inspector-consultant-speed">Speed mode</Label>
              <select
                id="inspector-consultant-speed"
                className="input"
                value={speedMode}
                onChange={(event) => setSpeedMode(event.target.value)}
              >
                <option value="quick">quick</option>
                <option value="moderate">moderate</option>
                <option value="thinker">thinker</option>
              </select>
            </div>
            <div className="flex items-end">
              <label className="flex items-center gap-2 text-xs font-medium text-slate-700">
                <input
                  type="checkbox"
                  checked={includeDraft}
                  onChange={(event) => setIncludeDraft(event.target.checked)}
                />
                Include draft documents
              </label>
            </div>
          </div>
          <details className="rounded-lg border border-slate-200 bg-white">
            <summary className="cursor-pointer select-none px-3 py-2 text-xs font-semibold text-slate-700">
              Optional mock replies (to preview later steps without an LLM)
            </summary>
            <div className="space-y-3 border-t border-slate-200 p-3">
              <div>
                <Label htmlFor="inspector-mock-plan">
                  Mock query-plan / case-plan JSON (replaces the plan LLM reply)
                </Label>
                <Textarea
                  id="inspector-mock-plan"
                  rows={3}
                  value={mockPlan}
                  onChange={(event) => setMockPlan(event.target.value)}
                  placeholder='{"queries": ["septic shock vasopressor"]}'
                  className="font-mono text-xs"
                />
              </div>
              <div>
                <Label htmlFor="inspector-mock-draft">
                  Mock draft reply (SOURCE / RECOMMENDATION / QUOTE blocks)
                </Label>
                <Textarea
                  id="inspector-mock-draft"
                  rows={4}
                  value={mockDraft}
                  onChange={(event) => setMockDraft(event.target.value)}
                  placeholder={"SOURCE: S1\nRECOMMENDATION: …\nQUOTE: …"}
                  className="font-mono text-xs"
                />
              </div>
              <p className="text-[11px] text-slate-500">
                Leave both empty to use the deterministic plan and the verbatim stub draft.
              </p>
            </div>
          </details>
          <div className="flex flex-wrap items-center gap-2">
            <Button onClick={() => mutation.mutate()} disabled={!message.trim() || mutation.isPending}>
              {mutation.isPending ? <Spinner /> : <Play className="h-4 w-4" />}
              Run consultant dry-run (0 LLM calls)
            </Button>
            <span className="text-xs text-slate-500">
              Defaults: {status.defaults.maxProblems} problems · {status.defaults.queriesPerProblem}{" "}
              queries/problem · {status.defaults.maxChunks} chunks · minRerank{" "}
              {status.defaults.minRerank ?? "auto"}
            </span>
          </div>
        </CardContent>
      </Card>

      {mutation.error ? <ErrorText>{errorMessage(mutation.error)}</ErrorText> : null}

      {result && (
        <div className="space-y-4">
          <Card>
            <CardHeader className="flex flex-wrap items-center gap-2">
              <CardTitle className="mr-auto">
                Dry-run result · {result.mode} mode
              </CardTitle>
              <Badge tone="neutral">
                {result.provider}
                {result.model ? ` · ${result.model}` : ""}
              </Badge>
              {result.reasoningEffort && (
                <Badge tone="neutral">reasoning: {result.reasoningEffort}</Badge>
              )}
              {result.planSource && <Badge tone="info">plan: {result.planSource}</Badge>}
              <CallsBadge calls={result.networkCalls} llmCalls={result.llmCalls} />
            </CardHeader>
            <CardContent className="space-y-3">
              {result.notes.length > 0 && (
                <ul className="list-disc space-y-1 rounded-md border border-amber-200 bg-amber-50/70 px-3 py-2 pl-7 text-[11px] text-amber-800">
                  {result.notes.map((note, index) => (
                    <li key={index}>{note}</li>
                  ))}
                </ul>
              )}
              {result.problems && result.problems.length > 0 && (
                <div className="overflow-x-auto rounded-lg border border-slate-200">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-slate-50 text-[11px] uppercase tracking-wide text-slate-500">
                      <tr>
                        <th className="px-2 py-1.5">Problem</th>
                        <th className="px-2 py-1.5">Gate</th>
                        <th className="px-2 py-1.5">Chunks</th>
                        <th className="px-2 py-1.5">Queries</th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.problems.map((problem, index) => (
                        <tr key={index} className="border-t border-slate-100">
                          <td className="px-2 py-1.5 font-medium text-slate-800">
                            {problem.title}
                            {problem.errored && (
                              <Badge tone="danger" className="ml-1">
                                errored
                              </Badge>
                            )}
                          </td>
                          <td className="px-2 py-1.5">
                            <Badge tone={gateTone(problem.gateZone)}>
                              {problem.gateZone || "n/a"}
                            </Badge>
                          </td>
                          <td className="px-2 py-1.5">{problem.chunkCount}</td>
                          <td className="px-2 py-1.5">{problem.queries.length}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
              <JsonDetails title="Effective retrieval config" value={result.retrievalConfig} />
              {Object.keys(result.redactionCounts).length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {Object.entries(result.redactionCounts).map(([key, value]) => (
                    <Badge key={key} tone="warning">
                      {key}: {value} redacted
                    </Badge>
                  ))}
                </div>
              )}
            </CardContent>
          </Card>
          <StepsList steps={result.steps} />
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tab: assistant dry-run
// ---------------------------------------------------------------------------

function parseHistory(raw: string): Array<{ role: string; content: string }> {
  const items: Array<{ role: string; content: string }> = [];
  for (const line of raw.split(/\r?\n/)) {
    const text = line.trim();
    if (!text) continue;
    const match = text.match(/^(user|assistant)\s*:\s*(.*)$/i);
    if (match) {
      items.push({ role: match[1].toLowerCase(), content: match[2] });
    } else {
      items.push({ role: "user", content: text });
    }
  }
  return items;
}

function AssistantTab({
  workspaceId,
  status,
}: {
  workspaceId: string;
  status: InspectorStatus;
}) {
  const [message, setMessage] = useState("");
  const [historyRaw, setHistoryRaw] = useState("");
  const [memoryRaw, setMemoryRaw] = useState("");
  const [webSearch, setWebSearch] = useState(false);
  const [speedMode, setSpeedMode] = useState("moderate");
  const [result, setResult] = useState<AssistantResult | null>(null);

  const mutation = useMutation<AssistantResult, unknown, void>({
    mutationFn: () => {
      const history = parseHistory(historyRaw);
      const memoryFacts = memoryRaw
        .split(/\r?\n/)
        .map((line) => line.trim())
        .filter(Boolean);
      return post<AssistantResult>(`/workspaces/${workspaceId}/dev/llm-inspector/assistant/dry-run`, {
        message,
        history: history.length ? history : undefined,
        memoryFacts: memoryFacts.length ? memoryFacts : undefined,
        webSearch,
        speedMode,
      });
    },
    onSuccess: (data) => {
      setResult(data);
      toast.success("Assistant dry-run finished (0 LLM calls)");
    },
  });

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <CardTitle>Assistant dry-run · tool routing, memory, retrieval, prompts</CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          <div>
            <Label htmlFor="inspector-assistant-message">Message</Label>
            <Textarea
              id="inspector-assistant-message"
              rows={3}
              value={message}
              onChange={(event) => setMessage(event.target.value)}
              placeholder="e.g. What is the dose of noradrenaline?"
            />
          </div>
          <div className="grid gap-3 md:grid-cols-2">
            <div>
              <Label htmlFor="inspector-assistant-history">
                Prior messages (one per line, <span className="font-mono">user:</span> /{" "}
                <span className="font-mono">assistant:</span>)
              </Label>
              <Textarea
                id="inspector-assistant-history"
                rows={4}
                value={historyRaw}
                onChange={(event) => setHistoryRaw(event.target.value)}
                placeholder={"user: We are discussing septic shock.\nassistant: Norepinephrine is first-line."}
                className="font-mono text-xs"
              />
            </div>
            <div>
              <Label htmlFor="inspector-assistant-memory">
                Pinned memory facts (one per line)
              </Label>
              <Textarea
                id="inspector-assistant-memory"
                rows={4}
                value={memoryRaw}
                onChange={(event) => setMemoryRaw(event.target.value)}
                placeholder={"Patient is 72 years old\nMAP target 65 mmHg"}
                className="font-mono text-xs"
              />
            </div>
          </div>
          <div className="flex flex-wrap items-end gap-3">
            <div>
              <Label htmlFor="inspector-assistant-speed">Speed mode</Label>
              <select
                id="inspector-assistant-speed"
                className="input"
                value={speedMode}
                onChange={(event) => setSpeedMode(event.target.value)}
              >
                <option value="quick">quick</option>
                <option value="moderate">moderate</option>
                <option value="thinker">thinker</option>
              </select>
            </div>
            <label className="flex items-center gap-2 pb-2 text-xs font-medium text-slate-700">
              <input
                type="checkbox"
                checked={webSearch}
                onChange={(event) => setWebSearch(event.target.checked)}
              />
              Preview web_search tool routing (never executed)
            </label>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Button onClick={() => mutation.mutate()} disabled={!message.trim() || mutation.isPending}>
              {mutation.isPending ? <Spinner /> : <Play className="h-4 w-4" />}
              Run assistant dry-run (0 LLM calls)
            </Button>
            <span className="text-xs text-slate-500">
              Assistant enabled: {status.assistantEnabled ? "yes" : "no"}
            </span>
          </div>
        </CardContent>
      </Card>

      {mutation.error ? <ErrorText>{errorMessage(mutation.error)}</ErrorText> : null}

      {result && (
        <div className="space-y-4">
          <Card>
            <CardHeader className="flex flex-wrap items-center gap-2">
              <CardTitle className="mr-auto">Dry-run result</CardTitle>
              <Badge tone="neutral">
                {result.provider}
                {result.model ? ` · ${result.model}` : ""}
              </Badge>
              {result.reasoningEffort && (
                <Badge tone="neutral">reasoning: {result.reasoningEffort}</Badge>
              )}
              <CallsBadge calls={result.networkCalls} llmCalls={result.llmCalls} />
            </CardHeader>
            <CardContent className="space-y-3">
              {result.notes.length > 0 && (
                <ul className="list-disc space-y-1 rounded-md border border-amber-200 bg-amber-50/70 px-3 py-2 pl-7 text-[11px] text-amber-800">
                  {result.notes.map((note, index) => (
                    <li key={index}>{note}</li>
                  ))}
                </ul>
              )}
              {result.toolPreview && (
                <div className="rounded-lg border border-sky-200 bg-sky-50 p-3 text-xs text-sky-900">
                  <div className="flex flex-wrap items-center gap-2 font-semibold">
                    <AlertTriangle className="h-3.5 w-3.5" />
                    Detected tool: {result.toolPreview.tool}
                    <Badge tone="warning">not executed</Badge>
                  </div>
                  <p className="mt-1 text-[11px]">{result.toolPreview.note}</p>
                  <pre className="mt-2 overflow-auto rounded bg-white/70 p-2 font-mono text-[11px]">
                    {JSON.stringify(result.toolPreview.args, null, 2)}
                  </pre>
                </div>
              )}
              {result.queries.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {result.queries.map((query, index) => (
                    <span
                      key={index}
                      className="rounded-md border border-slate-200 bg-slate-50 px-2 py-1 font-mono text-[11px] text-slate-700"
                    >
                      {query}
                    </span>
                  ))}
                </div>
              )}
              <div className="grid gap-2 sm:grid-cols-2">
                <JsonDetails title="Pinned memory facts" value={result.pinnedFacts || "(none)"} />
                <JsonDetails title="Memory text sent to the prompt" value={result.memoryText} />
              </div>
            </CardContent>
          </Card>
          <StepsList steps={result.steps} />
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Page
// ---------------------------------------------------------------------------

export function DevLlmInspectorPage() {
  const { workspaceId } = useParams<{ workspaceId: string }>();
  const ws = workspaceId || "";

  const statusQuery = useQuery<InspectorStatus>({
    queryKey: ["dev-inspector-status", ws],
    queryFn: () => get<InspectorStatus>(`/workspaces/${ws}/dev/llm-inspector/status`),
    enabled: Boolean(ws),
    retry: false,
  });

  const documentsQuery = useQuery<PageResult<DocumentItem>>({
    queryKey: ["documents", ws],
    queryFn: () => get<PageResult<DocumentItem>>(`/workspaces/${ws}/documents?limit=100`),
    enabled: Boolean(ws) && statusQuery.isSuccess,
  });

  if (statusQuery.isLoading) {
    return (
      <div className="flex items-center gap-2 text-sm text-slate-500">
        <Spinner /> Checking dev inspector status…
      </div>
    );
  }

  if (statusQuery.isError) {
    const error = statusQuery.error;
    if (error instanceof ApiError && error.status === 404) {
      return (
        <EmptyState
          title="Dev LLM Inspector is disabled"
          description="This page only exists in development. Set DEV_LLM_INSPECTOR_ENABLED=true in .env and keep ENV non-production (development/dev/local/test), then restart the API."
        />
      );
    }
    return <ErrorText>{errorMessage(error)}</ErrorText>;
  }

  const status = statusQuery.data;
  if (!status?.enabled) {
    return <EmptyState title="Dev LLM Inspector is disabled" />;
  }

  const documents = documentsQuery.data?.items || [];

  const flag = (label: string, on: boolean, tone: "success" | "neutral" = "neutral") => (
    <Badge tone={on ? "success" : tone}>{label}: {on ? "on" : "off"}</Badge>
  );

  return (
    <div className="space-y-4">
      <PageHeader
        title="LLM Prompt Inspector"
        description="Dev-only dry-run view of the exact text the app would send to the LLM at every step. No LLM request is ever dispatched from this page; local embedding/rerank calls are allowed for retrieval previews."
        actions={<CallsBadge />}
      />

      <Card>
        <CardContent className="flex flex-wrap items-center gap-1.5 pt-4">
          <Badge tone="draft">DEV ONLY</Badge>
          <Badge tone="neutral">ENV: {status.env}</Badge>
          <Badge tone="info">
            provider: {status.workspaceProvider}
            {status.workspaceModel ? ` · ${status.workspaceModel}` : ""}
          </Badge>
          <Badge tone="neutral">inference mode: {status.inferenceMode}</Badge>
          <Badge tone="neutral">
            embedding: {status.embeddingModel} ({status.embeddingDim}-d)
          </Badge>
          <Badge tone="neutral">reranker: {status.rerankerProfile}</Badge>
          <Badge tone="neutral">retrieval: {status.retrievalMode}</Badge>
          {flag("verifier", status.verifierEnabled)}
          {flag("semantic gate", status.semanticGateEnabled)}
          {flag("parent expansion", status.parentExpansion)}
          {flag("PHI redaction", status.phiRedactionEnabled)}
          {flag("semantic enrichment", status.semanticEnabled)}
          {flag("assistant", status.assistantEnabled)}
          {!status.externalConfigured && (
            <Badge tone="warning">
              <ShieldOff className="h-3 w-3" /> external key not configured
            </Badge>
          )}
        </CardContent>
      </Card>

      <Tabs defaultValue="profile">
        <TabsList className="flex flex-wrap">
          <TabsTrigger value="profile">Document profile</TabsTrigger>
          <TabsTrigger value="semantic">Semantic enrichment</TabsTrigger>
          <TabsTrigger value="chunkqa">Chunk QA</TabsTrigger>
          <TabsTrigger value="snapshot">Case snapshot</TabsTrigger>
          <TabsTrigger value="consultant">Consultant</TabsTrigger>
          <TabsTrigger value="assistant">Assistant</TabsTrigger>
        </TabsList>

        <TabsContent value="profile">
          <ProfileTab
            workspaceId={ws}
            documents={documents}
            documentsLoading={documentsQuery.isLoading}
          />
        </TabsContent>
        <TabsContent value="semantic">
          <SemanticTab
            workspaceId={ws}
            documents={documents}
            documentsLoading={documentsQuery.isLoading}
          />
        </TabsContent>
        <TabsContent value="chunkqa">
          <ChunkQaTab
            workspaceId={ws}
            documents={documents}
            documentsLoading={documentsQuery.isLoading}
          />
        </TabsContent>
        <TabsContent value="snapshot">
          <SnapshotTab workspaceId={ws} />
        </TabsContent>
        <TabsContent value="consultant">
          <ConsultantTab workspaceId={ws} status={status} />
        </TabsContent>
        <TabsContent value="assistant">
          <AssistantTab workspaceId={ws} status={status} />
        </TabsContent>
      </Tabs>
    </div>
  );
}
