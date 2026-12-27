import { useEffect, useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import {
  ArrowRight,
  BrainCircuit,
  FileText,
  Gauge,
  MessageSquare,
  Plus,
  Send,
  Trash2,
  Wrench,
  X,
} from "lucide-react";
import { get, post, put, del, streamPost } from "@/lib/api";
import { splitCitationText } from "@/lib/citations";
import type {
  AssistantMessage,
  Citation,
  Conversation,
  ConversationMemory,
  ModelCatalog,
  Proposal,
  ProviderName,
  ToolCall,
} from "@/lib/types";
import { PageHeader } from "@/components/PageHeader";
import { AbbreviationCard } from "@/components/AbbreviationCard";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Textarea } from "@/components/ui/textarea";
import { ErrorText, Spinner } from "@/components/ui/feedback";
import { cn, truncate } from "@/lib/utils";

export function AssistantPage() {
  const { workspaceId } = useParams<{ workspaceId: string }>();
  const queryClient = useQueryClient();
  const [activeId, setActiveId] = useState<string | null>(null);
  const [messages, setMessages] = useState<AssistantMessage[]>([]);
  const [input, setInput] = useState("");
  const [model, setModel] = useState("");
  const [speedMode, setSpeedMode] = useState("moderate");
  const [reasoningEffort, setReasoningEffort] = useState("");
  const [webSearch, setWebSearch] = useState(false);
  const [sending, setSending] = useState(false);
  const [status, setStatus] = useState("");
  const [liveTools, setLiveTools] = useState<ToolCall[]>([]);
  const [liveContext, setLiveContext] = useState<{
    used: number;
    window: number;
    percent: number;
    summaryTokens: number;
    compactions: number;
    model: string;
  } | null>(null);
  const [error, setError] = useState("");
  const [selectedCitation, setSelectedCitation] = useState<Citation | null>(null);
  const [memoryKey, setMemoryKey] = useState("");
  const [memoryDisplay, setMemoryDisplay] = useState("");
  const [memoryCategory, setMemoryCategory] = useState("demographics");

  const catalogQuery = useQuery<ModelCatalog>({
    queryKey: ["models", workspaceId],
    queryFn: () => get<ModelCatalog>(`/workspaces/${workspaceId}/models`),
    enabled: Boolean(workspaceId),
  });
  const conversationsQuery = useQuery<Conversation[]>({
    queryKey: ["conversations", workspaceId],
    queryFn: () => get<Conversation[]>(`/workspaces/${workspaceId}/conversations`),
    enabled: Boolean(workspaceId),
  });
  const proposalsQuery = useQuery<Proposal[]>({
    queryKey: ["proposals", workspaceId],
    queryFn: () => get<Proposal[]>(`/workspaces/${workspaceId}/proposals?status=pending`),
    enabled: Boolean(workspaceId),
  });

  const catalog = catalogQuery.data;
  const visibleModels = useMemo(
    () =>
      (catalog?.models || []).filter(
        (item) => !catalog?.provider || item.provider === catalog.provider,
      ),
    [catalog],
  );
  const activeModel = useMemo(
    () => visibleModels.find((item) => item.id === (model || catalog?.defaultModel)),
    [visibleModels, model, catalog],
  );
  const selectedModel = model || catalog?.defaultModel || "";
  const activeProvider: ProviderName =
    activeModel?.provider === "groq" ? "groq" : activeModel?.provider === "colab" ? "colab" : "external";
  const reasoningOptions = activeModel?.reasoningEfforts?.length
    ? activeModel.reasoningEfforts
    : ["low", "default", "high", "max"];

  useEffect(() => {
    if (catalog && !model) setModel(catalog.defaultModel || "");
  }, [catalog, model]);

  const approve = useMutation({
    mutationFn: (id: string) =>
      post(`/workspaces/${workspaceId}/proposals/${id}/approve`, {}),
    onSuccess: () => {
      toast.success("Proposal applied");
      queryClient.invalidateQueries({ queryKey: ["proposals", workspaceId] });
      queryClient.invalidateQueries({ queryKey: ["chunks", workspaceId] });
    },
    onError: (err) => toast.error(err instanceof Error ? err.message : "Approval failed"),
  });
  const reject = useMutation({
    mutationFn: (id: string) =>
      post(`/workspaces/${workspaceId}/proposals/${id}/reject`, {}),
    onSuccess: () => {
      toast.success("Proposal rejected");
      queryClient.invalidateQueries({ queryKey: ["proposals", workspaceId] });
    },
    onError: (err) => toast.error(err instanceof Error ? err.message : "Rejection failed"),
  });

  const loadConversation = async (id: string) => {
    try {
      const data = await get<{ conversation: Conversation; messages: AssistantMessage[] }>(
        `/workspaces/${workspaceId}/conversations/${id}`,
      );
      setActiveId(id);
      setMessages(data.messages);
      setLiveContext(
        data.conversation.contextWindow
          ? {
              used: Number(data.conversation.contextTokens || 0),
              window: Number(data.conversation.contextWindow),
              percent: data.conversation.contextWindow
                ? (Number(data.conversation.contextTokens || 0) /
                    Number(data.conversation.contextWindow)) *
                  100
                : 0,
              summaryTokens: 0,
              compactions: Number(data.conversation.compactionCount || 0),
              model: "",
            }
          : null,
      );
      setError("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load conversation");
    }
  };

  const newChat = () => {
    setActiveId(null);
    setMessages([]);
    setInput("");
    setError("");
    setLiveTools([]);
    setLiveContext(null);
  };

  const removeConversation = async (id: string) => {
    try {
      await del(`/workspaces/${workspaceId}/conversations/${id}`);
      if (activeId === id) newChat();
      queryClient.invalidateQueries({ queryKey: ["conversations", workspaceId] });
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Could not delete conversation");
    }
  };

  const send = async () => {
    const text = input.trim();
    if (!text || sending) return;
    setInput("");
    setError("");
    setSending(true);
    setStatus("Starting");
    setLiveTools([]);
    const optimistic: AssistantMessage = {
      id: `local-${Date.now()}`,
      conversationId: activeId || "",
      role: "user",
      content: text,
      citations: [],
      toolCalls: [],
      usage: {},
    };
    setMessages((current) => [...current, optimistic]);
    try {
      await streamPost(
        `/workspaces/${workspaceId}/assistant/chat`,
        {
          conversationId: activeId,
          message: text,
          provider: activeProvider,
          model: activeProvider !== "colab" ? selectedModel : undefined,
          speedMode,
          reasoningEffort:
            activeProvider !== "colab" ? reasoningEffort || undefined : undefined,
          webSearch,
        },
        (event, data) => {
          const payload = data as Record<string, unknown>;
          if (event === "conversation") {
            const id = String(payload.id || "");
            if (id) setActiveId(id);
            queryClient.invalidateQueries({ queryKey: ["conversations", workspaceId] });
          } else if (event === "status") {
            setStatus(String(payload.message || ""));
          } else if (event === "tool") {
            setLiveTools((current) => [
              ...current,
              {
                tool: String(payload.tool || ""),
                status: String(payload.status || ""),
                summary: String(payload.summary || ""),
                result: payload.result as Record<string, unknown> | undefined,
              },
            ]);
          } else if (event === "context") {
            setLiveContext({
              used: Number(payload.used || 0),
              window: Number(payload.window || 0),
              percent: Number(payload.percent || 0),
              summaryTokens: Number(payload.summaryTokens || 0),
              compactions: Number(payload.compactions || 0),
              model: String(payload.model || ""),
            });
          } else if (event === "message") {
            setMessages((current) => [...current, payload as unknown as AssistantMessage]);
            setLiveTools([]);
            queryClient.invalidateQueries({ queryKey: ["conversations", workspaceId] });
            queryClient.invalidateQueries({ queryKey: ["proposals", workspaceId] });
          } else if (event === "error") {
            setError(String(payload.detail || "Assistant error"));
          }
        },
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Assistant request failed");
    } finally {
      setSending(false);
      setStatus("");
    }
  };

  const totalUsage = messages.reduce(
    (sum, message) => sum + Number(message.usage?.totalTokens || 0),
    0,
  );
  const totalCost = messages.reduce(
    (sum, message) => sum + Number(message.usage?.estimatedCost || 0),
    0,
  );
  const selfHosted =
    activeProvider === "colab" ||
    messages.some((message) => message.usage?.billing === "self_hosted");
  const contextWindow = liveContext?.window || activeModel?.contextWindow || 0;
  const contextUsed = liveContext?.used ?? 0;
  const contextPercent = liveContext?.percent ?? (contextWindow ? (contextUsed / contextWindow) * 100 : 0);
  const sessionModel = liveContext?.model || activeModel?.name || selectedModel;

  return (
    <div>
      <PageHeader
        title="Clinical assistant"
        description="Chat with the loaded guidelines, use tools, and review every corpus change before it is applied."
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <Button asChild variant="outline" size="sm">
              <Link to={`/w/${workspaceId}/ask`}>
                Consultant mode <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            </Button>
            <Button variant="outline" size="sm" onClick={newChat}>
              <Plus className="h-3.5 w-3.5" /> New chat
            </Button>
          </div>
        }
      />

      <div className="grid gap-4 lg:grid-cols-[260px_minmax(0,1fr)]">
        <div className="space-y-3">
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-sm">
                <MessageSquare className="h-4 w-4 text-teal-600" /> Conversations
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-1">
              {conversationsQuery.data?.map((conversation) => (
                <div
                  key={conversation.id}
                  className={cn(
                    "group flex items-center gap-1 rounded-md px-2 py-1.5 text-xs",
                    conversation.id === activeId ? "bg-teal-50 text-teal-900" : "hover:bg-slate-50",
                  )}
                >
                  <button
                    className="min-w-0 flex-1 truncate text-left"
                    onClick={() => loadConversation(conversation.id)}
                  >
                    {truncate(conversation.title, 38)}
                  </button>
                  <button
                    className="opacity-0 transition group-hover:opacity-100"
                    onClick={() => removeConversation(conversation.id)}
                    aria-label="Delete conversation"
                  >
                    <Trash2 className="h-3.5 w-3.5 text-slate-400" />
                  </button>
                </div>
              ))}
              {!conversationsQuery.data?.length && (
                <p className="text-xs text-slate-500">No conversations yet.</p>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-sm">
                <Gauge className="h-4 w-4 text-teal-600" /> Session
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-1 text-[11px] text-slate-600">
              <div className="flex justify-between gap-2">
                <span>Model</span>
                <span className="truncate font-medium text-slate-800" title={sessionModel}>
                  {sessionModel || "—"}
                </span>
              </div>
              <div className="flex justify-between">
                <span>Context limit</span>
                <span>{contextWindow ? contextWindow.toLocaleString() : "—"}</span>
              </div>
              <div className="flex justify-between">
                <span>Total tokens</span>
                <span>{totalUsage.toLocaleString()}</span>
              </div>
              <div className="flex justify-between">
                <span>Context usage</span>
                <span>
                  {contextWindow
                    ? `${contextUsed.toLocaleString()} · ${contextPercent.toFixed(1)}%`
                    : "—"}
                </span>
              </div>
              {liveContext && liveContext.compactions > 0 && (
                <div className="flex justify-between">
                  <span>Summarized</span>
                  <span>
                    {liveContext.compactions}× · {liveContext.summaryTokens.toLocaleString()} tok
                  </span>
                </div>
              )}
              <div className="flex justify-between gap-2">
                <span>Cost</span>
                <span className="text-right">
                  {selfHosted ? "Self-hosted · no API cost" : `$${totalCost.toFixed(4)}`}
                </span>
              </div>
              <div className="flex justify-between">
                <span>Messages</span>
                <span>{messages.length}</span>
              </div>
              <div className="flex justify-between">
                <span>Speed</span>
                <span className="capitalize">{speedMode}</span>
              </div>
            </CardContent>
          </Card>

          {proposalsQuery.data && proposalsQuery.data.length > 0 && (
            <Card className="border-amber-200">
              <CardHeader>
                <CardTitle className="flex items-center gap-2 text-sm">
                  <Wrench className="h-4 w-4 text-amber-600" /> Pending proposals
                </CardTitle>
              </CardHeader>
              <CardContent className="space-y-2">
                {proposalsQuery.data.map((proposal) => (
                  <div key={proposal.id} className="rounded-md border border-amber-100 bg-amber-50 p-2 text-[11px]">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-amber-900">{proposal.type}</span>
                      <Badge tone="warning">{proposal.status}</Badge>
                    </div>
                    <p className="mt-1 text-amber-800">{proposal.summary}</p>
                    <pre className="mt-1 max-h-24 overflow-auto whitespace-pre-wrap text-[10px] text-amber-700">
                      {JSON.stringify(proposal.payload, null, 2)}
                    </pre>
                    <div className="mt-2 flex gap-1">
                      <Button
                        size="sm"
                        className="h-6 px-2 text-[10px]"
                        onClick={() => approve.mutate(proposal.id)}
                        disabled={approve.isPending}
                      >
                        Approve
                      </Button>
                      <Button
                        size="sm"
                        variant="outline"
                        className="h-6 px-2 text-[10px]"
                        onClick={() => reject.mutate(proposal.id)}
                        disabled={reject.isPending}
                      >
                        Reject
                      </Button>
                    </div>
                  </div>
                ))}
              </CardContent>
            </Card>
          )}
        </div>

        <Card className="flex min-h-[70vh] flex-col">
          <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2 border-b border-slate-100">
            <CardTitle className="flex items-center gap-2 text-base">
              <BrainCircuit className="h-4 w-4 text-teal-600" /> Assistant
            </CardTitle>
            <div className="flex flex-wrap items-center gap-2 text-[11px]">
              <select className="input h-8 w-44 text-xs" value={selectedModel} onChange={(e) => { setModel(e.target.value); setReasoningEffort(""); }}>
                {visibleModels.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.name}
                  </option>
                ))}
              </select>
              <select className="input h-8 w-28 text-xs" value={speedMode} onChange={(e) => setSpeedMode(e.target.value)}>
                <option value="quick">Quick</option>
                <option value="moderate">Moderate</option>
                <option value="thinker">Thinker</option>
              </select>
              <select
                className="input h-8 w-28 text-xs"
                value={reasoningEffort}
                onChange={(e) => setReasoningEffort(e.target.value)}
                disabled={activeProvider === "colab" || !activeModel?.reasoningEfforts?.length}
              >
                <option value="">Auto</option>
                {reasoningOptions.map((level) => (
                  <option key={level} value={level}>
                    {level}
                  </option>
                ))}
              </select>
              <label className="flex items-center gap-1 text-[11px] text-slate-600">
                <input type="checkbox" checked={webSearch} onChange={(e) => setWebSearch(e.target.checked)} />
                Web
              </label>
            </div>
          </CardHeader>
          <CardContent className="flex min-h-0 flex-1 flex-col gap-3 pt-4">
            <div className="min-h-0 flex-1 space-y-3 overflow-y-auto pr-1">
              {messages.length === 0 && (
                <div className="rounded-lg border border-dashed border-slate-200 bg-slate-50 p-6 text-sm text-slate-600">
                  <p className="font-semibold text-slate-800">Ask about a guideline, a case, or the corpus.</p>
                  <p className="mt-2 text-xs">
                    Examples: “What does the guideline recommend for cryptococcal meningitis induction?”,
                    “Which chunks mention amphotericin toxicity?”, “Search the web for the latest WHO
                    cryptococcal guidance”, or “Propose archiving a chunk after review.”
                  </p>
                  <p className="mt-2 text-[11px] text-amber-700">
                    General medical information is labelled separately from guideline-verified evidence.
                    Corpus edits require approval.
                  </p>
                </div>
              )}
              {messages.map((message) => (
                <ChatMessage
                  key={message.id}
                  message={message}
                  onCitation={setSelectedCitation}
                />
              ))}
              {liveTools.map((tool, index) => (
                <div key={`${tool.tool}-${index}`} className="rounded-lg border border-sky-200 bg-sky-50 p-2 text-[11px] text-sky-900">
                  <span className="font-semibold">{tool.tool}</span> · {tool.summary || tool.status}
                </div>
              ))}
            </div>

            {status && (
              <div className="flex items-center gap-2 rounded-lg border border-sky-200 bg-sky-50 px-3 py-2 text-xs text-sky-800">
                <Spinner /> {status}
              </div>
            )}
            <ErrorText>{error}</ErrorText>
            <div className="border-t border-slate-100 pt-3">
              <Textarea
                value={input}
                onChange={(event) => setInput(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey) {
                    event.preventDefault();
                    void send();
                  }
                }}
                rows={3}
                placeholder="Ask a question, request a tool, or describe a corpus change…"
                className="font-mono text-xs"
                disabled={sending}
              />
              <div className="mt-2 flex items-center justify-between gap-2">
                <span className="text-[11px] text-slate-400">
                  Enter to send · Shift+Enter for a new line · citations open the source chunk
                </span>
                <Button onClick={() => void send()} disabled={!input.trim() || sending}>
                  {sending ? <Spinner /> : <Send className="h-4 w-4" />} Send
                </Button>
              </div>
            </div>
          </CardContent>
        </Card>
      </div>

      {selectedCitation && (
        <CitationDialog
          citation={selectedCitation}
          workspaceId={workspaceId || ""}
          onClose={() => setSelectedCitation(null)}
        />
      )}
    </div>
  );
}

function ChatMessage({
  message,
  onCitation,
}: {
  message: AssistantMessage;
  onCitation: (citation: Citation) => void;
}) {
  const isUser = message.role === "user";
  return (
    <div className={cn("flex", isUser ? "justify-end" : "justify-start")}>
      <div
        className={cn(
          "max-w-[85%] rounded-xl px-3 py-2 text-sm",
          isUser ? "bg-teal-700 text-white" : "border border-slate-200 bg-white text-slate-800",
        )}
      >
        <div className="mb-1 flex items-center gap-2 text-[10px] uppercase tracking-wide opacity-70">
          {isUser ? "You" : "Assistant"}
          {!isUser && message.answer?.source === "deterministic" && <Badge tone="warning">general</Badge>}
        </div>
        <CitationText
          text={message.content}
          citations={message.citations || []}
          onCitation={onCitation}
        />
        {message.answer?.medications && message.answer.medications.length > 0 && (
          <div className="mt-2 overflow-x-auto">
            <table className="w-full text-[11px]">
              <thead className="text-left text-slate-500">
                <tr>
                  <th className="pr-2">Drug</th>
                  <th className="pr-2">Dose</th>
                  <th className="pr-2">Route</th>
                  <th>Frequency</th>
                </tr>
              </thead>
              <tbody>
                {message.answer.medications.map((med, index) => (
                  <tr key={`${med.drug}-${index}`} className="border-t border-slate-100">
                    <td className="pr-2 font-medium">{med.drug}</td>
                    <td className="pr-2">{med.dose || "—"}</td>
                    <td className="pr-2">{med.route || "—"}</td>
                    <td>{med.frequency || "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {message.answer?.empiricTherapy && message.answer.empiricTherapy.length > 0 && (
          <div className="mt-2 rounded border border-amber-200 bg-amber-50 p-2 text-[11px] text-amber-900">
            <span className="font-semibold">Empiric therapy: </span>
            {message.answer.empiricTherapy.map((item, index) => (
              <span key={`${item.text}-${index}`}>
                {item.text} ({item.label.replaceAll("_", " ")})
                {item.evidenceType === "local_policy" ? " [local policy, not guideline evidence]" : ""}{" "}
              </span>
            ))}
          </div>
        )}
        {message.answer?.conflicts && message.answer.conflicts.length > 0 && (
          <div className="mt-2 rounded border border-rose-200 bg-rose-50 p-2 text-[11px] text-rose-900">
            <span className="font-semibold">Guideline conflict: </span>
            {message.answer.conflicts
              .map((conflict) => `${conflict.topic} (supports [${conflict.supports.citation ?? "?"}], opposes [${conflict.opposes.citation ?? "?"}])`)
              .join("; ")}
          </div>
        )}
        {message.toolCalls && message.toolCalls.length > 0 && (
          <details className="mt-2 rounded-md border border-slate-200 bg-slate-50 p-2 text-[11px]">
            <summary className="flex cursor-pointer items-center gap-1 font-semibold text-slate-700">
              <Wrench className="h-3 w-3" /> Tool activity ({message.toolCalls.length})
            </summary>
            <div className="mt-2 space-y-1">
              {message.toolCalls.map((tool, index) => (
                <div key={`${tool.tool}-${index}`} className="rounded bg-white p-1.5">
                  <span className="font-semibold">{tool.tool}</span> · {tool.summary || tool.status}
                </div>
              ))}
            </div>
          </details>
        )}
        {message.meta && message.meta.verified === false && (
          <p className="mt-1 text-[10px] text-amber-700">No verified guideline recommendation for this message.</p>
        )}
      </div>
    </div>
  );
}

function CitationText({
  text,
  citations,
  onCitation,
}: {
  text: string;
  citations: Citation[];
  onCitation: (citation: Citation) => void;
}) {
  return (
    <span className="whitespace-pre-wrap">
      {splitCitationText(text).map((part, index) => {
        if ("text" in part) return <span key={index}>{part.text}</span>;
        return (
          <span key={index}>
            {part.ids.map((id) => {
              const citation = citations.find((item) => item.id === id);
              if (!citation) {
                return (
                  <span
                    key={`${index}-${id}`}
                    className="mx-0.5 inline-flex rounded bg-slate-100 px-1 py-0.5 text-[10px] font-semibold text-slate-500"
                    title="Source not attached to this response"
                  >
                    {id}
                  </span>
                );
              }
              return (
                <button
                  key={`${index}-${id}`}
                  className="mx-0.5 inline-flex rounded bg-teal-100 px-1 py-0.5 text-[10px] font-semibold text-teal-800 hover:bg-teal-200"
                  onClick={() => onCitation(citation)}
                  title={[citation.label, citation.section, citation.page ? `p.${citation.page}` : ""]
                    .filter(Boolean)
                    .join(" · ")}
                >
                  {id}
                </button>
              );
            })}
          </span>
        );
      })}
    </span>
  );
}

function CitationDialog({
  citation,
  workspaceId,
  onClose,
}: {
  citation: Citation;
  workspaceId: string;
  onClose: () => void;
}) {
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/30 p-4">
      <Card className="w-full max-w-lg">
        <CardHeader className="flex flex-row items-start justify-between">
          <div>
            <CardTitle className="text-base">Citation {citation.id}</CardTitle>
            <p className="mt-1 text-xs text-slate-500">
              {citation.label} · {citation.section || "General"} · p.{citation.page || "—"}
            </p>
          </div>
          <Button variant="ghost" size="sm" onClick={onClose}>
            <X className="h-4 w-4" />
          </Button>
        </CardHeader>
        <CardContent className="space-y-3">
          {citation.excerpt && (
            <p className="rounded-md bg-slate-50 p-3 font-mono text-[11px] text-slate-600">
              {citation.excerpt}
            </p>
          )}
          <div className="grid gap-2">
            <Button asChild variant="outline" disabled={!citation.documentId || !citation.chunkId}>
              <Link
                to={
                  citation.documentId && citation.chunkId
                    ? `/w/${workspaceId}/documents/${citation.documentId}/chunks?chunkId=${citation.chunkId}`
                    : "#"
                }
              >
                <FileText className="mr-2 h-4 w-4" /> Open indexed chunk
              </Link>
            </Button>
            <Button asChild variant="outline" disabled={!citation.documentId || !citation.page}>
              <Link
                to={
                  citation.documentId && citation.page
                    ? `/w/${workspaceId}/documents/${citation.documentId}/view?page=${citation.page}`
                    : "#"
                }
              >
                <FileText className="mr-2 h-4 w-4" /> Open PDF page
              </Link>
            </Button>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
