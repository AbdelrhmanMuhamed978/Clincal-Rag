import { useEffect, useMemo, useState } from "react";
import { useParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { Lock, Save, Send } from "lucide-react";
import { get, post } from "@/lib/api";
import type { ConfigVersion } from "@/lib/types";
import { PageHeader } from "@/components/PageHeader";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { ErrorText, Spinner } from "@/components/ui/feedback";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { formatDate } from "@/lib/utils";

interface RetrievalConfig {
  minRerank?: number;
  topK?: number;
  maxChunks?: number;
  queriesPerProblem?: number;
  maxQueriesPerProblem?: number;
  maxTotalQueries?: number;
  maxProblems?: number;
  includeDraft?: boolean;
}

export function WorkflowPage() {
  const { workspaceId } = useParams<{ workspaceId: string }>();
  const queryClient = useQueryClient();
  const [planPrompt, setPlanPrompt] = useState("");
  const [answerPrompt, setAnswerPrompt] = useState("");
  const [rewritePrompt, setRewritePrompt] = useState("");
  const [minRerank, setMinRerank] = useState(0.3);
  const [topK, setTopK] = useState(8);
  const [maxChunks, setMaxChunks] = useState(8);
  const [queriesPerProblem, setQueriesPerProblem] = useState(2);
  const [maxQueriesPerProblem, setMaxQueriesPerProblem] = useState(4);
  const [maxTotalQueries, setMaxTotalQueries] = useState(24);
  const [maxProblems, setMaxProblems] = useState(8);
  const [includeDraft, setIncludeDraft] = useState(false);
  const [baseConfig, setBaseConfig] = useState<Record<string, unknown>>({});
  const [error, setError] = useState("");

  const publishedQuery = useQuery<ConfigVersion>({
    queryKey: ["config-published", workspaceId],
    queryFn: () => get<ConfigVersion>(`/workspaces/${workspaceId}/config/published`),
    enabled: Boolean(workspaceId),
  });
  const listQuery = useQuery<ConfigVersion[]>({
    queryKey: ["configs", workspaceId],
    queryFn: () => get<ConfigVersion[]>(`/workspaces/${workspaceId}/config`),
    enabled: Boolean(workspaceId),
  });

  const published = publishedQuery.data;
  useEffect(() => {
    if (!published) return;
    const config = (published.config || {}) as Record<string, unknown>;
    setBaseConfig(config);
    const prompts = (config.prompts || {}) as Record<string, string | null>;
    const retrieval = (config.retrieval || {}) as RetrievalConfig;
    setPlanPrompt(prompts.plan || "");
    setAnswerPrompt(prompts.answer || "");
    setRewritePrompt(prompts.rewrite || "");
    setMinRerank(Number(retrieval.minRerank ?? 0.3));
    setTopK(Number(retrieval.topK ?? 8));
    setMaxChunks(Number(retrieval.maxChunks ?? 8));
    setQueriesPerProblem(Number(retrieval.queriesPerProblem ?? 2));
    setMaxQueriesPerProblem(
      Number(retrieval.maxQueriesPerProblem ?? retrieval.queriesPerProblem ?? 4),
    );
    setMaxTotalQueries(Number(retrieval.maxTotalQueries ?? 24));
    setMaxProblems(Number(retrieval.maxProblems ?? 8));
    setIncludeDraft(Boolean(retrieval.includeDraft));
  }, [published]);

  const configObject = useMemo(() => {
    // Preserve per-workspace fields this form does not edit (chunking, safety)
    // instead of overwriting them with template defaults on every draft.
    const chunking =
      (baseConfig.chunking as Record<string, unknown> | undefined) ?? {
        maxTokens: 500,
        llmEnabled: false,
      };
    const safety =
      (baseConfig.safety as Record<string, unknown> | undefined) ?? {
        verifierLocked: true,
        minQuoteMatch: 0.88,
      };
    return {
      ...baseConfig,
      prompts: {
        plan: planPrompt || null,
        answer: answerPrompt || null,
        rewrite: rewritePrompt || null,
      },
      retrieval: {
        minRerank: Number(minRerank),
        topK: Number(topK),
        maxChunks: Number(maxChunks),
        queriesPerProblem: Number(queriesPerProblem),
        maxQueriesPerProblem: Number(maxQueriesPerProblem),
        maxTotalQueries: Number(maxTotalQueries),
        maxProblems: Number(maxProblems),
        includeDraft,
      },
      chunking,
      safety,
    };
  }, [
    baseConfig,
    planPrompt,
    answerPrompt,
    rewritePrompt,
    minRerank,
    topK,
    maxChunks,
    queriesPerProblem,
    maxQueriesPerProblem,
    maxTotalQueries,
    maxProblems,
    includeDraft,
  ]);

  const saveDraft = useMutation({
    mutationFn: () => post<ConfigVersion>(`/workspaces/${workspaceId}/config/draft`, { config: configObject }),
    onSuccess: () => {
      toast.success("Draft saved");
      queryClient.invalidateQueries({ queryKey: ["configs", workspaceId] });
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Could not save draft"),
  });

  const publish = useMutation({
    mutationFn: (configId: string) =>
      post<ConfigVersion>(`/workspaces/${workspaceId}/config/${configId}/publish`, {
        expectedPublishedId: published?.id ?? null,
      }),
    onSuccess: () => {
      toast.success("Config published");
      queryClient.invalidateQueries({ queryKey: ["configs", workspaceId] });
      queryClient.invalidateQueries({ queryKey: ["config-published", workspaceId] });
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Publish failed"),
  });

  return (
    <div>
      <PageHeader
        title="Workflow configuration"
        description="Prompts and retrieval settings are versioned. Only the published version serves users."
        actions={
          <>
            <Badge tone="neutral">Published v{published?.version ?? "—"}</Badge>
            <Badge tone="success" className="gap-1">
              <Lock className="h-3 w-3" /> Verifier locked
            </Badge>
            <Button variant="outline" size="sm" onClick={() => saveDraft.mutate()} disabled={saveDraft.isPending}>
              {saveDraft.isPending ? <Spinner /> : <Save className="h-3.5 w-3.5" />} Save draft
            </Button>
          </>
        }
      />

      <ErrorText>{error}</ErrorText>
      {publishedQuery.isLoading ? (
        <div className="flex items-center gap-2 text-sm text-slate-500">
          <Spinner /> Loading configuration…
        </div>
      ) : (
        <Tabs defaultValue="prompts">
          <TabsList>
            <TabsTrigger value="prompts">Prompts</TabsTrigger>
            <TabsTrigger value="retrieval">Retrieval</TabsTrigger>
            <TabsTrigger value="json">JSON</TabsTrigger>
            <TabsTrigger value="versions">Versions ({listQuery.data?.length ?? 0})</TabsTrigger>
          </TabsList>

          <TabsContent value="prompts" className="space-y-4">
            <Card>
              <CardContent className="space-y-4 pt-4">
                <div>
                  <Label>Plan prompt</Label>
                  <Textarea rows={6} value={planPrompt} onChange={(event) => setPlanPrompt(event.target.value)} placeholder="Leave blank to use the built-in plan prompt." />
                </div>
                <div>
                  <Label>Answer prompt</Label>
                  <Textarea rows={8} value={answerPrompt} onChange={(event) => setAnswerPrompt(event.target.value)} placeholder="Leave blank to use the built-in answer prompt." />
                </div>
                <div>
                  <Label>Rewrite prompt</Label>
                  <Textarea rows={4} value={rewritePrompt} onChange={(event) => setRewritePrompt(event.target.value)} placeholder="Leave blank to use the built-in rewrite prompt." />
                </div>
                <p className="text-xs text-slate-500">
                  Variables: {"{case} {problem} {patient} {context} {k} {n} {q}"}. The verifier is
                  code-only and cannot be disabled by configuration.
                </p>
              </CardContent>
            </Card>
          </TabsContent>

          <TabsContent value="retrieval">
            <Card>
              <CardContent className="grid gap-4 pt-4 sm:grid-cols-2 lg:grid-cols-3">
                <div>
                  <Label>Minimum rerank score</Label>
                  <Input type="number" step="0.05" value={minRerank} onChange={(e) => setMinRerank(Number(e.target.value))} />
                </div>
                <div>
                  <Label>Top-k sources</Label>
                  <Input type="number" value={topK} onChange={(e) => setTopK(Number(e.target.value))} />
                </div>
                <div>
                  <Label>Max chunks per problem</Label>
                  <Input type="number" value={maxChunks} onChange={(e) => setMaxChunks(Number(e.target.value))} />
                </div>
                <div>
                  <Label>Max queries per problem</Label>
                  <Input type="number" min={1} max={10} value={maxQueriesPerProblem} onChange={(e) => setMaxQueriesPerProblem(Number(e.target.value))} />
                  <p className="mt-1 text-[11px] text-slate-400">
                    The LLM decides the actual count; this is the hard cap.
                  </p>
                </div>
                <div>
                  <Label>Max total queries</Label>
                  <Input type="number" min={1} max={60} value={maxTotalQueries} onChange={(e) => setMaxTotalQueries(Number(e.target.value))} />
                </div>
                <div>
                  <Label>Max problems per case</Label>
                  <Input type="number" value={maxProblems} onChange={(e) => setMaxProblems(Number(e.target.value))} />
                </div>
                <label className="flex items-end gap-2 pb-2 text-xs text-slate-600">
                  <input type="checkbox" checked={includeDraft} onChange={(e) => setIncludeDraft(e.target.checked)} />
                  Include draft guidelines by default
                </label>
              </CardContent>
            </Card>
          </TabsContent>

          <TabsContent value="json">
            <Card>
              <CardContent className="pt-4">
                <pre className="max-h-[60vh] overflow-auto rounded-md bg-slate-950 p-4 text-xs text-slate-100">
                  {JSON.stringify(configObject, null, 2)}
                </pre>
              </CardContent>
            </Card>
          </TabsContent>

          <TabsContent value="versions">
            <Card>
              <CardContent className="pt-4">
                <div className="divide-y divide-slate-100">
                  {listQuery.data?.map((config) => (
                    <div key={config.id} className="flex flex-wrap items-center justify-between gap-2 py-3">
                      <div>
                        <div className="flex items-center gap-2 text-sm font-semibold text-slate-800">
                          v{config.version}
                          <Badge tone={config.status === "published" ? "success" : config.status === "draft" ? "warning" : "neutral"}>
                            {config.status}
                          </Badge>
                        </div>
                        <div className="text-xs text-slate-500">
                          Created {formatDate(config.createdAt)}
                          {config.publishedAt ? ` · published ${formatDate(config.publishedAt)}` : ""}
                        </div>
                      </div>
                      {config.status === "draft" && (
                        <Button size="sm" onClick={() => publish.mutate(config.id)} disabled={publish.isPending}>
                          <Send className="h-3.5 w-3.5" /> Publish v{config.version}
                        </Button>
                      )}
                    </div>
                  ))}
                </div>
                <p className="mt-3 text-xs text-slate-500">
                  Publishing archives the previous published version. In-flight runs keep the
                  config version they started with.
                </p>
              </CardContent>
            </Card>
          </TabsContent>
        </Tabs>
      )}
    </div>
  );
}
