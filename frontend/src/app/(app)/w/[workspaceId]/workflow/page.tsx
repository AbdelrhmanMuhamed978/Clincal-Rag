"use client";
import { useParams } from "next/navigation";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { useState, useEffect } from "react";
import { get, post } from "@/lib/api";
import { ConfigVersion } from "@/lib/types";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";

const STEPS = ["Read case", "Plan", "Retrieve", "Draft", "Verify", "Reconcile"];

export default function WorkflowPage() {
  const { workspaceId } = useParams<{ workspaceId: string }>();
  const qc = useQueryClient();
  const { data: cfg } = useQuery<ConfigVersion>({ queryKey: ["config", workspaceId, "published"], queryFn: () => get(`/api/workspaces/${workspaceId}/config/published`) });
  const parsed = cfg ? JSON.parse(cfg.configJson) : null;
  const [draftJson, setDraftJson] = useState("");
  const [planPrompt, setPlanPrompt] = useState("");
  const [answerPrompt, setAnswerPrompt] = useState("");
  const [rewritePrompt, setRewritePrompt] = useState("");
  const [minRerank, setMinRerank] = useState(0.3);
  const [topK, setTopK] = useState(8);

  useEffect(() => {
    if (!parsed) return;
    setPlanPrompt(parsed?.prompts?.plan || "");
    setAnswerPrompt(parsed?.prompts?.answer || "");
    setRewritePrompt(parsed?.prompts?.rewrite || "");
    setMinRerank(parsed?.retrieval?.minRerank ?? 0.3);
    setTopK(parsed?.retrieval?.topK ?? 8);
    setDraftJson(JSON.stringify(parsed, null, 2));
  }, [parsed]);

  const saveDraft = useMutation({
    mutationFn: () => post(`/api/workspaces/${workspaceId}/config/draft`, { configJson: JSON.stringify({ prompts: { plan: planPrompt, answer: answerPrompt, rewrite: rewritePrompt }, retrieval: { minRerank, topK } }) }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["config", workspaceId] }),
  });
  const publish = useMutation({
    mutationFn: (id: string) => post(`/api/workspaces/${workspaceId}/config/${id}/publish`, {}),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["config", workspaceId, "published"] }),
  });

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h1 className="text-2xl font-bold">Workflow</h1>
        <div className="flex gap-2">
          <Badge variant="secondary">Published v{cfg?.version}</Badge>
          <Button variant="outline" onClick={() => saveDraft.mutate()}>Save draft</Button>
          <Button onClick={() => { /* publish last draft */ }} disabled>Run tests to publish</Button>
        </div>
      </div>
      <div className="flex gap-2 flex-wrap">
        {STEPS.map(s => (
          <Card key={s} className="w-32"><CardContent className="p-3 text-center text-sm font-medium">{s}{s === "Verify" && <div className="text-xs text-amber-600 mt-1">Safety-locked</div>}</CardContent></Card>
        ))}
      </div>
      <Tabs defaultValue="prompts">
        <TabsList><TabsTrigger value="prompts">Prompts</TabsTrigger><TabsTrigger value="retrieval">Retrieval</TabsTrigger><TabsTrigger value="json">JSON</TabsTrigger></TabsList>
        <TabsContent value="prompts" className="space-y-4">
          <div><Label>Plan prompt</Label><Textarea value={planPrompt} onChange={e=>setPlanPrompt(e.target.value)} rows={6}/></div>
          <div><Label>Answer prompt</Label><Textarea value={answerPrompt} onChange={e=>setAnswerPrompt(e.target.value)} rows={6}/></div>
          <div><Label>Rewrite prompt</Label><Textarea value={rewritePrompt} onChange={e=>setRewritePrompt(e.target.value)} rows={4}/></div>
        </TabsContent>
        <TabsContent value="retrieval" className="space-y-4">
          <div><Label>Min rerank</Label><Input type="number" step="0.05" value={minRerank} onChange={e=>setMinRerank(Number(e.target.value))}/></div>
          <div><Label>Top-k</Label><Input type="number" value={topK} onChange={e=>setTopK(Number(e.target.value))}/></div>
        </TabsContent>
        <TabsContent value="json"><pre className="bg-muted p-4 rounded text-xs overflow-auto">{cfg?.configJson}</pre></TabsContent>
      </Tabs>
      <p className="text-xs text-muted-foreground">Variables: {"{case} {problem} {patient} {context} {k} {n} {q}"}</p>
    </div>
  );
}


