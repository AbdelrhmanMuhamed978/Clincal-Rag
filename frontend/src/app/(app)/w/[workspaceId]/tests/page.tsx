"use client";
import { useParams } from "next/navigation";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { get, post } from "@/lib/api";
import { TestCase } from "@/lib/types";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";

export default function TestsPage() {
  const { workspaceId } = useParams<{ workspaceId: string }>();
  const qc = useQueryClient();
  const { data } = useQuery<TestCase[]>({ queryKey: ["tests", workspaceId], queryFn: () => get(`/api/workspaces/${workspaceId}/tests`) });
  const [name, setName] = useState("");
  const [input, setInput] = useState("");
  const create = useMutation({ mutationFn: () => post(`/api/workspaces/${workspaceId}/tests`, { name, inputText: input }), onSuccess: () => { qc.invalidateQueries({ queryKey: ["tests", workspaceId] }); setName(""); setInput(""); } });
  const run = useMutation({ mutationFn: () => post(`/api/workspaces/${workspaceId}/tests/run`, {}), onSuccess: () => qc.invalidateQueries({ queryKey: ["tests", workspaceId] }) });

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h1 className="text-2xl font-bold">Tests</h1>
        <Button onClick={() => run.mutate()} disabled={run.isPending}>Run all</Button>
      </div>
      <Card>
        <CardHeader><CardTitle>New case</CardTitle></CardHeader>
        <CardContent className="space-y-3">
          <Input value={name} onChange={e=>setName(e.target.value)} placeholder="Case name" />
          <Textarea value={input} onChange={e=>setInput(e.target.value)} rows={4} placeholder="Case text" />
          <Button onClick={() => name && input && create.mutate()}>Add</Button>
        </CardContent>
      </Card>
      <div className="space-y-3">
        {data?.map(t => (
          <Card key={t.id}>
            <CardHeader className="flex flex-row items-center justify-between">
              <CardTitle className="text-base">{t.name}</CardTitle>
              {t.lastRunAt && <Badge variant="secondary">run {t.lastRunAt}</Badge>}
            </CardHeader>
            <CardContent><p className="text-sm text-muted-foreground line-clamp-3">{t.inputText}</p></CardContent>
          </Card>
        ))}
      </div>
    </div>
  );
}
