"use client";
import { useParams } from "next/navigation";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { get, post, patch, del } from "@/lib/api";
import { Rule } from "@/lib/types";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { Label } from "@/components/ui/label";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";

export default function RulesPage() {
  const { workspaceId } = useParams<{ workspaceId: string }>();
  const qc = useQueryClient();
  const { data } = useQuery<Rule[]>({ queryKey: ["rules", workspaceId], queryFn: () => get(`/api/workspaces/${workspaceId}/rules`) });
  const [title, setTitle] = useState("");
  const [message, setMessage] = useState("");
  const [level, setLevel] = useState("individual_review");
  const create = useMutation({
    mutationFn: () => post(`/api/workspaces/${workspaceId}/rules`, { ruleId: title.toLowerCase().replace(/\s+/g, "_"), title, level, message, caseLevel: false, sources: "[]" }),
    onSuccess: () => { qc.invalidateQueries({ queryKey: ["rules", workspaceId] }); setTitle(""); setMessage(""); },
  });

  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-bold">Rules</h1>
      <Card>
        <CardHeader><CardTitle>New rule</CardTitle></CardHeader>
        <CardContent className="space-y-3">
          <div><Label>Title</Label><Input value={title} onChange={e=>setTitle(e.target.value)} /></div>
          <div><Label>Level</Label><Input value={level} onChange={e=>setLevel(e.target.value)} /></div>
          <div><Label>Message</Label><Textarea value={message} onChange={e=>setMessage(e.target.value)} rows={3} /></div>
          <Button onClick={() => title && create.mutate()}>Add rule</Button>
        </CardContent>
      </Card>
      <div className="space-y-3">
        {data?.map(r => (
          <Card key={r.id}>
            <CardHeader className="flex flex-row items-center justify-between">
              <CardTitle className="text-base">{r.title}</CardTitle>
              <Badge>{r.level}</Badge>
            </CardHeader>
            <CardContent className="space-y-2">
              <p className="text-sm">{r.message}</p>
              <Button size="sm" variant="destructive" onClick={() => del(`/api/workspaces/${workspaceId}/rules/${r.id}`).then(() => qc.invalidateQueries({ queryKey: ["rules", workspaceId] }))}>Delete</Button>
            </CardContent>
          </Card>
        ))}
      </div>
    </div>
  );
}
