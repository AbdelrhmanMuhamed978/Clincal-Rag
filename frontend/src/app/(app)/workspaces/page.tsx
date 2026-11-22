"use client";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { get, post } from "@/lib/api";
import { Workspace } from "@/lib/types";
import { useRouter } from "next/navigation";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

export default function WorkspacesPage() {
  const qc = useQueryClient();
  const router = useRouter();
  const [name, setName] = useState("");
  const { data } = useQuery<Workspace[]>({ queryKey: ["workspaces"], queryFn: () => get("/api/workspaces") });
  const create = useMutation({
    mutationFn: (n: string) => post<Workspace>("/api/workspaces", { name: n }),
    onSuccess: (w) => { qc.invalidateQueries({ queryKey: ["workspaces"] }); router.push(`/w/${w.id}/documents`); },
  });
  return (
    <div className="max-w-3xl mx-auto space-y-6">
      <h1 className="text-2xl font-bold">Workspaces</h1>
      <div className="flex gap-2">
        <Input value={name} onChange={e=>setName(e.target.value)} placeholder="New workspace name" />
        <Button onClick={() => name && create.mutate(name)}>Create</Button>
      </div>
      <div className="grid gap-4">
        {data?.map(w => (
          <Card key={w.id} className="cursor-pointer" onClick={() => router.push(`/w/${w.id}/documents`)}>
            <CardHeader><CardTitle>{w.name}</CardTitle></CardHeader>
            <CardContent className="text-sm text-muted-foreground">{w.id}</CardContent>
          </Card>
        ))}
      </div>
    </div>
  );
}
