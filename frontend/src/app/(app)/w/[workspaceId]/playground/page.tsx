"use client";
import { useParams } from "next/navigation";
import { useState } from "react";
import { post } from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Card, CardContent } from "@/components/ui/card";

export default function PlaygroundPage() {
  const { workspaceId } = useParams<{ workspaceId: string }>();
  const [q, setQ] = useState("");
  const [result, setResult] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  async function run() {
    setLoading(true);
    try {
      const r = await post(`/api/workspaces/${workspaceId}/analyze`, { message: q });
      setResult(r);
    } finally { setLoading(false); }
  }
  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-bold">Playground</h1>
      <Textarea value={q} onChange={e=>setQ(e.target.value)} rows={4} placeholder="Ask a guideline question…" />
      <Button onClick={run} disabled={loading}>{loading ? "Running…" : "Run"}</Button>
      {result && (
        <Card><CardContent className="p-4">
          <pre className="text-xs overflow-auto">{JSON.stringify(result, null, 2)}</pre>
        </CardContent></Card>
      )}
    </div>
  );
}
