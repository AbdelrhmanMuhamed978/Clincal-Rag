"use client";
import { useParams } from "next/navigation";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { get, post, patch } from "@/lib/api";
import { Chunk } from "@/lib/types";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Slider } from "@/components/ui/slider";
import { Loader2, CheckCircle, X, FileText, Brain, Zap, ShieldCheck } from "lucide-react";

const STATUS_COLORS: Record<string, string> = {
  accepted: "bg-emerald-50 border-emerald-100 text-emerald-700",
  rejected: "bg-rose-50 border-rose-100 text-rose-700",
  pending: "bg-amber-50 border-amber-100 text-amber-700",
  edited: "bg-blue-50 border-blue-100 text-blue-700",
};

export default function ChunkReviewPage() {
  const { workspaceId, docId } = useParams<{ workspaceId: string; docId: string }>();
  const qc = useQueryClient();
  const [guidance, setGuidance] = useState("keep each recommendation with its strength grade; never split tables");
  const [docText, setDocText] = useState("");
  const [threshold, setThreshold] = useState(0.85);
  const { data: chunks } = useQuery<Chunk[]>({ queryKey: ["chunks", workspaceId, docId], queryFn: () => get(`/api/workspaces/${workspaceId}/chunks?documentId=${docId}`) });

  const review = useMutation({ mutationFn: ({ id, status }: { id: string; status: string }) => patch(`/api/workspaces/${workspaceId}/chunks/${id}`, { status }), onSuccess: () => qc.invalidateQueries({ queryKey: ["chunks", workspaceId, docId] }) });
  const bulkAccept = useMutation({ mutationFn: () => post(`/api/workspaces/${workspaceId}/chunks/bulk-accept`, { minConfidence: threshold }), onSuccess: () => qc.invalidateQueries({ queryKey: ["chunks", workspaceId, docId] }) });
  const runChunker = useMutation({
    mutationFn: async () => {
      const res = await post(`/api/colab/chunk/run`, { text: docText || "--- Page 1 --- Document text needed.", guidance, max_tokens: 400 });
      const mapped = (res.chunks || []).map((c: any) => ({ documentId: docId, page: c.page, section: c.metadata?.section_path, text: c.text, status: "pending", confidence: c.metadata?.confidence, metadata: JSON.stringify(c.metadata) }));
      await post(`/api/workspaces/${workspaceId}/chunks/bulk`, mapped);
      qc.invalidateQueries({ queryKey: ["chunks", workspaceId, docId] });
    },
  });

  const accepted = chunks?.filter(c => c.status === "accepted").length ?? 0;
  const pending = chunks?.filter(c => c.status === "pending").length ?? 0;
  const rejected = chunks?.filter(c => c.status === "rejected").length ?? 0;

  return (
    <div className="space-y-6">
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold text-slate-900 tracking-tight">Chunk Review</h1>
          <p className="text-slate-500 mt-1">Review, accept, or edit hybrid-chunked passages.</p>
        </div>
        <div className="flex gap-3">
          <Button variant="outline" size="sm" onClick={() => docText && runChunker.mutate()} disabled={runChunker.isPending || !docText} className="bg-slate-900 hover:bg-slate-800 text-white shadow-sm">
            {runChunker.isPending ? <Loader2 className="w-4 h-4 mr-2 animate-spin" /> : <Zap className="w-4 h-4 mr-2" />} Run chunker (Colab)
          </Button>
          <Button onClick={() => bulkAccept.mutate()} disabled={bulkAccept.isPending || !pending} className="bg-emerald-600 hover:bg-emerald-700 text-white shadow-sm">
            Accept all ≥ {threshold.toFixed(2)} ({pending})
          </Button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-4 space-y-4">
          <Card className="border-slate-200 shadow-sm">
            <CardHeader className="px-5 py-4 border-b border-slate-100">
              <div className="flex items-center gap-2">
                <FileText className="w-5 h-5 text-slate-500" />
                <CardTitle className="text-sm font-semibold text-slate-900">Document text</CardTitle>
              </div>
            </CardHeader>
            <CardContent className="p-5">
              <Textarea value={docText} onChange={e => setDocText(e.target.value)} rows={12} className="text-sm text-slate-600 font-mono" placeholder="Paste document text here…" />
            </CardContent>
          </Card>

          <Card className="border-slate-200 shadow-sm bg-slate-50">
            <CardHeader className="px-5 py-4 border-b border-slate-100">
              <div className="flex items-center gap-2">
                <Brain className="w-5 h-5 text-slate-500" />
                <CardTitle className="text-sm font-semibold text-slate-900">Chunker guidance</CardTitle>
              </div>
            </CardHeader>
            <CardContent className="p-5">
              <Textarea value={guidance} onChange={e => setGuidance(e.target.value)} rows={4} className="text-sm text-slate-600" />
            </CardContent>
          </Card>
        </div>

        <div className="lg:col-span-8 space-y-4">
          <div className="grid grid-cols-4 gap-3">
            <Card className="border-slate-100 shadow-sm p-4">
              <div className="text-xs font-medium text-slate-500 uppercase tracking-wider">Total</div>
              <div className="text-2xl font-bold text-slate-900">{chunks?.length ?? 0}</div>
            </Card>
            <Card className="border-slate-100 shadow-sm p-4">
              <div className="text-xs font-medium text-slate-500 uppercase tracking-wider">Accepted</div>
              <div className="text-2xl font-bold text-emerald-700">{accepted}</div>
            </Card>
            <Card className="border-slate-100 shadow-sm p-4">
              <div className="text-xs font-medium text-slate-500 uppercase tracking-wider">Pending</div>
              <div className="text-2xl font-bold text-amber-700">{pending}</div>
            </Card>
            <Card className="border-slate-100 shadow-sm p-4">
              <div className="text-xs font-medium text-slate-500 uppercase tracking-wider">Rejected</div>
              <div className="text-2xl font-bold text-rose-700">{rejected}</div>
            </Card>
          </div>

          <div className="space-y-3 max-h-[calc(100vh-220px)] overflow-y-auto pr-2">
            {chunks?.map(c => (
              <div key={c.id} className="group border border-slate-200 rounded-xl p-4 bg-white shadow-sm hover:shadow-md transition-all duration-200">
                <div className="flex items-center justify-between mb-2">
                  <div className="flex items-center gap-2">
                    <Badge variant="secondary" className={`px-2.5 py-1 text-xs ${STATUS_COLORS[c.status]}`}>{c.status}</Badge>
                    <span className="text-xs font-medium text-slate-600">p.{c.page}</span>
                    {c.section && <span className="text-xs text-slate-400">· {c.section}</span>}
                  </div>
                </div>
                <div className="mb-3">
                  <p className="text-sm text-slate-700 leading-relaxed whitespace-pre-wrap font-mono">{c.text}</p>
                </div>
                <div className="flex gap-2">
                  <Button size="sm" onClick={() => review.mutate({ id: c.id, status: "accepted" })} className="bg-emerald-600 hover:bg-emerald-700 text-white px-3 py-1.5 text-xs font-medium shadow-sm" disabled={c.status === "accepted"}>
                    <CheckCircle className="w-3 h-3 mr-1" /> Accept
                  </Button>
                  <Button size="sm" variant="outline" onClick={() => review.mutate({ id: c.id, status: "rejected" })} className="border-rose-200 text-rose-600 hover:bg-rose-50 px-3 py-1.5 text-xs font-medium shadow-sm" disabled={c.status === "rejected"}>
                    <X className="w-3 h-3 mr-1" /> Reject
                  </Button>
                  <Button size="sm" variant="ghost" onClick={() => review.mutate({ id: c.id, status: "pending" })} className="text-slate-500 hover:bg-slate-100 px-3 py-1.5 text-xs font-medium shadow-sm">
                    Reset
                  </Button>
                </div>
              </div>
            ))}
            {!chunks?.length && (
              <div className="flex flex-col items-center justify-center py-12 text-center">
                <ShieldCheck className="w-12 h-12 text-slate-300 mx-auto mb-4" />
                <h3 className="text-sm font-medium text-slate-900">No chunks yet</h3>
                <p className="text-sm text-slate-500 mt-1 max-w-xs">Paste document text above and run the chunker.</p>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
