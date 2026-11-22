"use client";
import { useParams } from "next/navigation";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { get, post, postForm } from "@/lib/api";
import { Document } from "@/lib/types";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";
import { useDropzone } from "react-dropzone";
import { Loader2, FileText, Upload, CheckCircle, Zap } from "lucide-react";

const STATUS_COLORS: Record<string, string> = {
  uploaded: "bg-slate-50 border-slate-200 text-slate-700",
  parsing: "bg-blue-50 border-blue-100 text-blue-700",
  chunking: "bg-amber-50 border-amber-100 text-amber-700",
  review: "bg-emerald-50 border-emerald-100 text-emerald-700",
  indexed: "bg-green-50 border-green-100 text-green-700",
  failed: "bg-rose-50 border-rose-100 text-rose-700",
};

export default function DocumentsPage() {
  const { workspaceId } = useParams<{ workspaceId: string }>();
  const qc = useQueryClient();
  const { data } = useQuery<Document[]>({ queryKey: ["documents", workspaceId], queryFn: () => get(`/api/workspaces/${workspaceId}/documents`) });
  const [dragActive, setDragActive] = useState(false);

  const upload = useMutation({
    mutationFn: async (file: File) => {
      const formData = new FormData();
      formData.append("file", file);
      return postForm<Document>(`/api/workspaces/${workspaceId}/documents`, formData);
    },
    onSuccess: async (doc: Document) => {
      qc.invalidateQueries({ queryKey: ["documents", workspaceId] });
      // Auto-trigger parse
      try {
        await post(`/api/workspaces/${workspaceId}/documents/${doc.id}/parse`, {});
        qc.invalidateQueries({ queryKey: ["documents", workspaceId] });
      } catch (e) {
        console.error("Auto-parse failed", e);
      }
    },
  });

  const parse = useMutation({
    mutationFn: (id: string) => post(`/api/workspaces/${workspaceId}/documents/${id}/parse`, {}),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["documents", workspaceId] }),
  });

  const { getRootProps, getInputProps, isDragActive } = useDropzone({ onDrop: (files) => files.forEach(f => upload.mutate(f)) });

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h1 className="text-2xl font-bold text-slate-900">Documents</h1>
        <Button onClick={() => qc.invalidateQueries({ queryKey: ["documents", workspaceId] })} variant="outline" size="sm">
          <Loader2 className="w-3 h-3 mr-2" /> Refresh
        </Button>
      </div>

      <div {...getRootProps()} className="border-2 border-dashed rounded-xl p-8 text-center cursor-pointer transition-colors hover:bg-slate-50">
        <input {...getInputProps()} />
        <div className="flex flex-col items-center gap-2">
          <Upload className="w-8 h-8 text-slate-400" />
          {isDragActive ? "Drop PDF here…" : "Drag & drop PDFs, or click to select"}
          <p className="text-xs text-slate-400">PDFs are parsed and chunked automatically via Colab.</p>
        </div>
      </div>

      <div className="grid gap-4">
        {data?.map(d => (
          <Card key={d.id} className="border-slate-200 shadow-sm animate-fade-in">
            <CardHeader className="flex flex-row items-center justify-between p-4">
              <div className="flex items-center gap-3">
                <FileText className="w-5 h-5 text-slate-500" />
                <div>
                  <div className="font-medium text-slate-900">{d.fileName}</div>
                  <div className="text-xs text-slate-500">{d.id}</div>
                </div>
              </div>
              <Badge className={`px-2.5 py-1 text-xs ${STATUS_COLORS[d.status]}`}>{d.status}</Badge>
            </CardHeader>
            <CardContent className="p-4 space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-sm text-slate-500">Parsed text:</span>
                <span className="text-sm font-mono text-slate-700">{d.parsedText ? `${d.parsedText.length} chars` : "—"}</span>
              </div>
              <div className="flex gap-2">
                {d.status === "uploaded" && (
                  <Button size="sm" onClick={() => parse.mutate(d.id)} className="bg-slate-900 hover:bg-slate-800 text-white px-3 py-1.5 text-xs shadow-sm">
                    <Zap className="w-3 h-3 mr-1" /> Parse & Chunk
                  </Button>
                )}
                {d.status === "parsing" && (
                  <Button variant="outline" size="sm" disabled className="px-3 py-1.5 text-xs">
                    <Loader2 className="w-3 h-3 mr-2 animate-spin" /> Parsing…
                  </Button>
                )}
                {d.status === "chunking" && (
                  <Button variant="outline" size="sm" disabled className="px-3 py-1.5 text-xs">
                    <Zap className="w-3 h-3 mr-2" /> Chunking…
                  </Button>
                )}
                {(d.status === "review" || d.status === "indexed") && (
                  <Button size="sm" asChild className="bg-emerald-600 hover:bg-emerald-700 text-white px-3 py-1.5 text-xs shadow-sm">
                    <a href={`/w/${workspaceId}/documents/${d.id}/chunks`}>
                      <CheckCircle className="w-3 h-3 mr-1" /> Review Chunks
                    </a>
                  </Button>
                )}
              </div>
              {d.status === "failed" && (
                <p className="text-xs text-rose-600">Parsing failed. Try again.</p>
              )}
            </CardContent>
          </Card>
        ))}
      </div>
    </div>
  );
}
