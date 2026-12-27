import { useEffect, useMemo, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import {
  ArrowLeft,
  ChevronLeft,
  ChevronRight,
  Eye,
  Layers,
  Merge,
} from "lucide-react";
import { get } from "@/lib/api";
import type { Chunk, ChunkHighlight, DocumentItem, DocumentPage, PageResult } from "@/lib/types";
import { PageHeader } from "@/components/PageHeader";
import { ChunkActions } from "@/components/ChunkActions";
import { PdfViewer } from "@/components/PdfViewer";
import { Button } from "@/components/ui/button";
import { Badge, StatusBadge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Spinner } from "@/components/ui/feedback";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";
import { useChunkActions } from "@/lib/useChunkActions";
import { cn } from "@/lib/utils";

function isTableChunk(chunk: Chunk): boolean {
  return Boolean((chunk.metadata as Record<string, unknown> | null)?.table);
}

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function highlightedText(text: string, excerpt?: string) {
  if (!excerpt || !text) return text;
  const words = excerpt.trim().split(/\s+/).slice(0, 50);
  if (words.length === 0) return text;
  try {
    const pattern = words.map(escapeRegExp).join("\\s+");
    const match = new RegExp(pattern, "i").exec(text);
    if (!match || match.index === undefined) return text;
    return (
      <>
        {text.slice(0, match.index)}
        <mark className="rounded bg-amber-200 px-0.5 text-slate-900">{match[0]}</mark>
        {text.slice(match.index + match[0].length)}
      </>
    );
  } catch {
    return text;
  }
}

export function DocumentViewerPage() {
  const { workspaceId, documentId } = useParams<{
    workspaceId: string;
    documentId: string;
  }>();
  const [searchParams, setSearchParams] = useSearchParams();
  const [panel, setPanel] = useState("parsed");
  const [pageJump, setPageJump] = useState("1");
  const [selectedChunkIds, setSelectedChunkIds] = useState<string[]>([]);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editText, setEditText] = useState("");
  const chunkActions = useChunkActions(workspaceId, documentId, () => {
    setSelectedChunkIds([]);
    setEditingId(null);
  });

  const documentQuery = useQuery<DocumentItem>({
    queryKey: ["document", workspaceId, documentId],
    queryFn: () => get<DocumentItem>(`/workspaces/${workspaceId}/documents/${documentId}`),
    enabled: Boolean(workspaceId && documentId),
  });
  const document = documentQuery.data;
  const pageCount = Math.max(document?.pageCount ?? 0, 1);
  const requested = Number.parseInt(searchParams.get("page") || "1", 10);
  const page = Math.min(Math.max(Number.isFinite(requested) ? requested : 1, 1), pageCount);
  const selectedChunkId = searchParams.get("chunk");
  const busy =
    Boolean(
      document?.activeJob &&
        (document.activeJob.status === "queued" ||
          document.activeJob.status === "running"),
    ) || ["parsing", "chunking", "indexing"].includes(document?.status || "");

  useEffect(() => {
    setPageJump(String(page));
  }, [page]);

  const pageQuery = useQuery<DocumentPage>({
    queryKey: ["page", workspaceId, documentId, page],
    queryFn: () =>
      get<DocumentPage>(
        `/workspaces/${workspaceId}/documents/${documentId}/pages/${page}`,
      ),
    enabled: Boolean(workspaceId && documentId),
  });

  const chunksQuery = useQuery<PageResult<Chunk>>({
    queryKey: ["page-chunks", workspaceId, documentId, page],
    queryFn: () =>
      get<PageResult<Chunk>>(
        `/workspaces/${workspaceId}/chunks?documentId=${documentId}&page=${page}&limit=100`,
      ),
    enabled: Boolean(workspaceId && documentId),
  });

  const highlightQuery = useQuery<ChunkHighlight>({
    queryKey: ["highlight", workspaceId, selectedChunkId],
    queryFn: () =>
      get<ChunkHighlight>(`/workspaces/${workspaceId}/chunks/${selectedChunkId}/highlight`),
    enabled: Boolean(workspaceId && selectedChunkId),
  });

  useEffect(() => {
    const target = highlightQuery.data?.page;
    if (!target || !selectedChunkId) return;
    if (target !== page) {
      const next = new URLSearchParams(searchParams);
      next.set("page", String(target));
      setSearchParams(next, { replace: true });
    }
  }, [highlightQuery.data?.page, selectedChunkId, page, searchParams, setSearchParams]);

  const chunks = chunksQuery.data?.items || [];
  const selectedChunk = useMemo(
    () => chunks.find((chunk) => chunk.id === selectedChunkId),
    [chunks, selectedChunkId],
  );

  function setPage(nextPage: number) {
    const next = new URLSearchParams(searchParams);
    next.set("page", String(Math.min(Math.max(nextPage, 1), pageCount)));
    next.delete("chunk");
    setSearchParams(next);
  }

  function applyPageJump() {
    const value = Number.parseInt(pageJump, 10);
    if (Number.isFinite(value)) setPage(value);
  }

  function selectChunk(chunk: Chunk) {
    const next = new URLSearchParams(searchParams);
    next.set("page", String(chunk.page));
    next.set("chunk", chunk.id);
    setSearchParams(next);
  }

  function clearSelectedChunk() {
    const next = new URLSearchParams(searchParams);
    next.delete("chunk");
    setSearchParams(next);
  }

  function toggleChunk(id: string) {
    setSelectedChunkIds((current) =>
      current.includes(id)
        ? current.filter((value) => value !== id)
        : [...current, id],
    );
  }

  function mergeSelected() {
    if (selectedChunkIds.length < 2) return;
    chunkActions.merge.mutate(selectedChunkIds, {
      onSuccess: clearSelectedChunk,
    });
  }

  return (
    <div>
      <PageHeader
        title={document?.title || document?.profileTitle || document?.fileName || "Source viewer"}
        description={
          (document?.title || document?.profileTitle) &&
          (document?.title || document?.profileTitle) !== document?.fileName
            ? `${document?.fileName || ""} · Read the PDF beside the parsed text and extracted chunks.`
            : "Read the PDF beside the parsed text and the extracted chunks."
        }
        actions={
          <>
            <Button asChild variant="outline" size="sm">
              <Link to={`/w/${workspaceId}/documents`}>
                <ArrowLeft className="h-3.5 w-3.5" /> Documents
              </Link>
            </Button>
            <Button asChild variant="outline" size="sm">
              <Link to={`/w/${workspaceId}/documents/${documentId}/chunks`}>
                <Layers className="h-3.5 w-3.5" /> Review chunks
              </Link>
            </Button>
          </>
        }
      />

      <Card className="mb-4">
        <CardContent className="flex flex-wrap items-center gap-3 p-3">
          <Button
            variant="outline"
            size="sm"
            disabled={page <= 1}
            onClick={() => setPage(page - 1)}
          >
            <ChevronLeft className="h-4 w-4" />
          </Button>
          <input
            className="input w-20"
            type="number"
            min={1}
            max={pageCount}
            value={pageJump}
            onChange={(event) => setPageJump(event.target.value)}
            onBlur={applyPageJump}
            onKeyDown={(event) => {
              if (event.key === "Enter") applyPageJump();
            }}
            aria-label="PDF page"
          />
          <span className="text-xs text-slate-500">of {pageCount}</span>
          <Button
            variant="outline"
            size="sm"
            disabled={page >= pageCount}
            onClick={() => setPage(page + 1)}
          >
            <ChevronRight className="h-4 w-4" />
          </Button>
          <span className="text-xs text-slate-500">
            {chunksQuery.data?.total ?? 0} chunks on this page
          </span>
          {selectedChunk && (
            <Badge tone="neutral" className="ml-auto">
              <Eye className="mr-1 h-3 w-3" /> Selected chunk p.{selectedChunk.page}
            </Badge>
          )}
        </CardContent>
      </Card>

      <div className="grid gap-4 xl:grid-cols-12">
        <Card className="xl:col-span-7">
          <CardHeader>
            <CardTitle className="text-base">PDF page {page}</CardTitle>
          </CardHeader>
          <CardContent data-pdf-scroll="true" className="max-h-[82vh] overflow-auto">
            <PdfViewer
              workspaceId={workspaceId || ""}
              documentId={documentId || ""}
              page={page}
              highlight={highlightQuery.data}
            />
          </CardContent>
        </Card>

        <Card className="xl:col-span-5">
          <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
            <CardTitle className="text-base">Parsed source</CardTitle>
            <Tabs value={panel} onValueChange={setPanel}>
              <TabsList>
                <TabsTrigger value="parsed">Parsed page</TabsTrigger>
                <TabsTrigger value="chunks">
                  Chunks ({chunksQuery.data?.total ?? 0})
                </TabsTrigger>
              </TabsList>
            </Tabs>
          </CardHeader>
          <CardContent>
            {selectedChunk && (
              <div className="mb-3 rounded-lg border border-amber-200 bg-amber-50 p-3">
                <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                  <Badge tone="neutral">
                    Selected chunk p.{selectedChunk.page}
                  </Badge>
                  <span className="text-[11px] text-slate-500">
                    {selectedChunk.status} · {selectedChunk.indexStatus}
                  </span>
                </div>
                <ChunkActions
                  busy={busy}
                  status={selectedChunk.status}
                  onAccept={() =>
                    chunkActions.review.mutate({
                      id: selectedChunk.id,
                      status: "accepted",
                    })
                  }
                  onReject={() =>
                    chunkActions.review.mutate({
                      id: selectedChunk.id,
                      status: "rejected",
                    })
                  }
                  onReset={() =>
                    chunkActions.review.mutate({
                      id: selectedChunk.id,
                      status: "pending",
                    })
                  }
                  onEdit={() => {
                    setEditingId(selectedChunk.id);
                    setEditText(selectedChunk.text);
                  }}
                  onDelete={
                    selectedChunk.status === "deleted"
                      ? undefined
                      : () => {
                          if (
                            window.confirm(
                              "Archive this chunk? It will be excluded from retrieval until restored.",
                            )
                          ) {
                            chunkActions.remove.mutate(selectedChunk.id, {
                              onSuccess: clearSelectedChunk,
                            });
                          }
                        }
                  }
                />
                {editingId === selectedChunk.id && (
                  <div className="mt-2 space-y-2">
                    <Textarea
                      value={editText}
                      onChange={(event) => setEditText(event.target.value)}
                      rows={6}
                      className="font-mono text-xs"
                    />
                    <div className="flex gap-2">
                      <Button
                        size="sm"
                        onClick={() =>
                          chunkActions.saveText.mutate({
                            id: selectedChunk.id,
                            text: editText,
                          })
                        }
                        disabled={
                          !editText.trim() ||
                          busy ||
                          chunkActions.saveText.isPending
                        }
                      >
                        Save text
                      </Button>
                      <Button
                        size="sm"
                        variant="outline"
                        onClick={() => setEditingId(null)}
                      >
                        Cancel
                      </Button>
                    </div>
                  </div>
                )}
              </div>
            )}
            {panel === "parsed" ? (
              pageQuery.isLoading ? (
                <div className="flex items-center gap-2 text-sm text-slate-500">
                  <Spinner /> Loading page…
                </div>
              ) : (
                <pre className="max-h-[72vh] overflow-auto whitespace-pre-wrap rounded-md border border-slate-200 bg-slate-50 p-3 font-mono text-xs leading-relaxed text-slate-700">
                  {highlightedText(pageQuery.data?.text || "", selectedChunk?.text)}
                </pre>
              )
            ) : chunksQuery.isLoading ? (
              <div className="flex items-center gap-2 text-sm text-slate-500">
                <Spinner /> Loading chunks…
              </div>
            ) : chunks.length === 0 ? (
              <p className="text-sm text-slate-500">No chunks on this page.</p>
            ) : (
              <div className="max-h-[72vh] space-y-2 overflow-auto pr-1">
                <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs text-slate-500">
                    {selectedChunkIds.length} selected for merge
                  </span>
                  <Button
                    size="sm"
                    variant="outline"
                    onClick={mergeSelected}
                    disabled={selectedChunkIds.length < 2 || busy}
                  >
                    <Merge className="h-3.5 w-3.5" /> Merge selected
                  </Button>
                </div>
                {chunks.map((chunk) => (
                  <div
                    key={chunk.id}
                    className={cn(
                      "rounded-lg border p-3 transition-colors",
                      selectedChunkId === chunk.id
                        ? "border-amber-400 bg-amber-50"
                        : "border-slate-200 bg-white",
                    )}
                  >
                    <div className="flex items-start gap-2">
                      <input
                        type="checkbox"
                        checked={selectedChunkIds.includes(chunk.id)}
                        onChange={() => toggleChunk(chunk.id)}
                        disabled={busy}
                        aria-label="Select chunk for merge"
                        className="mt-1"
                      />
                      <button
                        onClick={() => selectChunk(chunk)}
                        className="flex-1 text-left"
                      >
                        <div className="mb-2 flex flex-wrap items-center gap-2">
                          <StatusBadge status={chunk.status} />
                          <StatusBadge status={chunk.indexStatus} />
                          {isTableChunk(chunk) && <Badge tone="info">TABLE</Badge>}
                          {chunk.section && (
                            <Badge tone="neutral" className="max-w-48 truncate">
                              {chunk.section}
                            </Badge>
                          )}
                          {(chunk.pageStart != null || chunk.pageEnd != null) && (
                            <span className="text-[11px] text-slate-500">
                              pages {chunk.pageStart ?? chunk.page}–{chunk.pageEnd ?? chunk.page}
                            </span>
                          )}
                        </div>
                        <p className="whitespace-pre-wrap font-mono text-[11px] leading-relaxed text-slate-700">
                          {chunk.text}
                        </p>
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
