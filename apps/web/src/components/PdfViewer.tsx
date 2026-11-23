import { useEffect, useRef, useState } from "react";
import * as pdfjsLib from "pdfjs-dist";
import workerSrc from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import type { PDFDocumentProxy, RenderTask } from "pdfjs-dist";
import { get } from "@/lib/api";
import type { ChunkHighlight, PdfFileData } from "@/lib/types";
import { ErrorText, Spinner } from "@/components/ui/feedback";

pdfjsLib.GlobalWorkerOptions.workerSrc = workerSrc;

interface PdfViewerProps {
  workspaceId: string;
  documentId: string;
  page: number;
  highlight?: ChunkHighlight | null;
}

export function PdfViewer({ workspaceId, documentId, page, highlight }: PdfViewerProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const [pdf, setPdf] = useState<PDFDocumentProxy | null>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError("");
    (async () => {
      try {
        const file = await get<PdfFileData>(
          `/workspaces/${workspaceId}/documents/${documentId}/file-data`,
        );
        if (cancelled) return;
        const binary = window.atob(file.data);
        const bytes = new Uint8Array(binary.length);
        for (let index = 0; index < binary.length; index += 1) {
          bytes[index] = binary.charCodeAt(index);
        }
        const loaded = await pdfjsLib.getDocument({ data: bytes }).promise;
        if (cancelled) {
          await loaded.cleanup();
          return;
        }
        setPdf(loaded);
      } catch (exc) {
        if (!cancelled) {
          setError(exc instanceof Error ? exc.message : "Could not load the PDF");
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [workspaceId, documentId]);

  useEffect(() => {
    return () => {
      if (pdf) void pdf.cleanup();
    };
  }, [pdf]);

  useEffect(() => {
    if (!pdf) return;
    let cancelled = false;
    let renderTask: RenderTask | null = null;
    (async () => {
      try {
        const pdfPage = await pdf.getPage(page);
        if (cancelled) return;
        const base = pdfPage.getViewport({ scale: 1 });
        const available = containerRef.current?.clientWidth ?? base.width;
        const scale = Math.max(0.4, Math.min(2.5, available / base.width));
        const viewport = pdfPage.getViewport({ scale });
        const canvas = canvasRef.current;
        if (!canvas) return;
        const ratio = window.devicePixelRatio || 1;
        canvas.width = Math.floor(viewport.width * ratio);
        canvas.height = Math.floor(viewport.height * ratio);
        canvas.style.width = `${viewport.width}px`;
        canvas.style.height = `${viewport.height}px`;
        const context = canvas.getContext("2d");
        if (!context) return;
        renderTask = pdfPage.render({
          canvas,
          canvasContext: context,
          viewport,
          transform: ratio === 1 ? undefined : [ratio, 0, 0, ratio, 0, 0],
        });
        await renderTask.promise;
        if (!cancelled) {
          setSize({ width: viewport.width, height: viewport.height });
        }
      } catch (exc) {
        if (
          !cancelled &&
          !(exc instanceof Error && exc.name === "RenderingCancelledException")
        ) {
          setError(exc instanceof Error ? exc.message : "Could not render the PDF page");
        }
      }
    })();
    return () => {
      cancelled = true;
      renderTask?.cancel();
    };
  }, [pdf, page]);

  if (loading && !pdf) {
    return (
      <div className="flex min-h-80 items-center justify-center gap-2 text-sm text-slate-500">
        <Spinner /> Loading PDF…
      </div>
    );
  }
  if (error) return <ErrorText>{error}</ErrorText>;

  return (
    <div ref={containerRef} className="w-full">
      <div
        className="relative mx-auto inline-block max-w-full"
        style={{ width: size.width || undefined, height: size.height || undefined }}
      >
        <canvas ref={canvasRef} className="block max-w-full rounded-md border border-slate-200" />
        {highlight &&
          highlight.page === page &&
          highlight.rects.map((rect, index) => (
            <div
              key={`${index}-${rect.x0}-${rect.y0}`}
              className="pointer-events-none absolute rounded-[2px] bg-amber-300/45 ring-1 ring-amber-500/70"
              style={{
                left: `${rect.x0 * size.width}px`,
                top: `${rect.y0 * size.height}px`,
                width: `${Math.max(2, (rect.x1 - rect.x0) * size.width)}px`,
                height: `${Math.max(2, (rect.y1 - rect.y0) * size.height)}px`,
              }}
            />
          ))}
      </div>
    </div>
  );
}
