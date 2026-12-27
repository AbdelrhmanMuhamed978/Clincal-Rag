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
  const [viewport, setViewport] = useState<{
    width: number;
    height: number;
    convertToViewportPoint: (x: number, y: number) => number[];
  } | null>(null);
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
        const nextViewport = pdfPage.getViewport({ scale });
        const canvas = canvasRef.current;
        if (!canvas) return;
        const ratio = window.devicePixelRatio || 1;
        canvas.width = Math.floor(nextViewport.width * ratio);
        canvas.height = Math.floor(nextViewport.height * ratio);
        canvas.style.width = `${nextViewport.width}px`;
        canvas.style.height = `${nextViewport.height}px`;
        const context = canvas.getContext("2d");
        if (!context) return;
        renderTask = pdfPage.render({
          canvas,
          canvasContext: context,
          viewport: nextViewport,
          transform: ratio === 1 ? undefined : [ratio, 0, 0, ratio, 0, 0],
        });
        await renderTask.promise;
        if (!cancelled) {
          setViewport({
            width: nextViewport.width,
            height: nextViewport.height,
            convertToViewportPoint: (x: number, y: number) =>
              nextViewport.convertToViewportPoint(x, y),
          });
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

  const highlightRects =
    highlight && highlight.page === page && viewport
      ? highlight.rects
          .map((rect) => {
            // PDF.js native viewport transform handles CropBox offset, page
            // rotation, zoom and userUnit; overlay CSS pixels = viewport points.
            const [x0, y0] = viewport.convertToViewportPoint(rect.x0, rect.y0);
            const [x1, y1] = viewport.convertToViewportPoint(rect.x1, rect.y1);
            return {
              left: Math.min(x0, x1),
              top: Math.min(y0, y1),
              width: Math.max(2, Math.abs(x1 - x0)),
              height: Math.max(2, Math.abs(y1 - y0)),
            };
          })
          .sort((a, b) => a.top - b.top || a.left - b.left)
      : [];

  useEffect(() => {
    if (!highlightRects.length) return;
    const frame = window.requestAnimationFrame(() => {
      const scroller = containerRef.current?.closest("[data-pdf-scroll]") as HTMLElement | null;
      const canvas = canvasRef.current;
      if (!scroller || !canvas) return;
      const scrollerRect = scroller.getBoundingClientRect();
      const canvasRect = canvas.getBoundingClientRect();
      const canvasTop =
        canvasRect.top - scrollerRect.top + scroller.scrollTop;
      const top = canvasTop + Math.min(...highlightRects.map((r) => r.top));
      const bottom = canvasTop + Math.max(...highlightRects.map((r) => r.top + r.height));
      const target =
        top - scroller.clientHeight / 2 + (bottom - top) / 2;
      scroller.scrollTo({
        top: Math.max(0, Math.min(target, scroller.scrollHeight - scroller.clientHeight)),
        behavior: "smooth",
      });
    });
    return () => window.cancelAnimationFrame(frame);
  }, [highlightRects, page, viewport]);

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
        style={{ width: viewport?.width || undefined, height: viewport?.height || undefined }}
      >
        <canvas ref={canvasRef} className="block max-w-full rounded-md border border-slate-200" />
        {highlightRects.map((rect, index) => (
          <div
            key={`${index}-${Math.round(rect.left)}-${Math.round(rect.top)}`}
            data-highlight-rect="true"
            className="pointer-events-none absolute rounded-[2px] bg-amber-300/45 ring-1 ring-amber-500/70"
            style={{
              left: `${rect.left}px`,
              top: `${rect.top}px`,
              width: `${rect.width}px`,
              height: `${rect.height}px`,
            }}
          />
        ))}
      </div>
    </div>
  );
}
