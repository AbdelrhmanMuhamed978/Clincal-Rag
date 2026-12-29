import type { HTMLAttributes } from "react";
import { cn } from "@/lib/utils";

type Tone = "neutral" | "success" | "warning" | "danger" | "info" | "draft";

const tones: Record<Tone, string> = {
  neutral: "bg-slate-50 text-slate-600 border-slate-200",
  success: "bg-emerald-50 text-emerald-700 border-emerald-200",
  warning: "bg-amber-50 text-amber-700 border-amber-200",
  danger: "bg-rose-50 text-rose-700 border-rose-200",
  info: "bg-sky-50 text-sky-700 border-sky-200",
  draft: "bg-violet-50 text-violet-700 border-violet-200",
};

export function Badge({
  tone = "neutral",
  className,
  ...props
}: HTMLAttributes<HTMLSpanElement> & { tone?: Tone }) {
  return <span className={cn("badge", tones[tone], className)} {...props} />;
}

const statusTone: Record<string, Tone> = {
  uploaded: "neutral",
  parsing: "info",
  parsed: "info",
  chunking: "warning",
  review: "success",
  indexing: "warning",
  indexed: "success",
  failed: "danger",
  canceled: "neutral",
  pending: "warning",
  accepted: "success",
  rejected: "danger",
  final: "success",
  draft: "draft",
  not_indexed: "neutral",
  queued: "neutral",
  running: "info",
  done: "success",
  ok: "success",
  partial: "warning",
  no_evidence: "danger",
  no_verified_quote: "warning",
  not_found: "neutral",
  unverified: "warning",
  error: "danger",
};

export function StatusBadge({ status, className }: { status: string; className?: string }) {
  return (
    <Badge tone={statusTone[status] ?? "neutral"} className={className}>
      {status.replaceAll("_", " ")}
    </Badge>
  );
}
