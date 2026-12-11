import { Link } from "react-router-dom";
import type { AbbreviationItem } from "@/lib/types";

export function AbbreviationCard({
  entries,
  workspaceId,
}: {
  entries?: AbbreviationItem[] | null;
  workspaceId?: string;
}) {
  const safeEntries = (entries || []).filter(
    (entry): entry is AbbreviationItem =>
      Boolean(entry) &&
      typeof entry === "object" &&
      typeof entry.abbr === "string" &&
      entry.abbr.length > 0 &&
      typeof entry.expansion === "string" &&
      entry.expansion.length > 0,
  );
  if (safeEntries.length === 0) return null;
  const grouped = new Map<string, AbbreviationItem[]>();
  for (const entry of safeEntries) {
    const key = entry.abbr.toUpperCase();
    grouped.set(key, [...(grouped.get(key) || []), entry]);
  }
  return (
    <section className="rounded-lg border border-sky-200 bg-sky-50 p-3">
      <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-sky-800">
        Abbreviations (from loaded guidelines)
      </h3>
      <ul className="space-y-1 text-xs text-sky-950">
        {[...grouped.entries()].map(([abbr, definitions]) => (
          <li key={abbr}>
            <span className="font-semibold">{abbr}</span>
            {" — "}
            {definitions.map((entry, index) => (
              <span key={`${entry.expansion}-${index}`}>
                {index > 0 ? " / " : ""}
                {entry.documentId && workspaceId ? (
                  <Link
                    className="underline decoration-sky-400 underline-offset-2"
                    to={
                      entry.chunkId
                        ? `/w/${workspaceId}/documents/${entry.documentId}/chunks?chunkId=${entry.chunkId}`
                        : `/w/${workspaceId}/documents/${entry.documentId}/view?page=${entry.page || 1}`
                    }
                  >
                    {entry.expansion}
                  </Link>
                ) : (
                  entry.expansion
                )}
                {entry.documentLabel ? (
                  <span className="text-sky-700"> ({entry.documentLabel})</span>
                ) : null}
              </span>
            ))}
            {definitions.some((entry) => entry.ambiguous) ? (
              <span className="ml-1 rounded bg-amber-100 px-1 py-0.5 text-[10px] font-medium uppercase text-amber-800">
                ambiguous
              </span>
            ) : null}
          </li>
        ))}
      </ul>
      <p className="mt-2 text-[10px] text-sky-700">
        Definitions are extracted from the loaded guideline pages. Ambiguity is shown rather than resolved.
      </p>
    </section>
  );
}
