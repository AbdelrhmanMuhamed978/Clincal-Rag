/** Parse citation bracket contents such as "C2", "C1, C3" or "C1–C4". */
export function parseCitationIds(inner: string): string[] {
  const pieces = inner
    .split(",")
    .map((piece) => piece.trim())
    .filter(Boolean);
  const ids: string[] = [];
  for (const piece of pieces) {
    const range = /^C(\d+)\s*[–—-]\s*C?(\d+)$/.exec(piece);
    if (range) {
      const start = Number(range[1]);
      const end = Number(range[2]);
      if (end < start || end - start > 19) return [];
      for (let value = start; value <= end; value += 1) ids.push(`C${value}`);
      continue;
    }
    const single = /^C(\d+)$/.exec(piece);
    if (!single) return [];
    ids.push(`C${single[1]}`);
  }
  return ids;
}

export function splitCitationText(text: string): Array<{ text: string } | { ids: string[] }> {
  return text
    .split(/(\[[^\]]+\])/g)
    .map((part) => {
      const bracketed = /^\[(.+)\]$/.exec(part);
      const ids = bracketed ? parseCitationIds(bracketed[1]) : [];
      return ids.length ? { ids } : { text: part };
    });
}