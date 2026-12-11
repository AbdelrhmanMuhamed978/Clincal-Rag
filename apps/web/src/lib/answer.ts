import type {
  AbbreviationItem,
  AnswerRationale,
  ConflictItem,
  ConflictSource,
  EmpiricItem,
  MedicationPlan,
  StructuredAnswer,
} from "./types";

function text(value: unknown, fallback = ""): string {
  if (typeof value === "string") return value;
  if (value == null) return fallback;
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  return fallback;
}

function records(value: unknown): Record<string, unknown>[] {
  if (!Array.isArray(value)) return [];
  return value.filter(
    (item): item is Record<string, unknown> => Boolean(item) && typeof item === "object",
  );
}

function stringList(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  return value.map((item) => text(item)).filter(Boolean);
}

function normalizeRationale(value: unknown): AnswerRationale[] {
  if (!Array.isArray(value)) return [];
  const out: AnswerRationale[] = [];
  for (const item of value) {
    if (typeof item === "string") {
      if (item.trim()) out.push({ text: item, citations: [] });
      continue;
    }
    if (!item || typeof item !== "object") continue;
    const record = item as Record<string, unknown>;
    const body = text(record.text);
    if (!body) continue;
    out.push({ text: body, citations: stringList(record.citations) });
  }
  return out;
}

function normalizeMedications(value: unknown): MedicationPlan[] {
  return records(value).flatMap((record) => {
    const drug = text(record.drug);
    if (!drug) return [];
    const optional = (key: string) => text(record[key]) || null;
    return [
      {
        drug,
        dose: optional("dose"),
        route: optional("route"),
        frequency: optional("frequency"),
        duration: optional("duration"),
        population: optional("population"),
        monitoring: optional("monitoring"),
        citations: stringList(record.citations),
      },
    ];
  });
}

function normalizeEmpiric(value: unknown): EmpiricItem[] {
  return records(value).flatMap((record) => {
    const body = text(record.text);
    if (!body) return [];
    return [
      {
        text: body,
        citations: stringList(record.citations),
        label: text(record.label) || "guideline",
        evidenceType: record.evidenceType === "local_policy" ? "local_policy" : "guideline",
        sourceNote: text(record.sourceNote) || null,
        condition: text(record.condition) || null,
        sourceTitle: text(record.sourceTitle) || null,
        section: text(record.section) || null,
        page:
          typeof record.page === "number" || typeof record.page === "string"
            ? record.page
            : null,
        problem: text(record.problem) || null,
      },
    ];
  });
}

function normalizeConflictSource(value: unknown, fallback: ConflictSource): ConflictSource {
  if (!value || typeof value !== "object") return fallback;
  const record = value as Record<string, unknown>;
  return {
    recommendation: text(record.recommendation) || fallback.recommendation,
    citation: text(record.citation) || null,
    label: text(record.label) || null,
    documentType: record.documentType === "local_policy" ? "local_policy" : "guideline",
  };
}

function normalizeConflicts(value: unknown): ConflictItem[] {
  return records(value).flatMap((record) => {
    const supports = normalizeConflictSource(record.supports, {
      recommendation: "",
      documentType: "guideline",
    });
    const opposes = normalizeConflictSource(record.opposes, {
      recommendation: "",
      documentType: "guideline",
    });
    if (!supports.recommendation || !opposes.recommendation) return [];
    return [
      {
        problem: text(record.problem),
        topic: text(record.topic),
        kind: text(record.kind) || "polarity",
        supports,
        opposes,
      },
    ];
  });
}

function normalizeAbbreviations(value: unknown): AbbreviationItem[] {
  return records(value).flatMap((record) => {
    const abbr = text(record.abbr);
    const expansion = text(record.expansion);
    if (!abbr || !expansion) return [];
    return [
      {
        abbr,
        expansion,
        documentId: text(record.documentId) || null,
        documentLabel: text(record.documentLabel) || null,
        chunkId: text(record.chunkId) || null,
        page:
          typeof record.page === "number" || typeof record.page === "string"
            ? record.page
            : null,
        section: text(record.section) || null,
        method: text(record.method) || undefined,
        ambiguous: Boolean(record.ambiguous),
        alternatives: stringList(record.alternatives),
      },
    ];
  });
}

/**
 * Coerce a persisted or streamed answer into the shape the UI renders.
 * Older runs and partially-built answers may omit fields or carry nulls;
 * rendering must never depend on that.
 */
export function normalizeAnswer(raw: unknown): StructuredAnswer | null {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
  const source = raw as Record<string, unknown>;
  const meta =
    source.meta && typeof source.meta === "object" && !Array.isArray(source.meta)
      ? (source.meta as Record<string, unknown>)
      : {};
  return {
    bottomLine: text(source.bottomLine),
    patientApplication: text(source.patientApplication),
    rationale: normalizeRationale(source.rationale),
    uncertainty: stringList(source.uncertainty),
    missingData: stringList(source.missingData),
    nextSteps: stringList(source.nextSteps),
    citations: stringList(source.citations),
    medications: normalizeMedications(source.medications),
    empiricTherapy: normalizeEmpiric(source.empiricTherapy),
    conflicts: normalizeConflicts(source.conflicts),
    abbreviations: normalizeAbbreviations(source.abbreviations),
    source: text(source.source) || "deterministic",
    mode: text(source.mode) || null,
    meta,
  };
}
