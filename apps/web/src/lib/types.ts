export type Role = "owner" | "editor" | "viewer";
export type GuidelineStatus = "final" | "draft";
export type ProviderName = "colab" | "external";

export interface User {
  id: string;
  email: string;
  displayName?: string | null;
  emailVerified: boolean;
  createdAt?: string;
}

export interface AuthResponse {
  user: User;
  accessToken: string;
  tokenType: string;
  expiresIn: number;
}

export interface Workspace {
  id: string;
  name: string;
  ownerId: string;
  role?: Role;
  createdAt?: string;
}

export interface Member {
  userId: string;
  email?: string | null;
  displayName?: string | null;
  role: Role;
  joinedAt?: string | null;
}

export interface ChunkStats {
  total: number;
  pending: number;
  accepted: number;
  rejected: number;
  deleted: number;
  indexed: number;
  acceptedIndexed: number;
  acceptedNotIndexed: number;
  failed: number;
}

export interface ChunkingPlan {
  strategy: "page_bounded" | "section_aware" | "table_aware";
  maxTokens: number;
  minTokens: number;
  overlapTokens: number;
  preserveTables: boolean;
  excludePages: number[];
  detectHeadings: boolean;
  notes: string;
}

export interface DocumentProfile {
  documentId: string;
  metadata: {
    title?: string;
    author?: string;
    subject?: string;
    pageCount?: number;
    textPageCount?: number;
    emptyPages?: number[];
    layout?: string;
    hasTables?: boolean;
    tocEntries?: number;
    toc?: Array<{ level: number; title: string; page: number }>;
    suggested?: { title?: string; society?: string; year?: number };
  };
  samplePages: number[];
  plan: ChunkingPlan;
  planSource: string;
  model?: string | null;
  confidence?: number | null;
  risks: string[];
  llmMeta: Record<string, unknown>;
  createdAt?: string;
}

export interface ChunkQAIssue {
  type: string;
  chunkIds: string[];
  suggestion: string;
  reason: string;
}

export interface ChunkQA {
  summary: Record<string, number | string>;
  issues: ChunkQAIssue[];
  model?: string | null;
  confidence?: number | null;
  source?: string | null;
  generatedAt?: string;
}

export interface DocumentItem {
  id: string;
  workspaceId: string;
  fileName: string;
  mimeType?: string;
  size?: number;
  status: string;
  pageCount?: number | null;
  society?: string;
  year?: number | null;
  guidelineStatus: GuidelineStatus;
  activeJob?: Job | null;
  chunkStats?: ChunkStats | null;
  hasPlan?: boolean;
  planSource?: string | null;
  createdAt?: string;
  updatedAt?: string;
}

export interface DocumentPage {
  id: string;
  page: number;
  text: string;
}

export interface Chunk {
  id: string;
  workspaceId: string;
  documentId: string;
  page: number;
  section?: string | null;
  text: string;
  chunkIndex: number;
  status: string;
  strength?: string;
  population?: string;
  society?: string;
  year?: number | null;
  guidelineStatus: GuidelineStatus;
  indexStatus: string;
  metadata?: Record<string, unknown> | null;
  createdAt?: string;
  reviewedAt?: string;
}

export interface ConfigVersion {
  id: string;
  workspaceId: string;
  version: number;
  status: string;
  config: Record<string, unknown>;
  createdAt?: string;
  publishedAt?: string;
}

export interface Rule {
  id: string;
  workspaceId: string;
  ruleId: string;
  title: string;
  drugClasses: string[];
  appliesWhen: Record<string, unknown>;
  level?: string;
  message?: string;
  caveat?: string;
  sources: Array<Record<string, unknown>>;
  linkTerms?: string;
  caseLevel: boolean;
  reviewedAt?: string;
  createdAt?: string;
}

export interface TestCase {
  id: string;
  workspaceId: string;
  name: string;
  inputText: string;
  expected?: Record<string, unknown> | null;
  lastRun?: Record<string, unknown> | null;
  lastRunAt?: string | null;
  createdAt?: string;
}

export interface TestRunRef {
  testId: string;
  runId: string;
  jobId: string;
}

export interface InferenceSettings {
  provider: ProviderName;
  model?: string | null;
  availableProviders: ProviderName[];
  externalConfigured: boolean;
  colabConfigured: boolean;
  externalModels: string[];
}

export interface ProviderHealth {
  configured: boolean;
  ok: boolean;
  model?: string | null;
  detail?: string | null;
}

export interface InferenceHealth {
  colab: ProviderHealth;
  external: ProviderHealth;
}

export interface Job {
  id: string;
  workspaceId: string;
  type: string;
  status: string;
  progress: number;
  message?: string | null;
  error?: string | null;
  runId?: string | null;
  documentId?: string | null;
  createdAt?: string;
  updatedAt?: string;
}

export interface HighlightRect {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface ChunkHighlight {
  page: number;
  width: number;
  height: number;
  rects: HighlightRect[];
}

export interface PdfFileData {
  fileName: string;
  contentType: string;
  data: string;
}

export interface Citation {
  id: string;
  label: string;
  section: string;
  page: string;
  strength: string;
  draft: boolean;
  score?: number;
}

export interface PatientNote {
  id: string;
  title: string;
  level: string;
  reasons: string[];
}

export interface AnswerItem {
  recommendation: string;
  quote: string;
  citation?: Citation;
  issues?: string[];
  patient_notes?: PatientNote[];
  repaired?: string;
}

export interface Source {
  id: string;
  label: string;
  section: string;
  page: string;
  strength: string;
  draft: boolean;
  excerpt?: string;
  score?: number | null;
}

export interface Problem {
  title: string;
  queries?: string[];
  status: string;
  detail?: string;
  items: AnswerItem[];
  unverified: AnswerItem[];
  sources: Source[];
}

export interface AnalyzeResult {
  version: string;
  provider: string;
  model?: string | null;
  runId?: string;
  configVersion?: number;
  problems: Problem[];
  not_covered: string[];
  warnings: string[];
  disclaimer: string;
  summary?: string;
  summary_citations?: string[];
  summary_source?: string;
  summary_meta?: Record<string, unknown>;
  facts?: {
    summary?: string;
    values?: Record<string, unknown>;
    derived?: Record<string, unknown>;
    flags?: Array<{ id: string; label: string; value: string; note?: string }>;
    med_flags?: Array<Record<string, unknown>>;
    case_flags?: Array<Record<string, unknown>>;
    meds?: Array<Record<string, unknown>>;
    assumptions?: string[];
  } | null;
  timings?: Record<string, unknown>;
  plan_source?: string;
  chat?: string;
}

export interface Run {
  id: string;
  workspaceId: string;
  userId: string;
  inputHash: string;
  configVersion?: number | null;
  provider: string;
  model?: string | null;
  status: string;
  stage?: string | null;
  progress: number;
  result?: AnalyzeResult | null;
  error?: string | null;
  timings?: Record<string, unknown> | null;
  includeDraft: boolean;
  createdAt?: string;
  updatedAt?: string;
}

export interface PageResult<T> {
  items: T[];
  total: number;
  limit: number;
  offset: number;
}
