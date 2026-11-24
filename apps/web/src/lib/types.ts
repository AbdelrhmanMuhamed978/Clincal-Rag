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
  localId?: string;
  citationId?: string;
  chunkId?: string;
  documentId?: string;
  workspaceId?: string;
  label: string;
  section: string;
  page: string;
  strength: string;
  draft: boolean;
  score?: number;
  sourceStatus?: string;
  indexStatus?: string;
  table?: boolean;
  bbox?: number[];
  excerpt?: string;
  diagnostic?: boolean;
}

export interface Facet {
  name: string;
  query: string;
  required: boolean;
  sourceCount?: number;
  covered?: boolean;
}

export interface PatientSnapshot {
  label: string;
  age: { value?: number | null; unit?: string; band?: string | null };
  sexAtBirth?: string | null;
  genderIdentity?: string | null;
  pregnant?: boolean | null;
  postpartum?: boolean | null;
  weightKg?: number | null;
  vitals: Record<string, string | number | null>;
  labs: Record<string, unknown>;
  medications: Array<{
    name: string;
    dose?: string | null;
    route?: string | null;
    frequency?: string | null;
    indication?: string | null;
    confidence?: string;
  }>;
  conditions: string[];
  symptoms: string[];
  redFlags: string[];
  availableResources: string[];
  careContext?: string | null;
  missing: string[];
  confidence?: number;
}

export interface CaseSnapshot {
  patients: PatientSnapshot[];
  summary: string;
  missing: string[];
  warnings: string[];
  source: string;
  meta?: Record<string, unknown>;
}

export interface AnswerRationale {
  text: string;
  citations: string[];
}

export interface StructuredAnswer {
  bottomLine: string;
  patientApplication: string;
  rationale: AnswerRationale[];
  uncertainty: string[];
  missingData: string[];
  nextSteps: string[];
  citations: string[];
  medications?: MedicationPlan[];
  empiricTherapy?: EmpiricItem[];
  source: string;
  meta?: Record<string, unknown>;
}

export interface MedicationPlan {
  drug: string;
  dose?: string | null;
  route?: string | null;
  frequency?: string | null;
  duration?: string | null;
  population?: string | null;
  monitoring?: string | null;
  citations: string[];
}

export interface EmpiricItem {
  text: string;
  citations: string[];
  label: string;
}

export interface LabInterpretation {
  test: string;
  label: string;
  value: number;
  unit: string;
  referenceLow?: number | null;
  referenceHigh?: number | null;
  flag: string;
  critical: boolean;
  interpretation: string;
  drugLinks: string[];
}

export interface ModelProfile {
  id: string;
  name: string;
  provider: string;
  contextWindow: number;
  maxOutput: number;
  reasoningEfforts: string[];
  supportsTools: boolean;
  supportsStreaming: boolean;
  inputCostPerM: number;
  outputCostPerM: number;
  latencyClass: string;
  enabled: boolean;
}

export interface SpeedProfile {
  id: string;
  name: string;
  description: string;
  maxQueriesPerProblem: number;
  maxTotalQueries: number;
  vectorCandidates: number;
  candidateLimit: number;
  topK: number;
  maxChunks: number;
  reasoningEffort: string;
}

export interface ModelCatalog {
  models: ModelProfile[];
  speeds: SpeedProfile[];
  defaultModel: string;
  externalConfigured: boolean;
}

export interface UsageSummary {
  llmCalls?: number;
  promptTokens?: number;
  completionTokens?: number;
  reasoningTokens?: number;
  cachedTokens?: number;
  totalTokens?: number;
  estimatedCost?: number;
}

export interface Conversation {
  id: string;
  workspaceId: string;
  title: string;
  model?: string | null;
  speedMode?: string;
  reasoningEffort?: string | null;
  summary?: string;
  tokenCount?: number;
  messageCount?: number;
  createdAt?: string;
  updatedAt?: string;
}

export interface ToolCall {
  tool: string;
  args?: Record<string, unknown>;
  status: string;
  summary?: string;
  result?: Record<string, unknown>;
}

export interface AssistantMessage {
  id: string;
  conversationId: string;
  role: "user" | "assistant";
  content: string;
  citations: Citation[];
  answer?: StructuredAnswer | null;
  toolCalls: ToolCall[];
  usage: UsageSummary;
  meta?: Record<string, unknown>;
  createdAt?: string;
}

export interface Proposal {
  id: string;
  type: string;
  status: string;
  summary: string;
  payload: Record<string, unknown>;
  result?: Record<string, unknown> | null;
  conversationId?: string | null;
  createdAt?: string;
  resolvedAt?: string | null;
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
  localId?: string;
  citationId?: string;
  chunkId?: string;
  documentId?: string;
  workspaceId?: string;
  label: string;
  section: string;
  page: string;
  strength: string;
  draft: boolean;
  excerpt?: string;
  score?: number | null;
  sourceStatus?: string;
  indexStatus?: string;
  table?: boolean;
  bbox?: number[];
  diagnostic?: boolean;
}

export interface Problem {
  title: string;
  queries?: string[];
  facets?: Facet[];
  missingFacets?: string[];
  diagnostic?: boolean;
  status: string;
  notCoveredReason?: string | null;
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
  answer?: StructuredAnswer | null;
  citations?: Citation[];
  caseSnapshot?: CaseSnapshot | null;
  labInterpretation?: LabInterpretation[];
  evidenceSummary?: Record<string, unknown>;
  usage?: UsageSummary;
  speedMode?: string;
  reasoningEffort?: string | null;
  modelProfile?: ModelProfile | null;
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
