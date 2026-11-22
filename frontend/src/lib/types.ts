export type Workspace = { id: string; name: string; ownerId: string; createdAt: string };
export type Document = { id: string; workspaceId: string; fileName: string; storagePath?: string; status: string; pageCount?: number; createdAt: string; updatedAt: string };
export type Chunk = {
  id: string; workspaceId: string; documentId: string; page: number; section?: string;
  text: string; status: string; confidence?: number; metadata?: any; createdAt: string; reviewedAt?: string;
};
export type ConfigVersion = { id: string; workspaceId: string; version: number; status: string; configJson: string; createdAt: string; publishedAt?: string };
export type Rule = {
  id: string; workspaceId: string; ruleId: string; title: string; drugClasses?: string; appliesWhen?: string;
  level?: string; message?: string; caveat?: string; sources?: string; linkTerms?: string; caseLevel: boolean;
  reviewedBy?: string; reviewedAt?: string;
};
export type TestCase = { id: string; workspaceId: string; name: string; inputText: string; expectedJson?: string; lastRunJson?: string; lastRunAt?: string };
export type User = { uid: string; email: string | null };
