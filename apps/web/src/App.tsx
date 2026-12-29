import { Navigate, Route, Routes } from "react-router-dom";
import { AppLayout } from "@/components/AppLayout";
import { ProtectedRoute } from "@/components/ProtectedRoute";
import { LoginPage } from "@/pages/auth/LoginPage";
import { RegisterPage } from "@/pages/auth/RegisterPage";
import { VerifyEmailPage } from "@/pages/auth/VerifyEmailPage";
import { ForgotPasswordPage, ResetPasswordPage } from "@/pages/auth/PasswordPages";
import { WorkspacesPage } from "@/pages/WorkspacesPage";
import { DocumentsPage } from "@/pages/DocumentsPage";
import { ChunksPage } from "@/pages/ChunksPage";
import { DocumentViewerPage } from "@/pages/DocumentViewerPage";
import { DocumentPlanPage } from "@/pages/DocumentPlanPage";
import { AskPage } from "@/pages/AskPage";
import { AssistantPage } from "@/pages/AssistantPage";
import { WorkflowPage } from "@/pages/WorkflowPage";
import { RulesPage } from "@/pages/RulesPage";
import { TestsPage } from "@/pages/TestsPage";
import { SettingsPage } from "@/pages/SettingsPage";
import { DrugReviewPage } from "@/pages/DrugReviewPage";
import { DevLlmInspectorPage } from "@/pages/DevLlmInspectorPage";
import { NotFoundPage } from "@/pages/NotFoundPage";

export function App() {
  return (
    <Routes>
      <Route path="/login" element={<LoginPage />} />
      <Route path="/register" element={<RegisterPage />} />
      <Route path="/verify-email" element={<VerifyEmailPage />} />
      <Route path="/forgot-password" element={<ForgotPasswordPage />} />
      <Route path="/reset-password" element={<ResetPasswordPage />} />

      <Route element={<ProtectedRoute />}>
        <Route element={<AppLayout />}>
          <Route path="/" element={<Navigate to="/workspaces" replace />} />
          <Route path="/workspaces" element={<WorkspacesPage />} />
          <Route path="/w/:workspaceId" element={<Navigate to="documents" replace />} />
          <Route path="/w/:workspaceId/ask" element={<AskPage />} />
          <Route path="/w/:workspaceId/assistant" element={<AssistantPage />} />
          <Route path="/w/:workspaceId/documents" element={<DocumentsPage />} />
          <Route
            path="/w/:workspaceId/documents/:documentId/chunks"
            element={<ChunksPage />}
          />
          <Route
            path="/w/:workspaceId/documents/:documentId/view"
            element={<DocumentViewerPage />}
          />
          <Route
            path="/w/:workspaceId/documents/:documentId/plan"
            element={<DocumentPlanPage />}
          />
          <Route path="/w/:workspaceId/workflow" element={<WorkflowPage />} />
          <Route path="/w/:workspaceId/rules" element={<RulesPage />} />
          <Route path="/w/:workspaceId/tests" element={<TestsPage />} />
          <Route path="/w/:workspaceId/drugs" element={<DrugReviewPage />} />
          <Route path="/w/:workspaceId/settings" element={<SettingsPage />} />
          <Route path="/w/:workspaceId/dev/llm-inspector" element={<DevLlmInspectorPage />} />
        </Route>
      </Route>

      <Route path="*" element={<NotFoundPage />} />
    </Routes>
  );
}
