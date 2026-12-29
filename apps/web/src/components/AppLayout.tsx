import { useQuery } from "@tanstack/react-query";
import { NavLink, Outlet, useLocation, useNavigate, useParams } from "react-router-dom";
import {
  Beaker,
  BookOpen,
  Brain,
  FileSearch,
  FileText,
  FlaskConical,
  LogOut,
  MessageSquare,
  Pill,
  Settings,
  ShieldCheck,
  Workflow,
} from "lucide-react";
import { get } from "@/lib/api";
import type { Workspace } from "@/lib/types";
import { useAuth } from "@/providers/AuthProvider";
import { cn } from "@/lib/utils";
import { Spinner } from "@/components/ui/feedback";
import { ErrorBoundary } from "@/components/ErrorBoundary";

const NAV = [
  { to: "ask", label: "Consultant", icon: Brain },
  { to: "assistant", label: "Assistant", icon: MessageSquare },
  { to: "documents", label: "Documents", icon: FileText },
  { to: "workflow", label: "Workflow", icon: Workflow },
  { to: "rules", label: "Rules", icon: ShieldCheck },
  { to: "tests", label: "Tests", icon: FlaskConical },
  { to: "drugs", label: "Drugs", icon: Pill },
  { to: "settings", label: "Settings", icon: Settings },
];

export function AppLayout() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const params = useParams<{ workspaceId?: string }>();
  const pathMatch = location.pathname.match(/\/w\/([^/]+)/);
  const workspaceId = params.workspaceId || pathMatch?.[1];

  const { data: workspace, isError: workspaceError } = useQuery<Workspace>({
    queryKey: ["workspace", workspaceId],
    queryFn: () => get<Workspace>(`/workspaces/${workspaceId}`),
    enabled: Boolean(workspaceId),
  });

  // Dev-only inspector: the nav entry appears only when the API reports it enabled.
  const { data: inspectorStatus } = useQuery<{ enabled: boolean }>({
    queryKey: ["dev-inspector-status", workspaceId],
    queryFn: () =>
      get<{ enabled: boolean }>(`/workspaces/${workspaceId}/dev/llm-inspector/status`),
    enabled: Boolean(workspaceId),
    retry: false,
    staleTime: 5 * 60_000,
  });

  async function handleLogout() {
    await logout();
    navigate("/login", { replace: true });
  }

  return (
    <div className="flex min-h-screen flex-col md:flex-row">
      <aside className="flex w-full shrink-0 flex-col border-b border-slate-200 bg-white/80 p-4 md:min-h-screen md:w-60 md:border-b-0 md:border-r">
        <div className="mb-5 flex items-center gap-2">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-teal-700 text-white">
            <BookOpen className="h-4 w-4" />
          </div>
          <div>
            <div className="text-sm font-bold leading-tight text-slate-900">Clinical RAG</div>
            <div className="text-[11px] text-slate-500">verifiable guideline answers</div>
          </div>
        </div>

        <NavLink
          to="/workspaces"
          className={({ isActive }) =>
            cn(
              "mb-1 flex items-center gap-2 rounded-md px-2.5 py-2 text-sm font-medium text-slate-600 hover:bg-slate-100",
              isActive && "bg-slate-100 text-slate-900",
            )
          }
        >
          <Beaker className="h-4 w-4" /> Workspaces
        </NavLink>

        {workspaceId && (
          <>
            <div className="mt-3 mb-1 truncate px-2.5 text-xs font-semibold uppercase tracking-wide text-slate-400">
              {workspace?.name || "Workspace"}
            </div>
            <nav className="space-y-0.5">
              {NAV.map((item) => (
                <NavLink
                  key={item.to}
                  to={`/w/${workspaceId}/${item.to}`}
                  className={({ isActive }) =>
                    cn(
                      "flex items-center gap-2 rounded-md px-2.5 py-2 text-sm font-medium text-slate-600 hover:bg-slate-100",
                      isActive && "bg-teal-50 text-teal-800",
                    )
                  }
                >
                  <item.icon className="h-4 w-4" />
                  {item.label}
                </NavLink>
              ))}
              {inspectorStatus?.enabled && (
                <NavLink
                  to={`/w/${workspaceId}/dev/llm-inspector`}
                  className={({ isActive }) =>
                    cn(
                      "flex items-center gap-2 rounded-md px-2.5 py-2 text-sm font-medium text-slate-600 hover:bg-slate-100",
                      isActive && "bg-teal-50 text-teal-800",
                    )
                  }
                >
                  <FileSearch className="h-4 w-4" />
                  LLM Inspector
                  <span className="ml-auto rounded border border-violet-200 bg-violet-50 px-1 text-[9px] font-bold tracking-wide text-violet-700">
                    DEV
                  </span>
                </NavLink>
              )}
            </nav>
          </>
        )}

        <div className="mt-auto pt-6">
          <div className="truncate px-2.5 text-xs text-slate-500">{user?.email}</div>
          <div className="px-2.5 text-[11px] text-slate-400">
            {user?.emailVerified ? "Email verified" : "Email not verified"}
          </div>
          <button className="btn btn-ghost mt-2 w-full justify-start" onClick={handleLogout}>
            <LogOut className="h-4 w-4" /> Sign out
          </button>
        </div>
      </aside>

      <main className="min-w-0 flex-1 p-4 md:p-8">
        <div className="mx-auto max-w-6xl">
          {workspaceId && workspaceError && (
            <div className="mb-4 rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm text-rose-700">
              Workspace not found or you do not have access.{" "}
              <a className="underline" href="/workspaces">
                Back to workspaces
              </a>
            </div>
          )}
          {workspaceId && !workspace && !workspaceError && (
            <div className="mb-4 flex items-center gap-2 text-sm text-slate-500">
              <Spinner /> Loading workspace…
            </div>
          )}
          <ErrorBoundary label="route" resetKey={location.pathname}>
            <Outlet />
          </ErrorBoundary>
        </div>
      </main>
    </div>
  );
}
