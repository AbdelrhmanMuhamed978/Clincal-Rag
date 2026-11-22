import { Link } from "react-router-dom";

export function NotFoundPage() {
  return (
    <div className="flex min-h-screen flex-col items-center justify-center gap-3 p-6 text-center">
      <div className="text-5xl font-black text-slate-200">404</div>
      <h1 className="text-lg font-semibold text-slate-800">Page not found</h1>
      <p className="text-sm text-slate-500">The page you requested does not exist.</p>
      <Link className="link" to="/workspaces">
        Back to workspaces
      </Link>
    </div>
  );
}
