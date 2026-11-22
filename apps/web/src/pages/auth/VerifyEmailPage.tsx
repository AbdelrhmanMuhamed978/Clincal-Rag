import { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { post } from "@/lib/api";
import { useAuth } from "@/providers/AuthProvider";
import { Button } from "@/components/ui/button";
import { ErrorText } from "@/components/ui/feedback";
import { AuthShell } from "./LoginPage";

export function VerifyEmailPage() {
  const [params] = useSearchParams();
  const token = params.get("token");
  const { user, refresh } = useAuth();
  const [state, setState] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function verify() {
    if (!token) return;
    setBusy(true);
    setError("");
    try {
      await post("/auth/verify-email", { token });
      setState("Email verified. You can now sign in or continue.");
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Verification failed");
    } finally {
      setBusy(false);
    }
  }

  async function resend() {
    setBusy(true);
    setError("");
    try {
      await post("/auth/resend-verification");
      setState("If the account is unverified, a new verification email has been sent.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not resend verification");
    } finally {
      setBusy(false);
    }
  }

  return (
    <AuthShell title="Verify your email">
      <div className="space-y-4 text-sm text-slate-600">
        {token ? (
          <>
            <p>Click the button below to verify your email address.</p>
            <Button onClick={verify} disabled={busy} className="w-full">
              {busy ? "Verifying…" : "Verify email"}
            </Button>
          </>
        ) : (
          <p>
            We sent a verification link to your email. In local development it appears in
            Mailpit at <span className="font-mono">localhost:8025</span>.
          </p>
        )}
        {user && !user.emailVerified && (
          <Button variant="outline" onClick={resend} disabled={busy} className="w-full">
            Resend verification email
          </Button>
        )}
        {state && (
          <p className="rounded-md border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-700">
            {state}
          </p>
        )}
        <ErrorText>{error}</ErrorText>
        <div className="text-center">
          <Link className="link" to={user ? "/workspaces" : "/login"}>
            {user ? "Continue to workspaces" : "Back to sign in"}
          </Link>
        </div>
      </div>
    </AuthShell>
  );
}
