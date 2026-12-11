import { Component } from "react";
import type { ErrorInfo, ReactNode } from "react";

interface ErrorBoundaryProps {
  children: ReactNode;
  fallback?: ReactNode;
  label?: string;
  resetKey?: unknown;
}

interface ErrorBoundaryState {
  error: Error | null;
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error(
      "ui_render_failed",
      { boundary: this.props.label || "app" },
      error,
      info.componentStack,
    );
  }

  componentDidUpdate(previous: ErrorBoundaryProps) {
    if (this.state.error && previous.resetKey !== this.props.resetKey) {
      this.setState({ error: null });
    }
  }

  render() {
    if (!this.state.error) return this.props.children;
    if (this.props.fallback) return this.props.fallback;
    return (
      <div className="rounded-lg border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
        <p className="font-semibold">This section could not be displayed.</p>
        <p className="mt-1 text-xs text-rose-700">
          The rest of the page is still available. Try reloading; if it persists, report the run id
          so the payload can be inspected.
        </p>
        <pre className="mt-2 max-h-32 overflow-auto rounded bg-white/60 p-2 text-[11px]">
          {this.state.error.message}
        </pre>
      </div>
    );
  }
}
