import React from "react";

interface ErrorBoundaryState {
  hasError: boolean;
  message?: string;
}

/**
 * React error boundary that renders a fallback UI when a child throws.
 */
class ErrorBoundary extends React.Component<React.PropsWithChildren, ErrorBoundaryState> {
  override state: ErrorBoundaryState = { hasError: false };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { hasError: true, message: error.message };
  }

  override componentDidCatch(error: Error, errorInfo: React.ErrorInfo) {
    console.error("[NVQConsole] UI Error:", error, errorInfo);
  }

  override render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen bg-[var(--bg)] text-[var(--text)] flex items-center justify-center p-6">
          <div className="max-w-lg w-full rounded-xl border border-[var(--border)] bg-[var(--panel)] p-6 shadow-lg">
            <div className="text-sm text-[var(--muted)]">Pulse Lab</div>
            <h1 className="mt-2 text-lg font-semibold">Something went wrong</h1>
            <p className="mt-2 text-sm text-[var(--muted)]">
              The interface hit an unexpected error. Reloading usually fixes this.
            </p>
            {this.state.message && (
              <pre className="mt-3 text-xs text-[var(--muted)] whitespace-pre-wrap">
                {this.state.message}
              </pre>
            )}
            <button
              className="mt-4 rounded-md bg-[var(--accent)] px-4 py-2 text-sm font-semibold text-black"
              onClick={() => window.location.reload()}
            >
              Reload
            </button>
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}

export default ErrorBoundary;
