import clsx from "clsx";
import React, { useEffect, useRef } from "react";

const REPORT_URL = "https://github.com/NVIDIA/cudaq-pulse/issues/new/choose";

interface ErrorBoundaryProps {
  /** The view this boundary holds (for example "Device"). Without one, the
   * boundary is the last resort around the whole app and replaces the page. */
  view?: string;
  /** A crash is cleared when this changes, for example on moving to another
   * route. */
  resetKey?: unknown;
  /** Closes what the view lives in (a drawer or dialog), so the panel can
   * offer Close where the crash took the view's own close control with it.
   * The panel is then a modal dialog, in the top layer as the drawer was, so
   * it shows above any other dialog and not below the page. */
  onDismiss?: () => void;
}

interface ErrorBoundaryState {
  /** A separate flag: JavaScript can throw null or undefined. */
  hasError: boolean;
  error?: Error;
  componentStack?: string;
  /** Bumped by Try again, so the view mounts afresh. */
  attempt: number;
  copied: boolean;
}

/**
 * Whether `error` is a failed load of a lazily loaded view's code. React keeps
 * the failed import, so mounting the view again fails the same way; only a
 * reload fetches it again.
 */
function isLoadFailure(error: Error): boolean {
  return /dynamically imported module|Importing a module script failed|error loading dynamically|ChunkLoadError/i.test(
    `${error.name} ${error.message}`
  );
}

/**
 * The text Copy details puts on the clipboard: what a bug report needs.
 */
function errorDetails(view: string | undefined, error: Error, componentStack?: string): string {
  return [
    `View: ${view ?? "Pulse Lab"}`,
    `Error: ${error.message}`,
    `URL: ${window.location.href}`,
    `Browser: ${navigator.userAgent}`,
    "",
    "Stack:",
    error.stack ?? "(none)",
    ...(componentStack ? ["", "Component stack:", componentStack.trim()] : []),
  ].join("\n");
}

/**
 * A modal dialog for the error panel of a view that lived in a drawer or
 * dialog: in the top layer, as that one was. Escape closes it.
 */
function ErrorDialog({
  titleId,
  onDismiss,
  children,
}: React.PropsWithChildren<{ titleId: string; onDismiss: () => void }>) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const element = dialog.current;
    if (element && !element.open) element.showModal();
    return () => element?.close();
  }, []);
  return (
    <dialog
      ref={dialog}
      aria-labelledby={titleId}
      className="max-w-2xl bg-transparent p-0"
      onCancel={(event) => {
        event.preventDefault();
        onDismiss();
      }}
    >
      {children}
    </dialog>
  );
}

/**
 * React error boundary. Around one view it shows an inline error panel in
 * that view's place, so the header, navigation and other views keep working;
 * around the whole app it is the last resort and replaces the page.
 */
class ErrorBoundary extends React.Component<
  React.PropsWithChildren<ErrorBoundaryProps>,
  ErrorBoundaryState
> {
  override state: ErrorBoundaryState = { hasError: false, attempt: 0, copied: false };

  static getDerivedStateFromError(thrown: unknown): Partial<ErrorBoundaryState> {
    const error = thrown instanceof Error ? thrown : new Error(String(thrown));
    return { hasError: true, error, copied: false };
  }

  override componentDidCatch(error: Error, errorInfo: React.ErrorInfo) {
    this.setState({ componentStack: errorInfo.componentStack ?? undefined });
    console.error(
      `[Pulse Lab] UI error${this.props.view ? ` in ${this.props.view}` : ""}:`,
      error,
      errorInfo
    );
  }

  override componentDidUpdate(previous: ErrorBoundaryProps) {
    if (this.state.hasError && !Object.is(previous.resetKey, this.props.resetKey)) this.reset();
  }

  private reset = () => {
    this.setState((state) => ({
      hasError: false,
      error: undefined,
      componentStack: undefined,
      copied: false,
      attempt: state.attempt + 1,
    }));
  };

  private copy = async () => {
    const { error, componentStack } = this.state;
    if (!error) return;
    try {
      await navigator.clipboard.writeText(errorDetails(this.props.view, error, componentStack));
      this.setState({ copied: true });
    } catch {
      this.setState({ copied: false });
    }
  };

  override render() {
    const { hasError, error, attempt, copied } = this.state;
    const { view, onDismiss, children } = this.props;
    if (!hasError || !error) return <React.Fragment key={attempt}>{children}</React.Fragment>;

    if (view) {
      const titleId = `pl-view-error-${view.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`;
      const reload = isLoadFailure(error);
      const panel = (
        <section
          role="alert"
          aria-labelledby={titleId}
          className={clsx(
            "max-w-2xl rounded-xl border border-[var(--border)] bg-[var(--panel)] p-4",
            onDismiss ? "shadow-lg" : "m-2"
          )}
        >
          <h2 id={titleId} className="text-sm font-semibold">
            {view} stopped working
          </h2>
          <p className="mt-1 text-sm text-[var(--muted)]">
            The rest of Pulse Lab still works. Try the view again, or copy the details into a bug
            report.
          </p>
          <pre className="mt-3 max-h-40 overflow-auto whitespace-pre-wrap text-xs text-[var(--muted)]">
            {error.message}
          </pre>
          <div className="mt-3 flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={reload ? () => window.location.reload() : this.reset}
              className="rounded-md bg-[var(--accent)] px-3 py-1.5 text-sm font-semibold text-black"
            >
              {reload ? "Reload" : "Try again"}
            </button>
            <button
              type="button"
              onClick={this.copy}
              className="rounded-md border border-[var(--border)] px-3 py-1.5 text-sm"
            >
              {copied ? "Copied" : "Copy details"}
            </button>
            <a href={REPORT_URL} target="_blank" rel="noreferrer" className="text-sm underline">
              Report it
            </a>
            {onDismiss && (
              <button
                type="button"
                onClick={onDismiss}
                className="rounded-md border border-[var(--border)] px-3 py-1.5 text-sm"
              >
                Close
              </button>
            )}
          </div>
        </section>
      );
      return onDismiss ? (
        <ErrorDialog titleId={titleId} onDismiss={onDismiss}>
          {panel}
        </ErrorDialog>
      ) : (
        panel
      );
    }

    return (
      <div className="min-h-screen bg-[var(--bg)] text-[var(--text)] flex items-center justify-center p-6">
        <div className="max-w-lg w-full rounded-xl border border-[var(--border)] bg-[var(--panel)] p-6 shadow-lg">
          <div className="text-sm text-[var(--muted)]">Pulse Lab</div>
          <h1 className="mt-2 text-lg font-semibold">Something went wrong</h1>
          <p className="mt-2 text-sm text-[var(--muted)]">
            The interface hit an unexpected error. Reloading usually fixes this.
          </p>
          <pre className="mt-3 text-xs text-[var(--muted)] whitespace-pre-wrap">
            {error.message}
          </pre>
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
}

export default ErrorBoundary;
