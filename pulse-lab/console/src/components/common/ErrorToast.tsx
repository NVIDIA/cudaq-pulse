import { useEffect, useState } from "react";
import { useExperimentStore } from "../../stores/experimentStore";

/**
 * Transient toast for displaying the latest error message.
 *
 * @returns Error toast UI or null when idle.
 */
const ErrorToast = () => {
  const errors = useExperimentStore((state) => state.errors);
  const clearErrors = useExperimentStore((state) => state.clearErrors);
  const [visible, setVisible] = useState(false);

  useEffect(() => {
    if (errors.length > 0) {
      setVisible(true);
    }
  }, [errors]);

  if (!visible || errors.length === 0) {
    return null;
  }

  const message = errors[errors.length - 1];

  return (
    <div role="alert" className="fixed top-4 right-4 z-50 max-w-sm">
      <div className="rounded-lg border border-[var(--border)] bg-[var(--panel)] p-4 shadow-lg">
        <div className="flex items-start justify-between gap-3">
          <div>
            <div className="text-xs text-[var(--muted)]">Notice</div>
            <div className="text-sm text-[var(--text)]">{message}</div>
          </div>
          <button
            className="text-[var(--muted)] hover:text-[var(--text)]"
            onClick={() => {
              setVisible(false);
              clearErrors();
            }}
            aria-label="Dismiss"
          >
            ×
          </button>
        </div>
        <div className="mt-3 flex gap-2">
          <button
            className="rounded-md bg-[var(--accent)] px-3 py-1 text-xs font-semibold text-black"
            onClick={() => {
              clearErrors();
              setVisible(false);
            }}
          >
            Dismiss
          </button>
        </div>
      </div>
    </div>
  );
};

export default ErrorToast;
