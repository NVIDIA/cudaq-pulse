import type { ReactNode } from "react";
import { useState } from "react";

interface InfoTooltipProps {
  term: string;
  children: ReactNode;
}

const InfoTooltip = ({ term, children }: InfoTooltipProps) => {
  const [visible, setVisible] = useState(false);

  return (
    <span className="relative inline-flex">
      <button
        type="button"
        className="inline-flex h-5 w-5 min-h-[44px] min-w-[44px] cursor-help items-center justify-center rounded-full border border-[var(--muted)]/40 text-[10px] text-[var(--muted)]"
        onMouseEnter={() => setVisible(true)}
        onMouseLeave={() => setVisible(false)}
        onFocus={() => setVisible(true)}
        onBlur={() => setVisible(false)}
        aria-label={`More information about ${term}`}
      >
        i
      </button>
      {visible && (
        <div className="absolute left-6 top-0 z-50 w-64 rounded-lg border border-[var(--border)] bg-[var(--panel)] p-3 shadow-lg text-xs text-[var(--text)]">
          <div className="mb-1 font-semibold">{term}</div>
          {children}
        </div>
      )}
    </span>
  );
};

export default InfoTooltip;
