import type { ReactNode } from "react";
import { useState } from "react";

interface CollapsibleSectionProps {
  title: string;
  defaultOpen?: boolean;
  children: ReactNode;
}

const CollapsibleSection = ({
  title,
  defaultOpen = false,
  children,
}: CollapsibleSectionProps) => {
  const [open, setOpen] = useState(defaultOpen);

  return (
    <div className="space-y-4 scroll-mt-24">
      <button
        type="button"
        className="flex h-11 min-w-[44px] w-full items-center justify-between"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-label={`${open ? "Collapse" : "Expand"} ${title}`}
      >
        <span className="text-xs uppercase tracking-wide text-[var(--muted)]">
          {title}
        </span>
        <span className="text-xs text-[var(--muted)]">{open ? "▾" : "▸"}</span>
      </button>
      {open && <div>{children}</div>}
    </div>
  );
};

export default CollapsibleSection;
