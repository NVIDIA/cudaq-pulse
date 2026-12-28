import type { ReactNode } from "react";
import clsx from "clsx";

interface PanelProps {
  title: ReactNode;
  children: ReactNode;
  actions?: ReactNode;
  className?: string;
  synthetic?: boolean;
}

const Panel = ({ title, children, actions, className, synthetic }: PanelProps) => {
  return (
    <section className={clsx("pl-panel", className)}>
      <div className="pl-panel__head">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <h2 className="pl-panel__title min-w-0 break-words">{title}</h2>
          {synthetic && <span className="pl-badge">Simulated</span>}
        </div>
        {actions}
      </div>
      {children}
    </section>
  );
};

export default Panel;
