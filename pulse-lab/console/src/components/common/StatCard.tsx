interface StatCardProps {
  label: string;
  value: string;
  delta?: string;
  accent?: boolean;
}

const StatCard = ({ label, value, delta, accent }: StatCardProps) => {
  return (
    <div className="rounded-lg border border-[var(--border)] bg-[var(--panel)] p-4">
      <div className="text-xs uppercase tracking-wide text-[var(--muted)]">{label}</div>
      <div
        className={`mt-2 text-2xl font-black tabular-nums ${
          accent ? "text-[var(--accent)]" : "text-[var(--text)]"
        }`}
      >
        {value}
      </div>
      {delta && <div className="mt-1 text-xs text-[var(--muted)]">{delta}</div>}
    </div>
  );
};

export default StatCard;
