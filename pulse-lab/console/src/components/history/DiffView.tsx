import { useMemo, useState } from "react";
import Panel from "../common/Panel";
import { useExperimentStore } from "../../stores/experimentStore";
import { isDemoMode } from "../../data/mockData";
import LearnButton from "../common/LearnButton";
import type { ExperimentSummary } from "../../types/experiment";

const formatFidelity = (value?: number | null) =>
  value === null || value === undefined ? "—" : `${(value * 100).toFixed(2)}%`;

const formatDateTime = (iso: string) => new Date(iso).toLocaleString();

const formatDuration = (ms: number) => {
  const totalMinutes = Math.round(Math.abs(ms) / 60000);
  const days = Math.floor(totalMinutes / 1440);
  const hours = Math.floor((totalMinutes % 1440) / 60);
  const minutes = totalMinutes % 60;
  const parts = [];
  if (days) parts.push(`${days}d`);
  if (hours) parts.push(`${hours}h`);
  if (!days && minutes) parts.push(`${minutes}m`);
  return parts.length ? parts.join(" ") : "0m";
};

const experimentLabel = (exp: ExperimentSummary) => {
  const date = new Date(exp.created_at).toLocaleDateString();
  return `${exp.name} · ${exp.qubit} · ${date}`;
};

/**
 * Visual diff panel between experiment configurations.
 *
 * @returns Diff view panel.
 */
const DiffView = () => {
  const experiments = useExperimentStore((state) => state.experiments);
  const sorted = useMemo(
    () =>
      [...experiments].sort(
        (a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime()
      ),
    [experiments]
  );

  const [leftId, setLeftId] = useState<number | null>(null);
  const [rightId, setRightId] = useState<number | null>(null);

  const leftIsValid = leftId !== null && sorted.some((exp) => exp.id === leftId);
  const resolvedLeftId = leftIsValid ? leftId : sorted[0]?.id ?? null;
  const rightIsValid = rightId !== null && sorted.some((exp) => exp.id === rightId);
  const resolvedRightId =
    rightIsValid && rightId !== resolvedLeftId
      ? rightId
      : sorted.find((exp) => exp.id !== resolvedLeftId)?.id ?? null;

  const leftExp = sorted.find((exp) => exp.id === resolvedLeftId) ?? null;
  const rightExp = sorted.find((exp) => exp.id === resolvedRightId) ?? null;

  const fidelityDelta =
    leftExp?.fidelity !== null &&
    leftExp?.fidelity !== undefined &&
    rightExp?.fidelity !== null &&
    rightExp?.fidelity !== undefined
      ? rightExp.fidelity - leftExp.fidelity
      : null;

  const timeDelta =
    leftExp && rightExp
      ? new Date(rightExp.created_at).getTime() - new Date(leftExp.created_at).getTime()
      : null;

  const leftTags = useMemo(() => new Set(leftExp?.tags ?? []), [leftExp]);
  const rightTags = useMemo(() => new Set(rightExp?.tags ?? []), [rightExp]);
  const addedTags = useMemo(
    () => (rightExp ? rightExp.tags.filter((tag) => !leftTags.has(tag)) : []),
    [rightExp, leftTags]
  );
  const removedTags = useMemo(
    () => (leftExp ? leftExp.tags.filter((tag) => !rightTags.has(tag)) : []),
    [leftExp, rightTags]
  );

  const diffRows = useMemo(() => {
    if (!leftExp || !rightExp) return [];
    return [
      {
        label: "Experiment",
        left: leftExp.name,
        right: rightExp.name,
        changed: leftExp.name !== rightExp.name,
        delta: "—",
      },
      {
        label: "Target",
        left: leftExp.qubit,
        right: rightExp.qubit,
        changed: leftExp.qubit !== rightExp.qubit,
        delta: "—",
      },
      {
        label: "Result",
        left: leftExp.result,
        right: rightExp.result,
        changed: leftExp.result !== rightExp.result,
        delta: "—",
      },
      {
        label: "Fidelity",
        left: formatFidelity(leftExp.fidelity),
        right: formatFidelity(rightExp.fidelity),
        changed: (leftExp.fidelity ?? null) !== (rightExp.fidelity ?? null),
        delta:
          fidelityDelta === null
            ? "—"
            : `${fidelityDelta >= 0 ? "+" : ""}${(fidelityDelta * 100).toFixed(2)}%`,
      },
      {
        label: "Run time",
        left: formatDateTime(leftExp.created_at),
        right: formatDateTime(rightExp.created_at),
        changed: leftExp.created_at !== rightExp.created_at,
        delta:
          timeDelta === null
            ? "—"
            : `${timeDelta >= 0 ? "+" : "-"}${formatDuration(timeDelta)}`,
      },
    ];
  }, [leftExp, rightExp, fidelityDelta, timeDelta]);

  const selectionCount = sorted.length;
  const canCompare = leftExp && rightExp;

  return (
    <Panel title="Diff View" synthetic={isDemoMode()} actions={<LearnButton topic="fidelity" />}>
      <div className="space-y-3 text-xs">
        <div className="grid gap-2">
          <label className="text-[10px] text-[var(--muted)] uppercase">Baseline</label>
          <select
            value={resolvedLeftId ?? ""}
            onChange={(event) => {
              const nextId = event.target.value ? Number(event.target.value) : null;
              setLeftId(nextId);
              if (nextId !== null && nextId === resolvedRightId) {
                const fallback = sorted.find((exp) => exp.id !== nextId)?.id ?? null;
                setRightId(fallback);
              }
            }}
            className="rounded-md border border-[var(--border)] bg-[var(--panel)] px-2 py-1 text-xs"
          >
            <option value="" disabled>
              Select experiment
            </option>
            {sorted.map((exp) => (
              <option key={exp.id} value={exp.id}>
                {experimentLabel(exp)}
              </option>
            ))}
          </select>
        </div>

        <div className="grid gap-2">
          <label className="text-[10px] text-[var(--muted)] uppercase">Compare</label>
          <select
            value={resolvedRightId ?? ""}
            onChange={(event) => {
              const nextId = event.target.value ? Number(event.target.value) : null;
              setRightId(nextId);
              if (nextId !== null && nextId === resolvedLeftId) {
                const fallback = sorted.find((exp) => exp.id !== nextId)?.id ?? null;
                setLeftId(fallback);
              }
            }}
            className="rounded-md border border-[var(--border)] bg-[var(--panel)] px-2 py-1 text-xs"
          >
            <option value="" disabled>
              Select experiment
            </option>
            {sorted.map((exp) => (
              <option key={exp.id} value={exp.id}>
                {experimentLabel(exp)}
              </option>
            ))}
          </select>
        </div>

        <button
          type="button"
          onClick={() => {
            if (!resolvedLeftId || !resolvedRightId) return;
            setLeftId(resolvedRightId);
            setRightId(resolvedLeftId);
          }}
          className="w-full rounded-md border border-[var(--border)] px-3 py-1 text-[var(--muted)] hover:text-[var(--text)]"
        >
          Swap Selection
        </button>

        {selectionCount < 2 && (
          <div className="rounded-md border border-[var(--border)] px-3 py-2 text-[var(--muted)]">
            Add at least two experiments to compare configurations.
          </div>
        )}

        {selectionCount >= 2 && !canCompare && (
          <div className="rounded-md border border-[var(--border)] px-3 py-2 text-[var(--muted)]">
            Select two experiments to compare configurations.
          </div>
        )}

        {canCompare && (
          <div className="space-y-3">
            <div className="grid grid-cols-2 gap-2">
              <div className="rounded-md border border-[var(--border)] bg-[var(--bg)] px-3 py-2">
                <div className="text-[10px] text-[var(--muted)] uppercase">Fidelity Δ</div>
                <div className="text-sm font-mono text-[var(--text)]">
                  {fidelityDelta === null
                    ? "—"
                    : `${fidelityDelta >= 0 ? "+" : ""}${(fidelityDelta * 100).toFixed(2)}%`}
                </div>
              </div>
              <div className="rounded-md border border-[var(--border)] bg-[var(--bg)] px-3 py-2">
                <div className="text-[10px] text-[var(--muted)] uppercase">Time Δ</div>
                <div className="text-sm font-mono text-[var(--text)]">
                  {timeDelta === null
                    ? "—"
                    : `${timeDelta >= 0 ? "+" : "-"}${formatDuration(timeDelta)}`}
                </div>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div className="rounded-md border border-[var(--border)] bg-[var(--bg)] px-3 py-2">
                <div className="text-[10px] text-[var(--muted)] uppercase">Tags Added</div>
                <div className="mt-1 flex flex-wrap gap-1">
                  {addedTags.length === 0 ? (
                    <span className="text-[var(--muted)]">None</span>
                  ) : (
                    addedTags.map((tag) => (
                      <span
                        key={tag}
                        className="px-2 py-0.5 rounded-full text-[10px] bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"
                      >
                        {tag}
                      </span>
                    ))
                  )}
                </div>
              </div>
              <div className="rounded-md border border-[var(--border)] bg-[var(--bg)] px-3 py-2">
                <div className="text-[10px] text-[var(--muted)] uppercase">Tags Removed</div>
                <div className="mt-1 flex flex-wrap gap-1">
                  {removedTags.length === 0 ? (
                    <span className="text-[var(--muted)]">None</span>
                  ) : (
                    removedTags.map((tag) => (
                      <span
                        key={tag}
                        className="px-2 py-0.5 rounded-full text-[10px] bg-rose-500/15 text-rose-300 border border-rose-500/30"
                      >
                        {tag}
                      </span>
                    ))
                  )}
                </div>
              </div>
            </div>

            <div className="rounded-md border border-[var(--border)] overflow-hidden">
              <table className="min-w-full border-collapse text-xs">
                <thead>
                  <tr className="bg-[var(--panel)] text-[var(--muted)]">
                    <th className="px-2 py-2 text-left">Field</th>
                    <th className="px-2 py-2 text-left">Baseline</th>
                    <th className="px-2 py-2 text-left">Compare</th>
                    <th className="px-2 py-2 text-left">Δ</th>
                  </tr>
                </thead>
                <tbody>
                  {diffRows.map((row) => (
                    <tr key={row.label} className="border-t border-[var(--border)]">
                      <td className="px-2 py-2 text-[var(--muted)]">{row.label}</td>
                      <td className={`px-2 py-2 ${row.changed ? "text-amber-200" : "text-[var(--text)]"}`}>
                        {row.left}
                      </td>
                      <td className={`px-2 py-2 ${row.changed ? "text-amber-200" : "text-[var(--text)]"}`}>
                        {row.right}
                      </td>
                      <td className="px-2 py-2 font-mono text-[var(--muted)]">{row.delta}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </Panel>
  );
};

export default DiffView;
