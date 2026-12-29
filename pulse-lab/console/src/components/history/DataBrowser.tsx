import { useMemo, useState } from "react";
import Panel from "../common/Panel";
import { useExperimentStore } from "../../stores/experimentStore";
import { isDemoMode } from "../../data/mockData";
import LearnButton from "../common/LearnButton";
import type { ExperimentSummary } from "../../types/experiment";

interface ExperimentDetailsModalProps {
  experiment: ExperimentSummary;
  onClose: () => void;
  onRerun: () => void;
}

const ExperimentDetailsModal = ({ experiment, onClose, onRerun }: ExperimentDetailsModalProps) => {
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60" onClick={onClose}>
      <div
        className="bg-[var(--panel)] border border-[var(--border)] rounded-xl p-6 max-w-lg w-full mx-4 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex justify-between items-center mb-4">
          <h3 className="text-lg font-bold text-[var(--text)]">{experiment.name}</h3>
          <button onClick={onClose} className="text-[var(--muted)] hover:text-[var(--text)] text-xl">×</button>
        </div>

        <div className="grid grid-cols-2 gap-3 mb-4">
          <div className="bg-[var(--bg)] rounded-lg p-3">
            <div className="text-[10px] text-[var(--muted)] uppercase">Result</div>
            <div className="text-lg font-mono text-[var(--text)]">{experiment.result}</div>
          </div>
          <div className="bg-[var(--bg)] rounded-lg p-3">
            <div className="text-[10px] text-[var(--muted)] uppercase">Target</div>
            <div className="text-lg font-mono text-[var(--accent)]">{experiment.qubit}</div>
          </div>
          <div className="bg-[var(--bg)] rounded-lg p-3">
            <div className="text-[10px] text-[var(--muted)] uppercase">Fidelity</div>
            <div className={`text-lg font-mono ${experiment.fidelity && experiment.fidelity > 0.99 ? "text-green-400" : experiment.fidelity && experiment.fidelity > 0.95 ? "text-yellow-400" : "text-red-400"}`}>
              {experiment.fidelity ? `${(experiment.fidelity * 100).toFixed(2)}%` : "—"}
            </div>
          </div>
          <div className="bg-[var(--bg)] rounded-lg p-3">
            <div className="text-[10px] text-[var(--muted)] uppercase">Date</div>
            <div className="text-sm font-mono text-[var(--text)]">
              {new Date(experiment.created_at).toLocaleDateString()}
            </div>
            <div className="text-[10px] text-[var(--muted)]">
              {new Date(experiment.created_at).toLocaleTimeString()}
            </div>
          </div>
        </div>

        <div className="mb-4">
          <div className="text-xs text-[var(--muted)] mb-2">Tags</div>
          <div className="flex flex-wrap gap-1">
            {experiment.tags.map((tag) => (
              <span
                key={tag}
                className="px-2 py-1 rounded-full text-[10px] bg-[var(--accent)]/20 text-[var(--accent)] border border-[var(--accent)]/30"
              >
                {tag}
              </span>
            ))}
          </div>
        </div>

        <div className="mb-4 p-3 rounded-lg border border-[var(--border)] bg-[var(--bg)]">
          <div className="text-xs text-[var(--muted)] mb-2">Parameters</div>
          <div className="grid grid-cols-2 gap-2 text-xs">
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">Shots</span>
              <span className="font-mono">1024</span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">Duration</span>
              <span className="font-mono">2.4 ms</span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">Rep Rate</span>
              <span className="font-mono">10 kHz</span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">Avg Method</span>
              <span className="font-mono">Cycle</span>
            </div>
          </div>
        </div>

        <div className="flex gap-2">
          <button
            onClick={onRerun}
            className="flex-1 py-2 rounded-lg bg-[var(--accent)] text-black font-semibold text-sm hover:opacity-90"
          >
            Re-run Experiment
          </button>
          <button
            onClick={onClose}
            className="flex-1 py-2 rounded-lg border border-[var(--border)] text-[var(--muted)] text-sm hover:text-[var(--text)]"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
};

/**
 * Searchable list of past experiments with detail modal.
 *
 * @returns Data browser panel.
 */
const DataBrowser = () => {
  const experiments = useExperimentStore((state) => state.experiments);
  const [query, setQuery] = useState("");
  const [selectedExperiment, setSelectedExperiment] = useState<ExperimentSummary | null>(null);
  const [sortBy, setSortBy] = useState<"date" | "name" | "fidelity">("date");
  const [filterTag, setFilterTag] = useState<string | null>(null);

  const allTags = useMemo(() => {
    const tags = new Set<string>();
    experiments.forEach((exp) => exp.tags.forEach((tag) => tags.add(tag)));
    return Array.from(tags);
  }, [experiments]);

  const filtered = useMemo(() => {
    let result = experiments;

    if (query) {
      const lower = query.toLowerCase();
      result = result.filter(
        (exp) =>
          exp.name.toLowerCase().includes(lower) ||
          exp.qubit.toLowerCase().includes(lower) ||
          exp.result.toLowerCase().includes(lower) ||
          exp.tags.some((tag) => tag.toLowerCase().includes(lower))
      );
    }

    if (filterTag) {
      result = result.filter((exp) => exp.tags.includes(filterTag));
    }

    // Sort
    result = [...result].sort((a, b) => {
      if (sortBy === "date") {
        return new Date(b.created_at).getTime() - new Date(a.created_at).getTime();
      }
      if (sortBy === "name") {
        return a.name.localeCompare(b.name);
      }
      if (sortBy === "fidelity") {
        return (b.fidelity ?? 0) - (a.fidelity ?? 0);
      }
      return 0;
    });

    return result;
  }, [experiments, query, filterTag, sortBy]);

  return (
    <Panel
      title="Experiment History"
      synthetic={isDemoMode()}
      actions={
        <>
          <div className="flex items-center gap-2">
            <input
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Search..."
              className="rounded-md border border-[var(--border)] bg-[var(--panel)] px-2 py-1 text-xs w-32"
            />
            <select
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as typeof sortBy)}
              className="rounded-md border border-[var(--border)] bg-[var(--panel)] px-2 py-1 text-xs"
            >
              <option value="date">By Date</option>
              <option value="name">By Name</option>
              <option value="fidelity">By Fidelity</option>
            </select>
          </div>
          <LearnButton topic="fidelity" />
        </>
      }
    >
      {/* Tag filters */}
      <div className="flex flex-wrap gap-1 mb-3">
        <button
          onClick={() => setFilterTag(null)}
          className={`px-2 py-0.5 rounded text-[10px] transition ${
            filterTag === null
              ? "bg-[var(--accent)] text-black"
              : "border border-[var(--border)] text-[var(--muted)] hover:text-[var(--text)]"
          }`}
        >
          All
        </button>
        {allTags.map((tag) => (
          <button
            key={tag}
            onClick={() => setFilterTag(filterTag === tag ? null : tag)}
            className={`px-2 py-0.5 rounded text-[10px] transition ${
              filterTag === tag
                ? "bg-[var(--accent)] text-black"
                : "border border-[var(--border)] text-[var(--muted)] hover:text-[var(--text)]"
            }`}
          >
            {tag}
          </button>
        ))}
      </div>

      <div className="overflow-auto text-xs">
        <table className="min-w-full border-collapse">
          <thead>
            <tr className="text-left text-[var(--muted)]">
              <th className="pb-2">Experiment</th>
              <th className="pb-2">Qubit</th>
              <th className="pb-2">Result</th>
              <th className="pb-2">Fidelity</th>
              <th className="pb-2">Date</th>
            </tr>
          </thead>
          <tbody>
            {filtered.map((exp) => (
              <tr
                key={exp.id}
                onClick={() => setSelectedExperiment(exp)}
                className="border-t border-[var(--border)] cursor-pointer hover:bg-[var(--accent)]/5 transition"
              >
                <td className="py-2 font-medium text-[var(--text)]">{exp.name}</td>
                <td className="py-2 text-[var(--accent)]">{exp.qubit}</td>
                <td className="py-2 font-mono">{exp.result}</td>
                <td className="py-2">
                  {exp.fidelity ? (
                    <span
                      className={`font-mono ${
                        exp.fidelity > 0.99
                          ? "text-green-400"
                          : exp.fidelity > 0.95
                          ? "text-yellow-400"
                          : "text-red-400"
                      }`}
                    >
                      {(exp.fidelity * 100).toFixed(1)}%
                    </span>
                  ) : (
                    <span className="text-[var(--muted)]">—</span>
                  )}
                </td>
                <td className="py-2 text-[var(--muted)]">
                  {new Date(exp.created_at).toLocaleDateString()}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {filtered.length === 0 && (
          <div className="py-4 text-center text-[var(--muted)]">
            No experiments found.
          </div>
        )}
      </div>

      <div className="mt-3 pt-3 border-t border-[var(--border)] flex justify-between text-xs text-[var(--muted)]">
        <span>Showing {filtered.length} of {experiments.length} experiments</span>
        <span className="text-[var(--accent)]">Click row for details</span>
      </div>

      {selectedExperiment && (
        <ExperimentDetailsModal
          experiment={selectedExperiment}
          onClose={() => setSelectedExperiment(null)}
          onRerun={() => {
            console.log("Re-running experiment:", selectedExperiment.name);
            setSelectedExperiment(null);
          }}
        />
      )}
    </Panel>
  );
};

export default DataBrowser;
