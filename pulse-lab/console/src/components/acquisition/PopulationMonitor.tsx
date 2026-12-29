import { memo } from "react";
import {
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import Panel from "../common/Panel";
import LearnButton from "../common/LearnButton";
import { useExperimentStore } from "../../stores/experimentStore";
import { isDemoMode } from "../../data/mockData";

const colors = ["#00ff88", "#60a5fa", "#a78bfa", "#ffaa00", "#f87171"];

/**
 * Realtime qubit population history chart.
 *
 * @returns Population monitor chart panel.
 */
const PopulationMonitor = () => {
  const populationHistory = useExperimentStore(
    (state) => state.populationHistory
  );

  if (populationHistory.length === 0) {
    return (
      <Panel title="Population Monitor" synthetic={isDemoMode()} actions={<LearnButton topic="state_discrimination" />}>
        <p className="text-sm text-[var(--muted)]">
          Waiting for population updates...
        </p>
      </Panel>
    );
  }

  const formatted = populationHistory.map((entry) => {
    const row: Record<string, number> = { time: entry.time_ns };
    entry.values.forEach((value, index) => {
      row[`q${index}`] = value;
    });
    return row;
  });

  const qubitKeys = Object.keys(formatted[0]).filter((key) => key !== "time");

  return (
    <Panel title="Population Monitor" synthetic={isDemoMode()} actions={<LearnButton topic="state_discrimination" />}>
      <div className="h-64">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={formatted}>
            <XAxis dataKey="time" tick={false} />
            <YAxis domain={[0, 1]} tick={{ fill: "var(--muted)" }} />
            <Tooltip
              contentStyle={{ background: "var(--panel)", borderColor: "var(--border)" }}
              labelStyle={{ color: "var(--muted)" }}
            />
            {qubitKeys.map((key, index) => (
              <Line
                key={key}
                dataKey={key}
                stroke={colors[index % colors.length]}
                dot={false}
                strokeWidth={2}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </Panel>
  );
};

export default memo(PopulationMonitor);
