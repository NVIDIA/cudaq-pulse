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

const data = [
  { day: "Jan 20", freq: 5.123, t1: 52 },
  { day: "Jan 21", freq: 5.122, t1: 51 },
  { day: "Jan 22", freq: 5.121, t1: 48 },
  { day: "Jan 23", freq: 5.122, t1: 50 },
  { day: "Jan 24", freq: 5.123, t1: 47 },
];

/**
 * Timeline chart for calibration parameter drift.
 *
 * @returns Parameter timeline panel.
 */
const ParameterTimeline = () => {
  return (
    <Panel title="Calibration Timeline" synthetic actions={<LearnButton topic="decoherence" />}>
      <div className="h-72">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data}>
            <XAxis dataKey="day" tick={{ fill: "var(--muted)" }} />
            <YAxis
              yAxisId="left"
              tick={{ fill: "var(--muted)" }}
              domain={[5.12, 5.125]}
            />
            <YAxis
              yAxisId="right"
              orientation="right"
              tick={{ fill: "var(--muted)" }}
              domain={[45, 55]}
            />
            <Tooltip
              contentStyle={{ background: "var(--panel)", borderColor: "var(--border)" }}
              labelStyle={{ color: "var(--muted)" }}
            />
            <Line
              yAxisId="left"
              type="monotone"
              dataKey="freq"
              stroke="var(--accent)"
              dot={false}
              strokeWidth={2}
            />
            <Line
              yAxisId="right"
              type="monotone"
              dataKey="t1"
              stroke="var(--accent-2)"
              dot={false}
              strokeWidth={2}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </Panel>
  );
};

export default ParameterTimeline;
