import { useMemo, useState, memo } from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  ResponsiveContainer,
  Tooltip,
  Cell,
} from "recharts";
import Panel from "../common/Panel";
import { useExperimentStore } from "../../stores/experimentStore";
import { DEVICE_STATS_BY_ARCH, COMM_LINKS_BY_ARCH } from "../../config/deviceStats";
import LearnButton from "../common/LearnButton";

const formatBytes = (bytes: number): string => {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(2)} GB`;
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(2)} MB`;
  if (bytes >= 1e3) return `${(bytes / 1e3).toFixed(2)} KB`;
  return `${bytes} B`;
};

const formatNumber = (n: number): string => {
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return n.toString();
};

/**
 * Analytics panel for control stack device activity.
 *
 * @returns Device analytics panel.
 */
const DeviceAnalytics = () => {
  const architecture = useExperimentStore((state) => state.architecture);
  const deviceStats = DEVICE_STATS_BY_ARCH[architecture] ?? DEVICE_STATS_BY_ARCH.superconducting;
  const communicationLinks = COMM_LINKS_BY_ARCH[architecture] ?? COMM_LINKS_BY_ARCH.superconducting;
  const [selectedMetric, setSelectedMetric] = useState<"calls" | "latency" | "bytes">("calls");
  const [highlightedLink, setHighlightedLink] = useState<string | null>(null);

  // Aggregate stats
  const aggregateStats = useMemo(() => {
    const totalCalls = deviceStats.reduce((sum, d) => sum + d.calls, 0);
    const totalBytes = deviceStats.reduce((sum, d) => sum + d.totalBytes, 0);
    const avgLatency = deviceStats.reduce((sum, d) => sum + d.avgLatencyUs * d.calls, 0) / totalCalls;
    const maxLatency = Math.max(...deviceStats.map((d) => d.avgLatencyUs));
    const totalErrors = deviceStats.reduce((sum, d) => sum + d.calls * d.errorRate, 0);

    return { totalCalls, totalBytes, avgLatency, maxLatency, totalErrors };
  }, [deviceStats]);

  // Chart data
  const chartData = useMemo(() => {
    return deviceStats
      .map((d) => ({
        name: d.name.replace(" ", "\n"),
        shortName: d.name.split(" ")[0],
        calls: d.calls,
        latency: d.avgLatencyUs,
        bytes: d.totalBytes / 1e6, // MB
      }))
      .sort((a, b) => {
        if (selectedMetric === "calls") return b.calls - a.calls;
        if (selectedMetric === "latency") return b.latency - a.latency;
        return b.bytes - a.bytes;
      });
  }, [deviceStats, selectedMetric]);

  const colors = ["#76b900", "#00d4ff", "#ff6b6b", "#ffd93d", "#6bcb77", "#4d96ff"];

  return (
    <Panel title="Device Call Analytics" synthetic actions={<LearnButton topic="fpga" />}>
      {/* Aggregate stats */}
      <div className="grid grid-cols-2 gap-2 mb-4 sm:grid-cols-3 lg:grid-cols-5">
        <div className="bg-[var(--panel)] rounded-lg p-3 border border-[var(--border)]">
          <div className="text-[10px] text-[var(--muted)] uppercase">Total Calls</div>
          <div className="text-lg font-mono text-[var(--accent)]">{formatNumber(aggregateStats.totalCalls)}</div>
        </div>
        <div className="bg-[var(--panel)] rounded-lg p-3 border border-[var(--border)]">
          <div className="text-[10px] text-[var(--muted)] uppercase">Total Data</div>
          <div className="text-lg font-mono text-[var(--text)]">{formatBytes(aggregateStats.totalBytes)}</div>
        </div>
        <div className="bg-[var(--panel)] rounded-lg p-3 border border-[var(--border)]">
          <div className="text-[10px] text-[var(--muted)] uppercase">Avg Latency</div>
          <div className="text-lg font-mono text-[var(--text)]">{aggregateStats.avgLatency.toFixed(1)} μs</div>
        </div>
        <div className="bg-[var(--panel)] rounded-lg p-3 border border-[var(--border)]">
          <div className="text-[10px] text-[var(--muted)] uppercase">Max Latency</div>
          <div className="text-lg font-mono text-yellow-400">{aggregateStats.maxLatency.toFixed(0)} μs</div>
        </div>
        <div className="bg-[var(--panel)] rounded-lg p-3 border border-[var(--border)]">
          <div className="text-[10px] text-[var(--muted)] uppercase">Est. Errors</div>
          <div className="text-lg font-mono text-green-400">{aggregateStats.totalErrors.toFixed(0)}</div>
        </div>
      </div>

      {/* Metric selector */}
      <div className="flex items-center gap-2 mb-3">
        <span className="text-xs text-[var(--muted)]">Sort by:</span>
        {(["calls", "latency", "bytes"] as const).map((metric) => (
          <button
            key={metric}
            onClick={() => setSelectedMetric(metric)}
            className={`text-xs px-3 py-1 rounded ${
              selectedMetric === metric
                ? "bg-[var(--accent)] text-black"
                : "border border-[var(--border)] text-[var(--muted)] hover:text-[var(--text)]"
            }`}
          >
            {metric === "calls" ? "Call Count" : metric === "latency" ? "Latency" : "Data Volume"}
          </button>
        ))}
      </div>

      {/* Bar chart */}
      <div className="h-40 mb-4">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={chartData} layout="vertical" margin={{ left: 80, right: 20 }}>
            <XAxis type="number" tick={{ fill: "var(--muted)", fontSize: 10 }} />
            <YAxis
              type="category"
              dataKey="shortName"
              tick={{ fill: "var(--muted)", fontSize: 10 }}
              width={75}
            />
            <Tooltip
              contentStyle={{ background: "var(--panel)", border: "1px solid var(--border)" }}
              formatter={(value: number) => {
                if (selectedMetric === "calls") return formatNumber(value);
                if (selectedMetric === "latency") return `${value.toFixed(2)} μs`;
                return `${value.toFixed(2)} MB`;
              }}
            />
            <Bar
              dataKey={selectedMetric === "calls" ? "calls" : selectedMetric === "latency" ? "latency" : "bytes"}
              radius={[0, 4, 4, 0]}
            >
              {chartData.map((_, index) => (
                <Cell key={`cell-${index}`} fill={colors[index % colors.length]} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      {/* Communication links table */}
      <div className="text-xs text-[var(--muted)] mb-2">Communication Links</div>
      <div className="overflow-x-auto">
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b border-[var(--border)]">
              <th className="text-left py-2 text-[var(--muted)] font-normal">From → To</th>
              <th className="text-right py-2 text-[var(--muted)] font-normal">Protocol</th>
              <th className="text-right py-2 text-[var(--muted)] font-normal">Calls</th>
              <th className="text-right py-2 text-[var(--muted)] font-normal">Latency</th>
              <th className="text-right py-2 text-[var(--muted)] font-normal">Data</th>
            </tr>
          </thead>
          <tbody>
            {communicationLinks.map((link, i) => (
              <tr
                key={i}
                className={`border-b border-[var(--border)] hover:bg-[var(--accent)] hover:bg-opacity-10 cursor-pointer transition-colors ${
                  highlightedLink === `${link.from}-${link.to}` ? "bg-[var(--accent)] bg-opacity-20" : ""
                }`}
                onMouseEnter={() => setHighlightedLink(`${link.from}-${link.to}`)}
                onMouseLeave={() => setHighlightedLink(null)}
              >
                <td className="py-2">
                  <span className="text-[var(--accent)]">{link.from}</span>
                  <span className="text-[var(--muted)]"> → </span>
                  <span className="text-[var(--text)]">{link.to}</span>
                </td>
                <td className="text-right py-2 text-[var(--muted)]">{link.protocol}</td>
                <td className="text-right py-2 font-mono">{formatNumber(link.calls)}</td>
                <td className="text-right py-2 font-mono">{link.avgLatencyUs.toFixed(1)} μs</td>
                <td className="text-right py-2 font-mono">{formatBytes(link.bytesTransferred)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Panel>
  );
};

export default memo(DeviceAnalytics);
