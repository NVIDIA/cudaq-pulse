import { useEffect, useMemo, useState, memo } from "react";
import { usePageVisible } from "../../hooks/usePageVisible";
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

interface QecSnapshot {
  cycle: number;
  logicalErrorRate: number;
  decoderLatencyUs: number;
  syndromeEvents: number;
}

/**
 * Lightweight QEC monitor panel for acquisition.
 *
 * @returns QEC monitor panel.
 */
const QecMonitor = () => {
  const [history, setHistory] = useState<QecSnapshot[]>([]);
  const visible = usePageVisible();

  useEffect(() => {
    if (!visible) return;
    let cycle = 0;
    const seedHistory: QecSnapshot[] = [];
    for (let i = 0; i < 20; i++) {
      cycle += 1;
      seedHistory.push({
        cycle,
        logicalErrorRate: 1e-3 + Math.random() * 6e-4,
        decoderLatencyUs: 55 + Math.random() * 12,
        syndromeEvents: Math.floor(18 + Math.random() * 8),
      });
    }
    setHistory(seedHistory);

    const interval = setInterval(() => {
      cycle += 1;
      setHistory((prev) => {
        const next = [
          ...prev,
          {
            cycle,
            logicalErrorRate: 1e-3 + Math.random() * 6e-4,
            decoderLatencyUs: 54 + Math.random() * 14,
            syndromeEvents: Math.floor(16 + Math.random() * 10),
          },
        ];
        return next.slice(-40);
      });
    }, 1500);

    return () => clearInterval(interval);
  }, [visible]);

  const latest = history[history.length - 1];
  const stabilizers = useMemo(() => {
    const grid = [];
    for (let row = 0; row < 4; row++) {
      const rowCells = [];
      for (let col = 0; col < 4; col++) {
        const alert = Math.random() < 0.15;
        rowCells.push(alert);
      }
      grid.push(rowCells);
    }
    return grid;
  }, [latest?.cycle]);

  return (
    <Panel title="QEC Monitor" synthetic actions={<LearnButton topic="logical_error_rate" />}>
      <div className="grid grid-cols-12 gap-4 text-xs">
        <div className="col-span-12 lg:col-span-5 space-y-3">
          <div className="rounded-md border border-[var(--border)] bg-[var(--panel)]/70 px-3 py-2">
            <div className="text-[10px] text-[var(--muted)]">Code</div>
            <div className="text-sm font-semibold text-[var(--text)]">
              Surface-17 (d=3) • MWPM Decoder
            </div>
            <div className="mt-1 text-[10px] text-[var(--muted)]">
              NVIDIA GPU decode pipeline enabled
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <div className="rounded-md border border-[var(--border)] px-3 py-2">
              <div className="text-[10px] text-[var(--muted)]">Cycle Time</div>
              <div className="text-sm font-mono text-[var(--text)]">1.2 μs</div>
            </div>
            <div className="rounded-md border border-[var(--border)] px-3 py-2">
              <div className="text-[10px] text-[var(--muted)]">Decoder Latency</div>
              <div className="text-sm font-mono text-[var(--text)]">
                {latest ? latest.decoderLatencyUs.toFixed(1) : "—"} μs
              </div>
            </div>
            <div className="rounded-md border border-[var(--border)] px-3 py-2">
              <div className="text-[10px] text-[var(--muted)]">Syndrome Events</div>
              <div className="text-sm font-mono text-[var(--text)]">
                {latest ? latest.syndromeEvents : "—"} / cycle
              </div>
            </div>
            <div className="rounded-md border border-[var(--border)] px-3 py-2">
              <div className="text-[10px] text-[var(--muted)]">Logical Error</div>
              <div className="text-sm font-mono text-[var(--text)]">
                {latest ? latest.logicalErrorRate.toExponential(2) : "—"}
              </div>
            </div>
          </div>

          <div className="rounded-md border border-[var(--border)] px-3 py-2">
            <div className="text-[10px] text-[var(--muted)] mb-2">
              Stabilizer Health
            </div>
            <div className="grid grid-cols-4 gap-2">
              {stabilizers.map((row, rIdx) =>
                row.map((alert, cIdx) => (
                  <div
                    key={`${rIdx}-${cIdx}`}
                    className={`h-6 rounded border ${
                      alert
                        ? "border-amber-400 bg-amber-400/20"
                        : "border-emerald-400/40 bg-emerald-400/10"
                    }`}
                    title={alert ? "Parity mismatch" : "Stable"}
                  />
                ))
              )}
            </div>
          </div>
        </div>

        <div className="col-span-12 lg:col-span-7">
          <div className="text-[10px] text-[var(--muted)] mb-2">
            Logical Error Rate (last 40 cycles)
          </div>
          <div className="h-48 rounded-md border border-[var(--border)] bg-[var(--bg)]">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={history}>
                <XAxis
                  dataKey="cycle"
                  tick={{ fill: "var(--muted)", fontSize: 10 }}
                  axisLine={{ stroke: "var(--border)" }}
                  tickLine={false}
                />
                <YAxis
                  tick={{ fill: "var(--muted)", fontSize: 10 }}
                  axisLine={{ stroke: "var(--border)" }}
                  tickLine={false}
                />
                <Tooltip
                  contentStyle={{ backgroundColor: "var(--panel)", border: "1px solid var(--border)", borderRadius: 4, fontSize: 12 }}
                  labelStyle={{ color: "var(--text)", fontWeight: 600 }}
                  itemStyle={{ color: "var(--muted)" }}
                />
                <Line
                  type="monotone"
                  dataKey="logicalErrorRate"
                  stroke="var(--accent)"
                  dot={false}
                  strokeWidth={2}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-3 text-[10px] text-[var(--muted)]">
            GPU decode queue: 3 batches · RTX utilization optimized for low latency
          </div>
        </div>
      </div>
    </Panel>
  );
};

export default memo(QecMonitor);
