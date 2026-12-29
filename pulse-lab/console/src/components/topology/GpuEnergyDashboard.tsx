import { useEffect, useMemo, useState, useRef, useCallback, memo } from "react";
import Panel from "../common/Panel";
import { usePageVisible } from "../../hooks/usePageVisible";
import { apiBaseUrl } from "../../config";
import { MOCK_GPU_STATS, isDemoMode } from "../../data/mockData";
import type { GpuStatsResponse } from "../../types/system";
import { AreaChart, Area, XAxis, YAxis, ResponsiveContainer, Tooltip } from "recharts";
import { useExperimentStore } from "../../stores/experimentStore";
import { ENERGY_LABELS } from "../../config/energyLabels";
import LearnButton from "../common/LearnButton";
import { getCssVar } from "../../utils/themeColors";

const formatWatts = (value: number) => `${value.toFixed(0)} W`;
const formatTemp = (value: number) => `${value.toFixed(0)}°C`;
const formatPct = (value: number) => `${value.toFixed(0)}%`;

const jitter = (value: number, range: number) =>
  Math.max(0, value + (Math.random() - 0.5) * range);

interface HistoryPoint {
  time: number;
  power: number;
  temp: number;
  util: number;
  mem: number;
}

/**
 * Dashboard summarizing GPU and system power usage.
 *
 * @returns GPU energy dashboard panel.
 */
const GpuEnergyDashboard = () => {
  const architecture = useExperimentStore((state) => state.architecture);
  const [stats, setStats] = useState<GpuStatsResponse | null>(null);
  const [history, setHistory] = useState<HistoryPoint[]>([]);
  const [selectedMetric, setSelectedMetric] = useState<"power" | "temp" | "util" | "mem">("power");
  const demoMode = useMemo(() => isDemoMode(), []);
  const visible = usePageVisible();
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [resizeKey, setResizeKey] = useState(0);
  const labels = ENERGY_LABELS[architecture] ?? ENERGY_LABELS.superconducting;

  useEffect(() => {
    if (!visible) return;
    let mounted = true;

    const update = async () => {
      if (demoMode) {
        const mock = MOCK_GPU_STATS;
        const jittered: GpuStatsResponse = {
          ...mock,
          timestamp: new Date().toISOString(),
          gpus: mock.gpus.map((gpu) => ({
            ...gpu,
            power_w: jitter(gpu.power_w, 15),
            temperature_c: jitter(gpu.temperature_c, 3),
            utilization_gpu_pct: jitter(gpu.utilization_gpu_pct, 10),
            utilization_mem_pct: jitter(gpu.utilization_mem_pct, 8),
            memory_used_mb: jitter(gpu.memory_used_mb, 500),
            sm_clock_mhz: jitter(gpu.sm_clock_mhz, 100),
          })),
          system: {
            ...mock.system,
            gpu_power_w: jitter(mock.system.gpu_power_w, 15),
            total_power_w: jitter(mock.system.total_power_w, 20),
            estimated_current_a: jitter(mock.system.estimated_current_a, 2),
          },
        };
        if (mounted) {
          setStats(jittered);
          const gpu = jittered.gpus[0];
          if (gpu) {
            setHistory((prev) =>
              [
                ...prev,
                {
                  time: Date.now(),
                  power: gpu.power_w,
                  temp: gpu.temperature_c,
                  util: gpu.utilization_gpu_pct,
                  mem: gpu.utilization_mem_pct,
                },
              ].slice(-60)
            );
          }
        }
        return;
      }

      try {
        const response = await fetch(`${apiBaseUrl}/api/gpu`);
        if (!response.ok) throw new Error("Failed to load GPU stats");
        const payload = (await response.json()) as GpuStatsResponse;
        if (mounted) {
          setStats(payload);
          const gpu = payload.gpus[0];
          if (gpu) {
            setHistory((prev) =>
              [
                ...prev,
                {
                  time: Date.now(),
                  power: gpu.power_w,
                  temp: gpu.temperature_c,
                  util: gpu.utilization_gpu_pct,
                  mem: gpu.utilization_mem_pct,
                },
              ].slice(-60)
            );
          }
        }
      } catch {
        if (mounted) setStats(MOCK_GPU_STATS);
      }
    };

    update();
    const interval = setInterval(update, 1000);
    return () => {
      mounted = false;
      clearInterval(interval);
    };
  }, [demoMode, visible]);

  // Draw power breakdown donut chart
  const drawDonut = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas || !stats) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const size = 120;
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    ctx.scale(dpr, dpr);

    const centerX = size / 2;
    const centerY = size / 2;
    const radius = 45;
    const innerRadius = 30;

    // Background
    ctx.fillStyle = getCssVar("--bg", "#0a0a0a");
    ctx.fillRect(0, 0, size, size);

    const segments = [
      { value: stats.system.gpu_power_w, color: "#76b900", label: "GPU" },
      { value: stats.system.control_stack_w, color: "#00d4aa", label: labels.control },
      { value: stats.system.rf_chain_w, color: "#f59e0b", label: labels.rf },
      { value: stats.system.cryostat_w, color: "#3b82f6", label: labels.environment },
      { value: stats.system.networking_w, color: "#8b5cf6", label: "Networking" },
    ];

    const total = segments.reduce((sum, s) => sum + s.value, 0);
    let startAngle = -Math.PI / 2;

    segments.forEach((seg) => {
      const angle = (seg.value / total) * Math.PI * 2;

      ctx.beginPath();
      ctx.moveTo(centerX, centerY);
      ctx.arc(centerX, centerY, radius, startAngle, startAngle + angle);
      ctx.closePath();
      ctx.fillStyle = seg.color;
      ctx.fill();

      startAngle += angle;
    });

    // Inner circle (donut hole)
    ctx.beginPath();
    ctx.arc(centerX, centerY, innerRadius, 0, Math.PI * 2);
    ctx.fillStyle = getCssVar("--panel", "#1a1a1a");
    ctx.fill();

    // Center text
    ctx.fillStyle = "#fff";
    ctx.font = "bold 14px monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(`${total.toFixed(0)}W`, centerX, centerY);
  }, [stats]);

  useEffect(() => {
    const el = canvasRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setResizeKey((k) => k + 1));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    drawDonut();
  }, [drawDonut, resizeKey]);

  if (!stats) {
    return (
      <Panel title="GPU & Energy Analytics" synthetic={isDemoMode()} actions={<LearnButton topic="dilution_refrigerator" />}>
        <div className="text-sm text-[var(--muted)]">Loading GPU metrics...</div>
      </Panel>
    );
  }

  const gpu = stats.gpus[0];
  if (!gpu) return null;

  const powerPct = gpu.power_limit_w > 0 ? (gpu.power_w / gpu.power_limit_w) * 100 : 0;
  const memPct = gpu.memory_total_mb > 0 ? (gpu.memory_used_mb / gpu.memory_total_mb) * 100 : 0;

  const metricConfig = {
    power: { label: "Power (W)", color: "#76b900", domain: [0, 350] },
    temp: { label: "Temperature (°C)", color: "#ef4444", domain: [0, 100] },
    util: { label: "Utilization (%)", color: "#3b82f6", domain: [0, 100] },
    mem: { label: "Memory (%)", color: "#8b5cf6", domain: [0, 100] },
  };

  const chartConfig = metricConfig[selectedMetric];

  return (
    <Panel title="GPU & Energy Analytics" synthetic={isDemoMode()} actions={<LearnButton topic="dilution_refrigerator" />}>
      <div className="grid grid-cols-12 gap-4">
        {/* GPU Card */}
        <div className="col-span-12 lg:col-span-5">
          <div className="rounded-lg border border-[var(--border)] bg-[var(--panel)] p-4">
            <div className="flex items-start justify-between mb-3">
              <div>
                <div className="text-lg font-bold text-[var(--text)]">{gpu.name}</div>
                <div className="text-[10px] text-[var(--muted)]">
                  {stats.source.toUpperCase()} · GPU {gpu.index}
                </div>
              </div>
              <div className="text-right">
                <div className="text-2xl font-mono font-bold text-[var(--accent)]">
                  {formatWatts(gpu.power_w)}
                </div>
                <div className="text-[10px] text-[var(--muted)]">
                  / {formatWatts(gpu.power_limit_w)} TDP
                </div>
              </div>
            </div>

            {/* Main metrics grid */}
            <div className="grid grid-cols-2 gap-3 text-xs">
              <div className="rounded-md bg-[var(--bg)] p-2">
                <div className="flex justify-between items-center mb-1">
                  <span className="text-[var(--muted)]">Temperature</span>
                  <span
                    className="font-mono font-bold"
                    style={{
                      color: gpu.temperature_c > 80 ? "#ef4444" : gpu.temperature_c > 65 ? "#f59e0b" : "#22c55e",
                    }}
                  >
                    {formatTemp(gpu.temperature_c)}
                  </span>
                </div>
                <div className="h-2 bg-[var(--panel)] rounded-full">
                  <div
                    className="h-2 rounded-full transition-all"
                    style={{
                      width: `${Math.min(100, gpu.temperature_c)}%`,
                      backgroundColor: gpu.temperature_c > 80 ? "#ef4444" : gpu.temperature_c > 65 ? "#f59e0b" : "#22c55e",
                    }}
                  />
                </div>
              </div>

              <div className="rounded-md bg-[var(--bg)] p-2">
                <div className="flex justify-between items-center mb-1">
                  <span className="text-[var(--muted)]">GPU Util</span>
                  <span className="font-mono font-bold text-[var(--text)]">
                    {formatPct(gpu.utilization_gpu_pct)}
                  </span>
                </div>
                <div className="h-2 bg-[var(--panel)] rounded-full">
                  <div
                    className="h-2 rounded-full bg-[var(--accent)] transition-all"
                    style={{ width: `${Math.min(100, gpu.utilization_gpu_pct)}%` }}
                  />
                </div>
              </div>

              <div className="rounded-md bg-[var(--bg)] p-2">
                <div className="flex justify-between items-center mb-1">
                  <span className="text-[var(--muted)]">Memory</span>
                  <span className="font-mono font-bold text-[var(--text)]">
                    {(gpu.memory_used_mb / 1024).toFixed(1)} / {(gpu.memory_total_mb / 1024).toFixed(0)} GB
                  </span>
                </div>
                <div className="h-2 bg-[var(--panel)] rounded-full">
                  <div
                    className="h-2 rounded-full bg-blue-500 transition-all"
                    style={{ width: `${Math.min(100, memPct)}%` }}
                  />
                </div>
              </div>

              <div className="rounded-md bg-[var(--bg)] p-2">
                <div className="flex justify-between items-center mb-1">
                  <span className="text-[var(--muted)]">Power</span>
                  <span className="font-mono font-bold text-[var(--accent)]">
                    {formatPct(powerPct)}
                  </span>
                </div>
                <div className="h-2 bg-[var(--panel)] rounded-full">
                  <div
                    className="h-2 rounded-full transition-all"
                    style={{
                      width: `${Math.min(100, powerPct)}%`,
                      backgroundColor: powerPct > 90 ? "#ef4444" : "#76b900",
                    }}
                  />
                </div>
              </div>
            </div>

            {/* Clock speeds */}
            <div className="flex justify-between mt-3 text-[10px] text-[var(--muted)] border-t border-[var(--border)] pt-2">
              <span>SM: <span className="font-mono text-[var(--text)]">{gpu.sm_clock_mhz.toFixed(0)} MHz</span></span>
              <span>MEM: <span className="font-mono text-[var(--text)]">{gpu.mem_clock_mhz.toFixed(0)} MHz</span></span>
              <span>VRAM Util: <span className="font-mono text-[var(--text)]">{formatPct(gpu.utilization_mem_pct)}</span></span>
            </div>
          </div>
        </div>

        {/* Time series chart */}
        <div className="col-span-12 lg:col-span-4">
          <div className="rounded-lg border border-[var(--border)] p-3 h-full">
            <div className="flex items-center justify-between mb-2">
              <span className="text-xs text-[var(--muted)]">Real-time Metrics</span>
              <div className="flex gap-1">
                {(Object.keys(metricConfig) as Array<keyof typeof metricConfig>).map((key) => (
                  <button
                    key={key}
                    onClick={() => setSelectedMetric(key)}
                    className={`px-2 py-0.5 rounded text-[10px] transition ${
                      selectedMetric === key
                        ? "text-black font-bold"
                        : "border border-[var(--border)] text-[var(--muted)]"
                    }`}
                    style={{
                      backgroundColor: selectedMetric === key ? metricConfig[key].color : "transparent",
                    }}
                  >
                    {key.charAt(0).toUpperCase()}
                  </button>
                ))}
              </div>
            </div>

            <div className="h-28">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={history}>
                  <XAxis dataKey="time" hide />
                  <YAxis domain={chartConfig.domain as [number, number]} hide />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "var(--panel)",
                      border: "1px solid var(--border)",
                      borderRadius: "4px",
                      fontSize: "10px",
                    }}
                    labelFormatter={() => chartConfig.label}
                    formatter={(v: number) => [v.toFixed(1), ""]}
                  />
                  <Area
                    type="monotone"
                    dataKey={selectedMetric}
                    stroke={chartConfig.color}
                    strokeWidth={2}
                    fill={chartConfig.color}
                    fillOpacity={0.16}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>

            <div className="text-center text-[10px] text-[var(--muted)] mt-1">
              {chartConfig.label} · Last 60s
            </div>
          </div>
        </div>

        {/* Power breakdown */}
        <div className="col-span-12 lg:col-span-3">
          <div className="rounded-lg border border-[var(--border)] p-3 h-full">
            <div className="text-xs text-[var(--muted)] mb-2">System Power</div>

            <div className="flex justify-center mb-3">
              <canvas ref={canvasRef} style={{ width: 120, height: 120 }} />
            </div>

            <div className="space-y-1 text-[10px]">
              {[
                { label: "NVIDIA GPU", value: stats.system.gpu_power_w, color: "#76b900" },
                { label: labels.control, value: stats.system.control_stack_w, color: "#00d4aa" },
                { label: labels.rf, value: stats.system.rf_chain_w, color: "#f59e0b" },
                { label: labels.environment, value: stats.system.cryostat_w, color: "#3b82f6" },
                { label: "Networking", value: stats.system.networking_w, color: "#8b5cf6" },
              ].map((item) => (
                <div key={item.label} className="flex items-center gap-2">
                  <span className="w-2 h-2 rounded-sm" style={{ backgroundColor: item.color }} />
                  <span className="flex-1 text-[var(--muted)]">{item.label}</span>
                  <span className="font-mono">{formatWatts(item.value)}</span>
                </div>
              ))}
              <div className="flex items-center gap-2 border-t border-[var(--border)] pt-1 mt-1">
                <span className="w-2 h-2 rounded-sm bg-white" />
                <span className="flex-1 text-[var(--text)] font-medium">Total</span>
                <span className="font-mono font-bold text-[var(--text)]">
                  {formatWatts(stats.system.total_power_w)}
                </span>
              </div>
            </div>

            <div className="mt-3 pt-2 border-t border-[var(--border)] text-[10px]">
              <div className="flex justify-between text-[var(--muted)]">
                <span>Supply</span>
                <span className="font-mono">{stats.system.supply_voltage_v.toFixed(1)}V @ {stats.system.estimated_current_a.toFixed(1)}A</span>
              </div>
              <div className="flex justify-between text-[var(--muted)] mt-0.5">
                <span>GPU Share</span>
                <span className="font-mono text-[var(--accent)]">
                  {((stats.system.gpu_power_w / stats.system.total_power_w) * 100).toFixed(1)}%
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </Panel>
  );
};

export default memo(GpuEnergyDashboard);
