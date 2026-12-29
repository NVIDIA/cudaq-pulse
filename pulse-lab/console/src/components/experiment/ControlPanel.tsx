import { useState } from "react";
import Panel from "../common/Panel";
import LearnButton from "../common/LearnButton";
import { useExperimentStore, type ArchitectureType, type TargetType } from "../../stores/experimentStore";

const ARCHITECTURE_TARGETS: Record<ArchitectureType, TargetType[]> = {
  "superconducting": ["Simulator", "Hardware"],
  "ion-trap": ["Simulator", "QCCD-Simulator", "Ion-Trap-Hardware"],
  "neutral-atom": ["Simulator", "Hardware"],
  "photonic": ["Simulator", "Hardware"],
  "spin-qubit": ["Simulator", "Spin-Qubit-Hardware"],
  "cat-qubit": ["Simulator", "Cat-Qubit-Hardware"],
  "nv-center": ["Simulator", "NV-Center-Hardware"],
  "diamond": ["Simulator", "Diamond-Hardware"],
  "topological": ["Simulator", "Topological-Hardware"],
  "electron-helium": ["Simulator", "Electron-Helium-Hardware"],
};

/**
 * Experiment control panel with run/pause/reset and settings.
 *
 * @returns Control panel UI.
 */
const ControlPanel = () => {
  const status = useExperimentStore((state) => state.status);
  const setStatus = useExperimentStore((state) => state.setStatus);
  const resetExperiment = useExperimentStore((state) => state.resetExperiment);
  const sendControl = useExperimentStore((state) => state.sendControl);
  const shotsCompleted = useExperimentStore((state) => state.shotsCompleted);
  const shotsTotal = useExperimentStore((state) => state.shotsTotal);
  const speed = useExperimentStore((state) => state.speed);
  const setSpeed = useExperimentStore((state) => state.setSpeed);
  const target = useExperimentStore((state) => state.target);
  const setTarget = useExperimentStore((state) => state.setTarget);
  const architecture = useExperimentStore((state) => state.architecture);
  const setArchitecture = useExperimentStore((state) => state.setArchitecture);
  const telemetry = useExperimentStore((state) => state.telemetry);

  const [shotsInput, setShotsInput] = useState(1024);
  const [repRate, setRepRate] = useState(10);
  const [averagingMode, setAveragingMode] = useState<"cycle" | "shot">("cycle");
  const [showAdvanced, setShowAdvanced] = useState(false);

  const availableTargets = ARCHITECTURE_TARGETS[architecture];

  const statusColor = {
    idle: "text-gray-400",
    running: "text-green-400",
    paused: "text-yellow-400",
    completed: "text-blue-400",
    error: "text-red-400",
  }[status];

  const progressPct = shotsTotal > 0 ? (shotsCompleted / shotsTotal) * 100 : 0;

  return (
    <Panel title="Control Panel" actions={<LearnButton topic="shot" />}>
      {/* Status indicator */}
      <div className="flex items-center justify-between mb-4 pb-3 border-b border-[var(--border)]">
        <div className="flex items-center gap-2">
          <span className={`w-2 h-2 rounded-full ${status === "running" ? "animate-pulse" : ""} ${
            status === "running" ? "bg-green-400" :
            status === "paused" ? "bg-yellow-400" :
            status === "completed" ? "bg-blue-400" :
            status === "error" ? "bg-red-400" : "bg-gray-400"
          }`} />
          <span className={`text-sm font-semibold capitalize ${statusColor}`}>{status}</span>
        </div>
        <span className="text-xs text-[var(--muted)]">{target}</span>
      </div>

      {/* Main controls */}
      <div className="grid grid-cols-3 gap-2 mb-4">
        <button
          onClick={() => {
            setStatus("running");
            sendControl("run");
          }}
          disabled={status === "running"}
          className={`rounded-lg px-3 py-2 text-xs font-bold transition ${
            status === "running"
              ? "bg-[var(--accent)]/30 text-[var(--accent)]/50 cursor-not-allowed"
              : "bg-[var(--accent)] text-black hover:opacity-90"
          }`}
        >
          ▶ Run
        </button>
        <button
          onClick={() => {
            const nextStatus = status === "paused" ? "running" : "paused";
            setStatus(nextStatus);
            sendControl(nextStatus === "paused" ? "pause" : "resume");
          }}
          className="rounded-lg bg-amber-500/20 px-3 py-2 text-xs font-bold text-amber-400 hover:bg-amber-500/30"
        >
          {status === "paused" ? "▶ Resume" : "⏸ Pause"}
        </button>
        <button
          onClick={() => {
            resetExperiment();
            sendControl("reset");
          }}
          className="rounded-lg bg-red-500/20 px-3 py-2 text-xs font-bold text-red-400 hover:bg-red-500/30"
        >
          ⏹ Reset
        </button>
      </div>

      {/* Progress */}
      <div className="mb-4">
        <div className="flex justify-between text-xs mb-1">
          <span className="text-[var(--muted)]">Progress</span>
          <span className="font-mono text-[var(--text)]">{shotsCompleted} / {shotsTotal}</span>
        </div>
        <div className="h-2 bg-[var(--bg)] rounded-full overflow-hidden">
          <div
            className="h-full bg-[var(--accent)] transition-all"
            style={{ width: `${progressPct}%` }}
          />
        </div>
        <div className="text-right text-[10px] text-[var(--muted)] mt-1">
          {progressPct.toFixed(1)}% complete
        </div>
      </div>

      {/* Settings */}
      <div className="space-y-3 mb-4">
        <div>
          <label className="text-xs text-[var(--muted)] flex justify-between mb-1">
            <span>Shots</span>
            <span className="font-mono">{shotsInput}</span>
          </label>
          <input
            type="range"
            min={100}
            max={10000}
            step={100}
            value={shotsInput}
            onChange={(e) => setShotsInput(Number(e.target.value))}
            className="w-full h-1 accent-[var(--accent)]"
          />
        </div>

        <div>
          <label className="text-xs text-[var(--muted)] flex justify-between mb-1">
            <span>Rep Rate</span>
            <span className="font-mono">{repRate} kHz</span>
          </label>
          <input
            type="range"
            min={1}
            max={100}
            value={repRate}
            onChange={(e) => setRepRate(Number(e.target.value))}
            className="w-full h-1 accent-[var(--accent)]"
          />
        </div>

        <div>
          <label className="text-xs text-[var(--muted)] flex justify-between mb-1">
            <span>Playback Speed</span>
            <span className="font-mono">{speed}x</span>
          </label>
          <input
            type="range"
            min={1}
            max={100}
            value={speed}
            onChange={(e) => {
              const nextSpeed = Number(e.target.value);
              setSpeed(nextSpeed);
              sendControl("run", nextSpeed);
            }}
            className="w-full h-1 accent-[var(--accent)]"
          />
        </div>

        {/* Architecture selection */}
        <div>
          <label className="text-xs text-[var(--muted)] block mb-1">Architecture</label>
          <select
            value={architecture}
            onChange={(e) => {
              const arch = e.target.value as ArchitectureType;
              setArchitecture(arch);
              setTarget(ARCHITECTURE_TARGETS[arch][0]);
            }}
            className="w-full rounded-md border border-[var(--border)] bg-[var(--panel)] px-2 py-1.5 text-xs"
          >
            <option value="superconducting">Superconducting</option>
            <option value="ion-trap">Ion Trap / QCCD</option>
            <option value="neutral-atom">Neutral Atom</option>
            <option value="photonic">Photonic</option>
            <option value="spin-qubit">Spin Qubit</option>
            <option value="cat-qubit">Cat Qubit</option>
            <option value="nv-center">NV Center (Single Defect)</option>
            <option value="diamond">Diamond Processor (Multi-NV)</option>
            <option value="topological">Topological</option>
            <option value="electron-helium">Electrons on Helium</option>
          </select>
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="text-xs text-[var(--muted)] block mb-1">Target</label>
            <select
              value={target}
              onChange={(e) => setTarget(e.target.value as TargetType)}
              className="w-full rounded-md border border-[var(--border)] bg-[var(--panel)] px-2 py-1.5 text-xs"
            >
              {availableTargets.map((t) => (
                <option key={t} value={t}>{t}</option>
              ))}
            </select>
          </div>
          <div>
            <label className="text-xs text-[var(--muted)] block mb-1">Averaging</label>
            <select
              value={averagingMode}
              onChange={(e) => setAveragingMode(e.target.value as "cycle" | "shot")}
              className="w-full rounded-md border border-[var(--border)] bg-[var(--panel)] px-2 py-1.5 text-xs"
            >
              <option value="cycle">Cyclic</option>
              <option value="shot">Single-shot</option>
            </select>
          </div>
        </div>
      </div>

      {/* Advanced toggle */}
      <button
        onClick={() => setShowAdvanced(!showAdvanced)}
        className="w-full text-xs text-[var(--muted)] hover:text-[var(--text)] py-1 border-t border-[var(--border)]"
      >
        {showAdvanced ? "▼ Hide Advanced" : "▶ Show Advanced"}
      </button>

      {showAdvanced && (
        <div className="mt-3 pt-3 border-t border-[var(--border)] space-y-3">
          <div className="grid grid-cols-2 gap-2 text-xs">
            <label className="flex items-center gap-2 cursor-pointer">
              <input type="checkbox" defaultChecked className="accent-[var(--accent)]" />
              <span className="text-[var(--muted)]">Auto-reset on complete</span>
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input type="checkbox" className="accent-[var(--accent)]" />
              <span className="text-[var(--muted)]">Real-time plotting</span>
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input type="checkbox" defaultChecked className="accent-[var(--accent)]" />
              <span className="text-[var(--muted)]">Save to history</span>
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input type="checkbox" className="accent-[var(--accent)]" />
              <span className="text-[var(--muted)]">Enable QEC</span>
            </label>
          </div>
        </div>
      )}

      {/* Telemetry */}
      {telemetry && (
        <div className="mt-4 pt-3 border-t border-[var(--border)]">
          <div className="text-xs text-[var(--text)] font-semibold mb-2">Telemetry</div>
          <div className="grid grid-cols-2 gap-x-4 gap-y-1 text-[11px]">
            <div className="flex justify-between text-[var(--muted)]">
              <span>Segments</span>
              <span className="font-mono text-[var(--text)]">{telemetry.num_segments_executed}</span>
            </div>
            <div className="flex justify-between text-[var(--muted)]">
              <span>Measurements</span>
              <span className="font-mono text-[var(--text)]">{telemetry.num_measurements}</span>
            </div>
            <div className="flex justify-between text-[var(--muted)]">
              <span>Evolution</span>
              <span className="font-mono text-[var(--text)]">{telemetry.total_evolution_time_us.toFixed(1)} μs</span>
            </div>
            <div className="flex justify-between text-[var(--muted)]">
              <span>Mat Exp</span>
              <span className="font-mono text-[var(--text)]">{telemetry.matrix_exp_time_us.toFixed(1)} μs</span>
            </div>
            <div className="flex justify-between text-[var(--muted)]">
              <span>Cache Hits</span>
              <span className="font-mono text-[var(--text)]">{telemetry.hamiltonian_cache_hits}</span>
            </div>
            <div className="flex justify-between text-[var(--muted)]">
              <span>Resets</span>
              <span className="font-mono text-[var(--text)]">{telemetry.num_resets}</span>
            </div>
          </div>
        </div>
      )}
    </Panel>
  );
};

export default ControlPanel;
