import { useMemo, useState, memo } from "react";
import Panel from "../common/Panel";
import LearnButton from "../common/LearnButton";
import { useExperimentStore } from "../../stores/experimentStore";
import { isDemoMode } from "../../data/mockData";
import type { PulseSchedule, DriveEvent } from "../../types/pulse";

interface Gate {
  type: "X90" | "Y90" | "X" | "Y" | "Z" | "H" | "RZ" | "M" | "WAIT" | "CNOT";
  qubit: number;
  qubit2?: number;
  param?: number;
  segmentIndex: number;
  drive?: DriveEvent;
}

interface PulseDetailsModalProps {
  gate: Gate;
  onClose: () => void;
}

const PulseDetailsModal = ({ gate, onClose }: PulseDetailsModalProps) => {
  const drive = gate.drive;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60"
      onClick={onClose}
      onKeyDown={(e) => { if (e.key === "Escape") onClose(); }}
      role="dialog"
      aria-modal="true"
      aria-label="Pulse details"
      tabIndex={-1}
    >
      <div
        className="bg-[var(--panel)] border border-[var(--border)] rounded-xl p-6 max-w-md w-full mx-4 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex justify-between items-center mb-4">
          <h3 className="text-lg font-bold text-[var(--accent)]">
            {gate.type} Gate - Q{gate.qubit}
          </h3>
          <button
            onClick={onClose}
            className="text-[var(--muted)] hover:text-[var(--text)] text-xl"
          >
            ×
          </button>
        </div>

        <div className="space-y-4">
          {/* Gate info */}
          <div className="grid grid-cols-2 gap-3">
            <div className="bg-[var(--bg)] rounded-lg p-3">
              <div className="text-xs text-[var(--muted)]">Gate Type</div>
              <div className="text-lg font-mono">{gate.type}</div>
            </div>
            <div className="bg-[var(--bg)] rounded-lg p-3">
              <div className="text-xs text-[var(--muted)]">Segment</div>
              <div className="text-lg font-mono">{gate.segmentIndex + 1}</div>
            </div>
          </div>

          {/* Pulse parameters */}
          {drive && (
            <>
              <div className="text-sm font-semibold text-[var(--text)] mt-4">Pulse Parameters</div>
              <div className="grid grid-cols-2 gap-2 text-sm">
                <div className="bg-[var(--bg)] rounded p-2">
                  <span className="text-[var(--muted)]">Amplitude:</span>
                  <span className="font-mono ml-2">{drive.amplitude_ghz.toFixed(4)}</span>
                </div>
                <div className="bg-[var(--bg)] rounded p-2">
                  <span className="text-[var(--muted)]">Q Amp:</span>
                  <span className="font-mono ml-2">{drive.amplitude_q_ghz.toFixed(4)}</span>
                </div>
                <div className="bg-[var(--bg)] rounded p-2">
                  <span className="text-[var(--muted)]">Frequency:</span>
                  <span className="font-mono ml-2">{drive.frequency_ghz.toFixed(3)} GHz</span>
                </div>
                <div className="bg-[var(--bg)] rounded p-2">
                  <span className="text-[var(--muted)]">Phase:</span>
                  <span className="font-mono ml-2">{(drive.phase_offset * 180 / Math.PI).toFixed(1)}°</span>
                </div>
                <div className="bg-[var(--bg)] rounded p-2">
                  <span className="text-[var(--muted)]">Duration:</span>
                  <span className="font-mono ml-2">{drive.duration_samples} samples</span>
                </div>
                <div className="bg-[var(--bg)] rounded p-2">
                  <span className="text-[var(--muted)]">Start:</span>
                  <span className="font-mono ml-2">{drive.start_sample}</span>
                </div>
              </div>

              {/* Mini waveform preview */}
              {drive.envelope_i && drive.envelope_i.length > 0 && (
                <div className="mt-4">
                  <div className="text-sm font-semibold text-[var(--text)] mb-2">Envelope Preview</div>
                  <div className="h-20 bg-[var(--bg)] rounded-lg p-2 flex items-end gap-px">
                    {drive.envelope_i.slice(0, 50).map((val, i) => (
                      <div
                        key={i}
                        className="flex-1 bg-[var(--accent)] rounded-t"
                        style={{ height: `${Math.abs(val) * 100}%`, opacity: 0.7 }}
                      />
                    ))}
                  </div>
                </div>
              )}
            </>
          )}

          {/* Calibration status (mock) */}
          <div className="mt-4 pt-4 border-t border-[var(--border)]">
            <div className="text-sm font-semibold text-[var(--text)] mb-2">Calibration Status</div>
            <div className="flex items-center gap-2">
              <span className="w-2 h-2 rounded-full bg-green-500" />
              <span className="text-sm text-[var(--muted)]">Last calibrated: 2h ago</span>
            </div>
            <div className="flex items-center gap-2 mt-1">
              <span className="text-sm text-[var(--muted)]">Est. Fidelity:</span>
              <span className="text-sm font-mono text-green-400">99.2%</span>
            </div>
          </div>
        </div>

        <div className="flex gap-2 mt-6">
          <button
            className="flex-1 py-2 rounded-lg bg-[var(--accent)] text-black font-semibold text-sm"
            onClick={onClose}
          >
            Open in Sketchpad
          </button>
          <button
            className="flex-1 py-2 rounded-lg border border-[var(--border)] text-[var(--muted)] text-sm"
            onClick={onClose}
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
};

function inferGatesFromSchedule(schedule: PulseSchedule): Gate[] {
  const gates: Gate[] = [];

  for (let segIdx = 0; segIdx < schedule.segments.length; segIdx++) {
    const segment = schedule.segments[segIdx];

    if (segment.is_measurement) {
      for (const qubit of segment.affected_qubits) {
        const drive = segment.drives.find(d => d.qubit === qubit);
        gates.push({ type: "M", qubit, segmentIndex: segIdx, drive });
      }
    } else if (segment.drives.every((d) => d.amplitude_ghz === 0)) {
      for (const qubit of segment.affected_qubits) {
        gates.push({ type: "WAIT", qubit, segmentIndex: segIdx });
      }
    } else {
      for (const drive of segment.drives) {
        if (drive.amplitude_ghz === 0) continue;

        const phase = drive.phase_offset;
        const hasQComponent = Math.abs(drive.amplitude_q_ghz) > 0.01;

        let gateType: Gate["type"] = "X90";
        if (Math.abs(phase) < 0.1) {
          gateType = hasQComponent ? "X90" : "X";
        } else if (Math.abs(phase - Math.PI / 2) < 0.2) {
          gateType = "Y90";
        } else if (Math.abs(phase - Math.PI / 4) < 0.2) {
          gateType = "RZ";
        }

        gates.push({
          type: gateType,
          qubit: drive.qubit,
          segmentIndex: segIdx,
          param: phase,
          drive
        });
      }
    }
  }

  return gates;
}

interface GateBoxProps {
  gate: Gate;
  isHighlighted: boolean;
  onClick: () => void;
}

const GateBox = ({ gate, isHighlighted, onClick }: GateBoxProps) => {
  const gateStyles: Record<Gate["type"], { bg: string; text: string; label: string }> = {
    X90: { bg: "bg-blue-500/80 hover:bg-blue-400", text: "text-white", label: "X90" },
    Y90: { bg: "bg-green-500/80 hover:bg-green-400", text: "text-white", label: "Y90" },
    X: { bg: "bg-blue-600/80 hover:bg-blue-500", text: "text-white", label: "X" },
    Y: { bg: "bg-green-600/80 hover:bg-green-500", text: "text-white", label: "Y" },
    Z: { bg: "bg-yellow-500/80 hover:bg-yellow-400", text: "text-black", label: "Z" },
    H: { bg: "bg-purple-500/80 hover:bg-purple-400", text: "text-white", label: "H" },
    RZ: { bg: "bg-yellow-600/80 hover:bg-yellow-500", text: "text-black", label: "Rz" },
    M: { bg: "bg-[var(--accent-2)] hover:brightness-110", text: "text-black", label: "M" },
    WAIT: { bg: "bg-transparent border border-dashed border-[var(--border)]", text: "text-[var(--muted)]", label: "―" },
    CNOT: { bg: "bg-red-500/80 hover:bg-red-400", text: "text-white", label: "CX" },
  };

  const style = gateStyles[gate.type];
  const isClickable = gate.type !== "WAIT";

  return (
    <button
      onClick={isClickable ? onClick : undefined}
      disabled={!isClickable}
      className={`flex items-center justify-center text-xs font-bold rounded transition-all w-10 h-8
        ${style.bg} ${style.text}
        ${isHighlighted ? "ring-2 ring-[var(--accent)] scale-110" : ""}
        ${isClickable ? "cursor-pointer" : "cursor-default"}
      `}
      title={`${gate.type} on Q${gate.qubit} (Segment ${gate.segmentIndex + 1})`}
    >
      {style.label}
    </button>
  );
};

/**
 * Gate-level circuit visualization synchronized to the schedule.
 *
 * @returns Circuit visualization panel.
 */
const CircuitView = () => {
  const schedule = useExperimentStore((state) => state.schedule);
  const setWaveformFocus = useExperimentStore((state) => state.setWaveformFocus);
  const [selectedGate, setSelectedGate] = useState<Gate | null>(null);
  const [hoveredSegment, setHoveredSegment] = useState<number | null>(null);

  const { gates, numQubits, numSegments, gateGrid } = useMemo(() => {
    if (!schedule || schedule.segments.length === 0) {
      return { gates: [], numQubits: 0, numSegments: 0, gateGrid: [] };
    }

    const inferredGates = inferGatesFromSchedule(schedule);

    let maxQubit = 0;
    for (const gate of inferredGates) {
      maxQubit = Math.max(maxQubit, gate.qubit);
    }

    // Build grid
    const grid: (Gate | null)[][] = [];
    for (let q = 0; q <= maxQubit; q++) {
      const row: (Gate | null)[] = [];
      for (let s = 0; s < schedule.segments.length; s++) {
        const gate = inferredGates.find((g) => g.qubit === q && g.segmentIndex === s);
        row.push(gate ?? null);
      }
      grid.push(row);
    }

    return {
      gates: inferredGates,
      numQubits: maxQubit + 1,
      numSegments: schedule.segments.length,
      gateGrid: grid,
    };
  }, [schedule]);

  if (!schedule || schedule.segments.length === 0) {
    return (
      <Panel title="Circuit View" synthetic={isDemoMode()} actions={<LearnButton topic="fidelity" />}>
        <div className="h-32 flex items-center justify-center text-[var(--muted)] text-sm">
          No schedule data available
        </div>
      </Panel>
    );
  }

  return (
    <Panel title="Circuit View" synthetic={isDemoMode()} actions={<LearnButton topic="fidelity" />}>
      <div className="text-xs text-[var(--muted)] mb-3">
        Click on gates to view pulse calibration details
      </div>

      <div className="overflow-x-auto">
        <div className="inline-block min-w-full">
          <div className="space-y-1">
            {gateGrid.map((row, qubitIdx) => (
              <div key={qubitIdx} className="flex items-center gap-1">
                <div className="w-12 text-right text-xs font-mono text-[var(--muted)] pr-2">
                  q[{qubitIdx}]
                </div>
                <div className="w-8 text-center text-xs text-[var(--accent)]">|0⟩</div>
                <div className="flex items-center">
                  {row.map((gate, segIdx) => (
                    <div
                      key={segIdx}
                      className={`flex items-center transition-all ${
                        hoveredSegment === segIdx ? "bg-[var(--accent)]/10 rounded" : ""
                      }`}
                      onMouseEnter={() => setHoveredSegment(segIdx)}
                      onMouseLeave={() => setHoveredSegment(null)}
                    >
                      <div className="w-3 h-0.5 bg-[var(--muted)]" />
                      {gate ? (
                        <GateBox
                          gate={gate}
                          isHighlighted={hoveredSegment === segIdx}
                          onClick={() => {
                            setSelectedGate(gate);
                            setWaveformFocus({
                              segmentIndex: gate.segmentIndex,
                              qubit: gate.qubit,
                              lineType: gate.type === "M" ? "readout" : "drive",
                              source: "circuit",
                            });
                          }}
                        />
                      ) : (
                        <div className="w-10 h-0.5 bg-[var(--muted)]" />
                      )}
                      <div className="w-3 h-0.5 bg-[var(--muted)]" />
                    </div>
                  ))}
                </div>
                {row[row.length - 1]?.type === "M" && (
                  <div className="ml-1 text-xs text-[var(--accent-2)]">→ c[{qubitIdx}]</div>
                )}
              </div>
            ))}
          </div>

          {/* Segment labels */}
          <div className="flex items-center gap-1 mt-3 ml-20">
            <div className="w-8" />
            {Array.from({ length: numSegments }, (_, i) => (
              <div
                key={i}
                className={`flex items-center justify-center text-[10px] w-16 py-1 rounded cursor-pointer transition-all ${
                  hoveredSegment === i
                    ? "bg-[var(--accent)] text-black"
                    : "text-[var(--muted)] hover:text-[var(--text)]"
                }`}
                onMouseEnter={() => setHoveredSegment(i)}
                onMouseLeave={() => setHoveredSegment(null)}
              >
                seg{i + 1}
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Legend */}
      <div className="flex flex-wrap items-center gap-3 mt-4 pt-3 border-t border-[var(--border)]">
        <span className="text-xs text-[var(--muted)]">Legend:</span>
        {[
          { bg: "bg-blue-500", label: "X" },
          { bg: "bg-green-500", label: "Y" },
          { bg: "bg-yellow-600", label: "Rz" },
          { bg: "bg-[var(--accent-2)]", label: "M" },
        ].map((item) => (
          <div key={item.label} className="flex items-center gap-1">
            <div className={`w-5 h-4 rounded ${item.bg} text-[10px] flex items-center justify-center font-bold ${item.label === "Rz" ? "text-black" : "text-white"}`}>
              {item.label}
            </div>
          </div>
        ))}
      </div>

      {/* Modal */}
      {selectedGate && (
        <PulseDetailsModal gate={selectedGate} onClose={() => setSelectedGate(null)} />
      )}
    </Panel>
  );
};

export default memo(CircuitView);
