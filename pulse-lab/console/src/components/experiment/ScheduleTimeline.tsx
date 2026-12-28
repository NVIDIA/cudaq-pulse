import { useState, memo } from "react";
import Panel from "../common/Panel";
import LearnButton from "../common/LearnButton";
import { useExperimentStore } from "../../stores/experimentStore";
import { isDemoMode } from "../../data/mockData";

interface SegmentDetailsModalProps {
  segment: {
    index: number;
    duration_samples: number;
    affected_qubits: number[];
    is_measurement: boolean;
    drives: Array<{
      qubit: number;
      amplitude_ghz: number;
      frequency_ghz: number;
      phase_offset: number;
      duration_samples: number;
    }>;
  };
  onClose: () => void;
  onJumpToWaveform: () => void;
}

const SegmentDetailsModal = ({
  segment,
  onClose,
  onJumpToWaveform,
}: SegmentDetailsModalProps) => {
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60"
      onClick={onClose}
      onKeyDown={(e) => { if (e.key === "Escape") onClose(); }}
      role="dialog"
      aria-modal="true"
      aria-label="Segment details"
      tabIndex={-1}
    >
      <div
        className="bg-[var(--panel)] border border-[var(--border)] rounded-xl p-6 max-w-lg w-full mx-4 shadow-2xl max-h-[80vh] overflow-y-auto"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex justify-between items-center mb-4">
          <h3 className="text-lg font-bold">
            <span className="text-[var(--accent)]">Segment {segment.index + 1}</span>
            {segment.is_measurement && (
              <span className="ml-2 text-sm text-[var(--accent-2)]">(Readout)</span>
            )}
          </h3>
          <button onClick={onClose} className="text-[var(--muted)] hover:text-[var(--text)] text-xl">
            ×
          </button>
        </div>

        {/* Summary */}
        <div className="grid grid-cols-3 gap-3 mb-4">
          <div className="bg-[var(--bg)] rounded-lg p-3">
            <div className="text-xs text-[var(--muted)]">Duration</div>
            <div className="text-lg font-mono">{segment.duration_samples}</div>
            <div className="text-[10px] text-[var(--muted)]">samples</div>
          </div>
          <div className="bg-[var(--bg)] rounded-lg p-3">
            <div className="text-xs text-[var(--muted)]">Qubits</div>
            <div className="text-lg font-mono">{segment.affected_qubits.length}</div>
            <div className="text-[10px] text-[var(--muted)]">affected</div>
          </div>
          <div className="bg-[var(--bg)] rounded-lg p-3">
            <div className="text-xs text-[var(--muted)]">Drives</div>
            <div className="text-lg font-mono">{segment.drives.length}</div>
            <div className="text-[10px] text-[var(--muted)]">pulses</div>
          </div>
        </div>

        {/* Drive details table */}
        <div className="text-sm font-semibold mb-2">Drive Details</div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-[var(--border)]">
                <th className="text-left py-2 text-[var(--muted)]">Qubit</th>
                <th className="text-right py-2 text-[var(--muted)]">Amplitude</th>
                <th className="text-right py-2 text-[var(--muted)]">Frequency</th>
                <th className="text-right py-2 text-[var(--muted)]">Phase</th>
                <th className="text-right py-2 text-[var(--muted)]">Duration</th>
              </tr>
            </thead>
            <tbody>
              {segment.drives.map((drive, i) => (
                <tr key={i} className="border-b border-[var(--border)]">
                  <td className="py-2 font-mono text-[var(--accent)]">Q{drive.qubit}</td>
                  <td className="py-2 text-right font-mono">{drive.amplitude_ghz.toFixed(4)}</td>
                  <td className="py-2 text-right font-mono">{drive.frequency_ghz.toFixed(3)} GHz</td>
                  <td className="py-2 text-right font-mono">{(drive.phase_offset * 180 / Math.PI).toFixed(1)}°</td>
                  <td className="py-2 text-right font-mono">{drive.duration_samples}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="flex gap-2 mt-6">
          <button
            className="flex-1 py-2 rounded-lg bg-[var(--accent)] text-black font-semibold text-sm"
            onClick={onJumpToWaveform}
          >
            Jump to Waveform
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

/**
 * Pulse schedule timeline with segment inspection.
 *
 * @returns Timeline panel for pulse segments.
 */
const ScheduleTimeline = () => {
  const schedule = useExperimentStore((state) => state.schedule);
  const setWaveformFocus = useExperimentStore((state) => state.setWaveformFocus);
  const [selectedSegment, setSelectedSegment] = useState<number | null>(null);
  const [hoveredSegment, setHoveredSegment] = useState<number | null>(null);

  if (!schedule || schedule.segments.length === 0) {
    return (
      <Panel title="Schedule Details" synthetic={isDemoMode()} actions={<LearnButton topic="pulse_schedule" />}>
        <p className="text-sm text-[var(--muted)]">
          Waiting for schedule data...
        </p>
      </Panel>
    );
  }

  const totalDuration = schedule.segments.reduce(
    (sum, seg) => sum + seg.duration_samples,
    0
  );

  return (
    <Panel title="Schedule Details" synthetic={isDemoMode()} actions={<LearnButton topic="pulse_schedule" />}>
      <div className="flex items-center gap-4 text-xs text-[var(--muted)] mb-3">
        <span>
          <strong className="text-[var(--text)]">{schedule.segments.length}</strong> segments
        </span>
        <span>
          <strong className="text-[var(--text)]">{totalDuration}</strong> total samples
        </span>
        <span className="text-[var(--accent)]">Click segments for details</span>
      </div>

      <div className="grid gap-2 text-xs text-[var(--muted)] md:grid-cols-2">
        {schedule.segments.map((segment, index) => (
          <button
            key={`segment-detail-${index}`}
            onClick={() => setSelectedSegment(index)}
            onMouseEnter={() => setHoveredSegment(index)}
            onMouseLeave={() => setHoveredSegment(null)}
            className={`rounded-md border px-3 py-2 text-left transition-all ${
              segment.is_measurement
                ? "border-[var(--accent-2)] bg-[var(--accent-2)]/10"
                : "border-[var(--border)]"
            } ${
              hoveredSegment === index
                ? "scale-[1.02] shadow-lg border-[var(--accent)]"
                : ""
            } hover:bg-[var(--accent)]/5`}
          >
            <div className="flex items-center justify-between">
              <span className="font-semibold text-[var(--text)]">
                Segment {index + 1}
                {segment.is_measurement && (
                  <span className="ml-2 text-[var(--accent-2)]">(Readout)</span>
                )}
              </span>
              <span>{segment.duration_samples} samples</span>
            </div>
            <div className="mt-1">
              Qubits: {segment.affected_qubits.join(", ")}
            </div>
            <div className="mt-1 flex justify-between">
              <span>Drives: {segment.drives.length}</span>
              <span className="text-[var(--accent)]">Click for details →</span>
            </div>
          </button>
        ))}
      </div>

      {/* Modal */}
      {selectedSegment !== null && (
        <SegmentDetailsModal
          segment={{
            index: selectedSegment,
            ...schedule.segments[selectedSegment],
          }}
          onJumpToWaveform={() => {
            setWaveformFocus({
              segmentIndex: selectedSegment,
              source: "schedule",
            });
            setSelectedSegment(null);
          }}
          onClose={() => setSelectedSegment(null)}
        />
      )}
    </Panel>
  );
};

export default memo(ScheduleTimeline);
