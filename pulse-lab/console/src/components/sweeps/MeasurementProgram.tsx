import { useMemo, useState } from "react";
import Panel from "../common/Panel";
import LearnButton from "../common/LearnButton";

type StepMode = "set" | "ramp" | "wait" | "measure";

interface StepSequence {
  id: number;
  label: string;
  channel: string;
  mode: StepMode;
  start: number;
  stop: number;
  points: number;
  dwellMs: number;
}

interface ChannelRelation {
  id: number;
  target: string;
  expression: string;
  enabled: boolean;
}

interface LogChannel {
  id: number;
  name: string;
  unit: string;
  rate: string;
  enabled: boolean;
}

/**
 * Visual representation of the sweep measurement program.
 *
 * @returns Measurement program panel.
 */
const MeasurementProgram = () => {
  const [steps, setSteps] = useState<StepSequence[]>([
    {
      id: 1,
      label: "Prep",
      channel: "Drive Q0",
      mode: "set",
      start: 0.2,
      stop: 0.2,
      points: 1,
      dwellMs: 2,
    },
    {
      id: 2,
      label: "Sweep",
      channel: "Drive Q0",
      mode: "ramp",
      start: 0.1,
      stop: 0.6,
      points: 41,
      dwellMs: 6,
    },
    {
      id: 3,
      label: "Readout",
      channel: "Readout Q0",
      mode: "measure",
      start: 0.25,
      stop: 0.25,
      points: 1,
      dwellMs: 12,
    },
  ]);

  const [relations, setRelations] = useState<ChannelRelation[]>([
    {
      id: 1,
      target: "Phase Q0",
      expression: "Phase Q0 = 2π · detuning · t",
      enabled: true,
    },
    {
      id: 2,
      target: "Readout Q0",
      expression: "Readout Q0 = 0.6 · Drive Q0",
      enabled: false,
    },
  ]);

  const [logChannels, setLogChannels] = useState<LogChannel[]>([
    { id: 1, name: "Population P(|1⟩)", unit: "", rate: "per-step", enabled: true },
    { id: 2, name: "Readout IQ", unit: "V", rate: "per-shot", enabled: true },
    { id: 3, name: "Drive amplitude", unit: "GHz", rate: "per-step", enabled: true },
    { id: 4, name: "Decoder latency", unit: "μs", rate: "per-cycle", enabled: false },
  ]);

  const totalPoints = useMemo(
    () => steps.reduce((acc, step) => acc * Math.max(1, step.points), 1),
    [steps]
  );

  const estimatedTime = useMemo(
    () => steps.reduce((acc, step) => acc + step.points * step.dwellMs, 0),
    [steps]
  );

  const addStep = () => {
    const id = Date.now();
    setSteps((prev) => [
      ...prev,
      {
        id,
        label: `Step ${prev.length + 1}`,
        channel: "Drive Q1",
        mode: "ramp",
        start: 0.1,
        stop: 0.4,
        points: 21,
        dwellMs: 4,
      },
    ]);
  };

  const toggleRelation = (id: number) => {
    setRelations((prev) =>
      prev.map((rel) => (rel.id === id ? { ...rel, enabled: !rel.enabled } : rel))
    );
  };

  const toggleLogChannel = (id: number) => {
    setLogChannels((prev) =>
      prev.map((channel) =>
        channel.id === id ? { ...channel, enabled: !channel.enabled } : channel
      )
    );
  };

  return (
    <Panel title="Measurement Program" synthetic actions={<LearnButton topic="shot" />}>
      <div className="space-y-4 text-xs">
        <div className="rounded-md border border-[var(--border)] p-3">
          <div className="text-[var(--text)] font-semibold">Step Sequences</div>
          <div className="mt-2 space-y-2">
            {steps.map((step) => (
              <div
                key={step.id}
                className="grid grid-cols-2 md:grid-cols-6 gap-2 rounded-md border border-[var(--border)] bg-[var(--panel)]/60 px-3 py-2"
              >
                <div>
                  <div className="text-[10px] text-[var(--muted)]">Label</div>
                  <div className="text-[var(--text)]">{step.label}</div>
                </div>
                <div>
                  <div className="text-[10px] text-[var(--muted)]">Channel</div>
                  <div className="text-[var(--text)]">{step.channel}</div>
                </div>
                <div>
                  <div className="text-[10px] text-[var(--muted)]">Mode</div>
                  <div className="text-[var(--text)]">{step.mode}</div>
                </div>
                <div>
                  <div className="text-[10px] text-[var(--muted)]">Range</div>
                  <div className="text-[var(--text)]">
                    {step.start} → {step.stop}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] text-[var(--muted)]">Points</div>
                  <div className="text-[var(--text)]">{step.points}</div>
                </div>
                <div>
                  <div className="text-[10px] text-[var(--muted)]">Dwell</div>
                  <div className="text-[var(--text)]">{step.dwellMs} ms</div>
                </div>
              </div>
            ))}
            <button
              onClick={addStep}
              className="rounded-md border border-[var(--border)] px-2 py-1 text-[10px] text-[var(--muted)] hover:text-[var(--text)]"
            >
              <span aria-hidden="true">+ </span>Add step
            </button>
          </div>
        </div>

        <div className="grid grid-cols-2 gap-3">
          <div className="rounded-md border border-[var(--border)] p-3">
            <div className="text-[var(--text)] font-semibold mb-2">Sweep Mode</div>
            <div className="space-y-1 text-[10px] text-[var(--muted)]">
              <div>Mode: 2D sweep</div>
              <div>Outer: Frequency</div>
              <div>Inner: Amplitude</div>
              <div>Points: {totalPoints.toLocaleString()}</div>
              <div>Est. time: {(estimatedTime / 1000).toFixed(1)} s</div>
              <div>Adaptive step: Enabled</div>
            </div>
          </div>

          <div className="rounded-md border border-[var(--border)] p-3">
            <div className="text-[var(--text)] font-semibold mb-2">Channel Relations</div>
            <div className="space-y-1">
              {relations.map((rel) => (
                <label key={rel.id} className="flex items-center gap-2 text-[10px] text-[var(--muted)]">
                  <input
                    type="checkbox"
                    checked={rel.enabled}
                    onChange={() => toggleRelation(rel.id)}
                    className="accent-[var(--accent)]"
                  />
                  <span className="text-[var(--text)]">{rel.expression}</span>
                </label>
              ))}
            </div>
          </div>
        </div>

        <div className="rounded-md border border-[var(--border)] p-3">
          <div className="text-[var(--text)] font-semibold mb-2">Log Channels</div>
          <div className="grid grid-cols-2 gap-2">
            {logChannels.map((channel) => (
              <label key={channel.id} className="flex items-center gap-2 text-[10px] text-[var(--muted)]">
                <input
                  type="checkbox"
                  checked={channel.enabled}
                  onChange={() => toggleLogChannel(channel.id)}
                  className="accent-[var(--accent)]"
                />
                <span className="text-[var(--text)]">{channel.name}</span>
                <span className="text-[var(--muted)]">{channel.unit}</span>
                <span className="text-[10px] text-[var(--muted)]">({channel.rate})</span>
              </label>
            ))}
          </div>
        </div>
      </div>
    </Panel>
  );
};

export default MeasurementProgram;
