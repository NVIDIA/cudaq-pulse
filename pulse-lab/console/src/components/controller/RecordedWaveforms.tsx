// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useMemo, useState } from "react";
import { useCanvasResize } from "../../hooks/useCanvasResize";
import { useExperimentStore } from "../../stores/experimentStore";
import { getCssVar } from "../../utils/themeColors";
import { formatValue, getWaveforms, operationTone, record, scalar, type ScheduleEvent, type Waveform } from "./recordedTypes";

const SIGNALS = ["var(--pl-sig-drive)", "var(--pl-sig-probe)"];
const MONO = "'JetBrains Mono', monospace";

function WaveformCanvas({ waveform }: { waveform: Waveform }) {
  const { canvasRef, dimensions, prepareCanvas } = useCanvasResize();
  const theme = useExperimentStore(state => state.theme);
  const count = Math.max(waveform.i.length, waveform.q.length);
  const rate = waveform.rate && waveform.rate > 0 ? waveform.rate : undefined;
  const [sample, setSample] = useState<number>();
  const maxAmplitude = useMemo(() => {
    const peak = (signal: number[]) => signal.reduce((max, value) => Math.max(max, Math.abs(value)), 0);
    return Math.max(peak(waveform.i), peak(waveform.q), 1e-9) * 1.1;
  }, [waveform.i, waveform.q]);

  useEffect(() => {
    const ctx = prepareCanvas();
    if (!ctx) return;
    const { width, height } = dimensions;
    const left = 50;
    const right = width - 16;
    const top = 12;
    const bottom = height - 34;
    if (right <= left || bottom <= top) return;
    const mid = (top + bottom) / 2;
    const muted = getCssVar("--muted", "#94a3b8");
    ctx.fillStyle = getCssVar("--bg", "#0a0e14");
    ctx.fillRect(0, 0, width, height);
    ctx.strokeStyle = getCssVar("--border", "#334155");
    ctx.fillStyle = muted;
    ctx.font = `10px ${MONO}`;
    ctx.textAlign = "right";
    const plotY = (value: number) => mid - value / maxAmplitude * (mid - top);
    for (const fraction of [1, 0.5, 0, -0.5, -1]) {
      const y = plotY(fraction * maxAmplitude);
      ctx.beginPath();
      ctx.moveTo(left, y);
      ctx.lineTo(right, y);
      ctx.stroke();
      ctx.fillText(fraction === 0 ? "0" : (fraction * maxAmplitude).toPrecision(2), left - 5, y + 3);
    }
    const plotX = (index: number) => left + index / Math.max(1, count - 1) * (right - left);
    const ticks = width < 400 ? 2 : 4;
    ctx.textAlign = "center";
    for (let index = 0; index <= ticks; index++) {
      const sampleIndex = index / ticks * Math.max(0, count - 1);
      const x = plotX(sampleIndex);
      ctx.beginPath();
      ctx.moveTo(x, top);
      ctx.lineTo(x, bottom);
      ctx.stroke();
      const value = rate ? (sampleIndex / rate).toPrecision(3) : Math.round(sampleIndex).toString();
      ctx.fillText(value, x, bottom + 12);
    }
    ctx.fillText(rate ? "Envelope time (ns)" : "Sample index", (left + right) / 2, height - 7);

    for (const [index, values] of [waveform.i, waveform.q].entries()) {
      if (!values.length) continue;
      ctx.strokeStyle = operationTone(index === 0 ? "pulse" : "readout");
      ctx.lineWidth = 1.4;
      ctx.setLineDash(index ? [4, 2] : []);
      ctx.beginPath();
      const stride = Math.max(1, Math.ceil(values.length / (right - left)));
      if (stride === 1) {
        values.forEach((value, sampleIndex) => {
          if (sampleIndex === 0) ctx.moveTo(plotX(sampleIndex), plotY(value));
          else ctx.lineTo(plotX(sampleIndex), plotY(value));
        });
        if (values.length === 1) ctx.lineTo(plotX(0) + 3, plotY(values[0]));
      } else {
        for (let start = 0; start < values.length; start += stride) {
          let low = values[start];
          let high = values[start];
          for (let offset = start + 1; offset < Math.min(values.length, start + stride); offset++) {
            low = Math.min(low, values[offset]);
            high = Math.max(high, values[offset]);
          }
          ctx.moveTo(plotX(start), plotY(low));
          ctx.lineTo(plotX(start), plotY(high));
        }
      }
      ctx.stroke();
    }
    ctx.setLineDash([]);
    if (sample !== undefined && sample < count) {
      const x = plotX(sample);
      ctx.strokeStyle = muted;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, top);
      ctx.lineTo(x, bottom);
      ctx.stroke();
    }
  }, [count, dimensions, maxAmplitude, prepareCanvas, rate, sample, theme, waveform]);

  return <div className="space-y-2">
    <div aria-hidden="true" className="flex gap-3 text-[10px]">
      {waveform.i.length > 0 && <span style={{ color: SIGNALS[0] }}>I · solid</span>}
      {waveform.q.length > 0 && <span style={{ color: SIGNALS[1] }}>Q · dashed</span>}
    </div>
    <canvas ref={canvasRef} className="block h-40 w-full rounded border border-[var(--border)]" role="img"
      aria-label={`Recorded waveform, ${count.toLocaleString()} ${waveform.i.length ? "I" : ""}${waveform.q.length ? " Q" : ""} samples`}
      onPointerMove={event => {
        const rect = event.currentTarget.getBoundingClientRect();
        const plotWidth = rect.width - 66;
        const offset = event.clientX - rect.left - 50;
        setSample(plotWidth <= 0 || offset < 0 || offset > plotWidth ? undefined : Math.round(offset / plotWidth * (count - 1)));
      }}
      onPointerLeave={() => setSample(undefined)}
    />
    <p className="font-mono text-[10px] text-[var(--muted)]">
      {sample === undefined ? `${count.toLocaleString()} recorded samples` :
        `Sample ${sample} · I ${formatValue(waveform.i[sample])} · Q ${formatValue(waveform.q[sample])}`}
    </p>
  </div>;
}

interface Props {
  program: unknown;
  event?: ScheduleEvent;
  status?: string;
}

export default function RecordedWaveforms({ program, event, status }: Props) {
  const waveforms = useMemo(() => getWaveforms(program), [program]);
  const follow = waveforms.findIndex(waveform =>
    waveform.event.start_cycles === event?.raw.start_cycles &&
    waveform.event.line === event?.raw.line &&
    waveform.event.qudit === event?.raw.qudit &&
    waveform.event.duration_cycles === event?.raw.duration_cycles);
  const [chosen, setChosen] = useState<number>();
  const waveform = waveforms[chosen ?? Math.max(0, follow)];
  if (!waveform) return <p className="text-xs text-[var(--muted)]">{status ?? "No waveform envelopes recorded for this result."}</p>;
  const fields = waveform.event;
  const shape = record(waveform.definition).shape;

  return <div className="space-y-3">
    <label className="flex flex-wrap items-center gap-2 text-xs text-[var(--muted)]">
      Envelope
      <select aria-label="Recorded waveform envelope" value={chosen ?? ""}
        className="max-w-full min-w-0 rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1 text-[var(--text)]"
        onChange={change => setChosen(change.currentTarget.value === "" ? undefined : Number(change.currentTarget.value))}>
        <option value="">Follow selected instruction</option>
        {waveforms.map((entry, index) => <option key={entry.index} value={index}>
          {String(entry.event.kind ?? "Pulse")} #{entry.index} · line {formatValue(entry.event.line)}{entry.loopBody ? " · loop body" : ""}
        </option>)}
      </select>
    </label>
    <dl className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-4">
      {[
        ["Shape", formatValue(shape)],
        ["Carrier", scalar(fields.frequency_hz) !== undefined ? `${formatValue(Number(fields.frequency_hz) / 1e6)} MHz` : "—"],
        ["Phase", scalar(fields.phase_rad) !== undefined ? `${formatValue(fields.phase_rad)} rad` : "—"],
        ["Sample rate", waveform.rate !== undefined ? `${formatValue(waveform.rate)} GSa/s` : "—"],
      ].map(([key, value]) => <div key={key}><dt className="text-[var(--muted)]">{key}</dt><dd className="break-words font-mono">{value}</dd></div>)}
    </dl>
    {waveform.i.length || waveform.q.length ? <WaveformCanvas key={waveform.index} waveform={waveform} /> :
      <p className="text-xs text-[var(--muted)]">The export contains a waveform definition. Sample data is unavailable.</p>}
    <details className="rounded border border-[var(--border)] px-2 py-1.5 text-xs text-[var(--muted)]">
      <summary className="cursor-pointer">Waveform definition</summary>
      <pre className="mt-1 max-h-52 overflow-auto text-[10px]">{JSON.stringify(waveform.definition, null, 2)}</pre>
    </details>
  </div>;
}
