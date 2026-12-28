// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useId, useState } from "react";
import { validateRabiResponseCurve } from "../../pulse/browser/gaussianArea";
import { parseVisualChannels } from "../topology/workspaceHardware";

const field = "min-w-0 rounded-md border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5 text-xs text-[var(--text)]";
const button = "rounded-md border border-[var(--border)] px-2.5 py-1.5 text-xs font-medium disabled:opacity-50";

function record(value: unknown): Record<string, unknown> | undefined {
  if (value && typeof value === "object" && !Array.isArray(value)) return value as Record<string, unknown>;
}

function driveCarriers(text: string) {
  try {
    return parseVisualChannels(JSON.parse(text))
      .filter(channel => channel.kind === "drive" && !channel.targetLine)
      .flatMap(channel => channel.carriers ?? []);
  } catch {
    return [];
  }
}

function curveText(value: unknown) {
  if (!Array.isArray(value)) return "";
  return value.map(point => Array.isArray(point) ? point.join(", ") : String(point)).join("\n");
}

function readCurve(text: string) {
  const rows = text.trim().split(/\r?\n/).filter(row => row.trim());
  const samples = rows.map((row) => row.trim().split(/\s*,\s*|\s+/)
    .map(value => value !== "" ? Number(value) : NaN));
  return validateRabiResponseCurve(samples);
}

function ResponsePlot({ points }: { points: ReturnType<typeof validateRabiResponseCurve> }) {
  const max = points[points.length - 1];
  const coordinates = points.map(([amplitude, rate]) => [14 + amplitude / max[0] * 284, 96 - rate / (max[1] || 1) * 84]);
  return <figure className="min-w-0 rounded-md border border-[var(--border)] bg-[var(--bg)] p-2 text-xs text-[var(--muted)]">
    <figcaption className="flex flex-wrap justify-between gap-x-3">
      <span>Rabi rate (rad/ns)</span><span>{max[1].toPrecision(4)} max</span>
    </figcaption>
    <svg aria-hidden="true" viewBox="0 0 310 108" className="h-28 w-full">
      <path d="M14 12V96H298" fill="none" className="stroke-[var(--border)]" />
      <polyline points={coordinates.map(point => point.join(",")).join(" ")} fill="none"
        className="stroke-[var(--accent)]" strokeWidth="2" />
      {coordinates.map(([x, y], index) => <circle key={index} cx={x} cy={y} r="2.5" className="fill-[var(--accent)]" />)}
    </svg>
    <div className="flex justify-between gap-3"><span>0</span><span>Amplitude</span><span>{max[0].toPrecision(4)}</span></div>
  </figure>;
}

export default function MeasuredDriveFields({ value, sourceText = "", physicalCarrier, disabled = false, onChange, onPending }: {
  value: unknown;
  sourceText?: string;
  physicalCarrier?: number;
  disabled?: boolean;
  onChange: (value: Record<string, unknown> | undefined) => void | Promise<void>;
  onPending?: (pending: boolean) => void;
}) {
  const suggestions = useId();
  const drives = record(value);
  const saved = Object.entries(drives ?? {}).filter(([, drive]) => record(drive)?.response_curve !== undefined).map(([id]) => id);
  const known = [...new Set([...driveCarriers(sourceText).map(String), ...saved])].sort((a, b) => Number(a) - Number(b));
  const [carrier, setCarrier] = useState<string | null>(null);
  const [draft, setDraft] = useState<{ points: string; peak: string } | null>(null);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState("");
  const id = physicalCarrier === undefined ? carrier ?? known[0] ?? "0" : String(physicalCarrier);
  const current = drives && Object.prototype.hasOwnProperty.call(drives, id) ? record(drives[id]) : undefined;
  const currentPoints = curveText(current?.response_curve);
  const currentPeak = typeof current?.peak_amplitude === "number" ? String(current.peak_amplitude) : "";
  const text = draft?.points ?? currentPoints;
  const peakText = draft?.peak ?? currentPeak;
  const carrierValid = /^(0|[1-9]\d*)$/.test(id) && Number(id) <= 2147483647;
  const peak = peakText.trim() ? Number(peakText) : undefined;
  let curve: ReturnType<typeof validateRabiResponseCurve> | undefined;
  let error = "";
  if (text.trim()) {
    try {
      curve = readCurve(text);
      if (peak !== undefined && (!Number.isFinite(peak) || peak <= 0 || peak > curve[curve.length - 1][0])) {
        error = "The calibrated peak must be positive and within the measured amplitudes.";
      }
    } catch (reason) {
      error = reason instanceof Error ? reason.message : String(reason);
    }
  }

  function reset() {
    setDraft(null);
    onPending?.(false);
  }

  function update(points: string, amplitude: string) {
    const pending = points !== currentPoints || amplitude !== currentPeak;
    setDraft(pending ? { points, peak: amplitude } : null);
    setSaveError("");
    onPending?.(pending);
  }

  async function apply(remove: boolean) {
    if (!carrierValid || (!remove && (!curve || error))) return;
    const next = { ...current };
    if (remove) delete next.response_curve;
    else {
      next.response_curve = curve;
      if (peak === undefined) delete next.peak_amplitude;
      else next.peak_amplitude = peak;
    }
    const updated = { ...drives };
    if (Object.keys(next).length) updated[id] = next;
    else delete updated[id];
    setSaveError("");
    setSaving(true);
    try {
      await onChange(Object.keys(updated).length ? updated : undefined);
      reset();
    } catch (reason) {
      setSaveError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setSaving(false);
    }
  }

  return <details className="rounded-md border border-[var(--border)]">
    <summary className="cursor-pointer px-3 py-2 text-xs font-semibold">
      Measured Rabi response{physicalCarrier === undefined
        ? saved.length > 0 && <span className="ml-2 font-normal text-[var(--muted)]">{saved.map(id => `q${id}`).join(", ")}</span>
        : ` · q${id}`}
    </summary>
    <fieldset disabled={disabled || saving || (value !== undefined && !drives)} className="min-w-0 space-y-2 border-t border-[var(--border)] p-3">
      <p className="text-xs text-[var(--muted)]">Use a measured curve for Gaussian rotations on a carrier’s default drive. Enter amplitude and Rabi rate in rad/ns, one pair per line, starting at 0, 0.</p>
      {physicalCarrier === undefined && <label className="flex flex-col gap-1 text-xs text-[var(--muted)]">
        Physical carrier ID
        <input className={field + " w-32"} list={suggestions} inputMode="numeric" value={id} disabled={draft !== null}
          onChange={event => setCarrier(event.target.value)} />
        <datalist id={suggestions}>{known.map(value => <option key={value} value={value} label={`q${value}`} />)}</datalist>
      </label>}
      <div className="grid min-w-0 gap-2 sm:grid-cols-2">
        <label className="flex min-w-0 flex-col gap-1 text-xs text-[var(--muted)]">
          Measured samples
          <textarea className={field + " font-mono"} value={text} rows={5} placeholder={"0, 0\n0.1, 0.08\n0.2, 0.14"}
            onChange={event => update(event.target.value, peakText)} spellCheck={false} />
        </label>
        {curve && <ResponsePlot points={curve} />}
      </div>
      <label className="flex max-w-xs flex-col gap-1 text-xs text-[var(--muted)]">
        Calibrated peak amplitude (automatic duration)
        <input className={field} type="number" min="0" step="any" value={peakText}
          onChange={event => update(text, event.target.value)} />
      </label>
      {error && <p role="status" className="text-xs text-[var(--danger)]">{error}</p>}
      {saveError && <p role="alert" className="text-xs text-[var(--danger)]">{saveError}</p>}
      {!carrierValid && <p role="status" className="text-xs text-[var(--danger)]">Enter a nonnegative physical carrier ID.</p>}
      <div className="flex flex-wrap gap-2">
        <button type="button" className={button} disabled={!draft || !curve || !!error || !carrierValid}
          onClick={() => void apply(false)}>{physicalCarrier === undefined ? "Apply curve" : "Save curve to experiment"}</button>
        {draft && <button type="button" className={button} onClick={reset}>Discard curve edits</button>}
        {current?.response_curve !== undefined &&
          <button type="button" className={button} disabled={!!draft} onClick={() => void apply(true)}>Remove curve</button>}
      </div>
    </fieldset>
  </details>;
}
