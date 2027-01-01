// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useMemo, useState } from "react";
import { formatValue, record, scalar, type RecordedArtifact } from "./recordedTypes";

const branchPageSize = 25;
const muted = "text-[var(--muted)]";
const control = "rounded border border-[var(--border)] px-2 py-1 hover:border-[var(--accent)] disabled:opacity-40";
const artifactLink = "text-[var(--accent)] underline underline-offset-2";
const compactTable = "w-full text-left";
const tableHeader = "sticky top-0 bg-[var(--panel)] text-[var(--muted)]";
const percent = new Intl.NumberFormat("en-US", { style: "percent", maximumSignificantDigits: 5 });

interface ReadoutWindow {
  readout?: number | string;
  qudit?: number | string;
  iteration?: unknown[];
  start?: number;
  end?: number;
}

interface FeedbackCall {
  name: string;
  start?: number;
  inTime?: boolean;
  inputs?: unknown;
  answer?: unknown;
}

interface BranchOutcome {
  levels?: unknown[];
  probability?: number;
  calls: FeedbackCall[];
}

interface MeasurementPreview {
  measurements?: unknown;
  branches?: unknown;
  branch_count?: number;
  record_count?: number;
}

function readoutWindows(value: unknown): ReadoutWindow[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap(item => {
    const window = record(item);
    const readout = typeof window.readout === "string" ? window.readout : scalar(window.readout);
    const qudit = typeof window.qudit === "string" ? window.qudit : scalar(window.qudit);
    const start = scalar(window.start_ns);
    const end = scalar(window.end_ns);
    if (readout === undefined && qudit === undefined && start === undefined && end === undefined) return [];
    return [{ readout, qudit, start, end, iteration: Array.isArray(window.iteration) ? window.iteration : undefined }];
  });
}

function feedbackCalls(value: unknown): FeedbackCall[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap(item => {
    const call = record(item);
    if (typeof call.function !== "string" || !call.function) return [];
    return [{ name: call.function, start: scalar(call.start_ns), inTime: typeof call.in_time === "boolean" ? call.in_time : undefined,
      inputs: call.inputs, answer: call.answer }];
  });
}

function branchOutcomes(value: unknown): BranchOutcome[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap(item => {
    const branch = record(item);
    const levels = Array.isArray(branch.levels) ? branch.levels : undefined;
    const probability = scalar(branch.probability);
    const calls = feedbackCalls(branch.calls);
    if (levels === undefined && probability === undefined && !calls.length) return [];
    return [{ levels, probability, calls }];
  });
}

function readMeasurements(artifact?: RecordedArtifact) {
  if (artifact?.encoding !== "utf-8") return;
  try {
    const payload = record(JSON.parse(artifact.text));
    if (Array.isArray(payload.measurements) && Array.isArray(payload.branches)) {
      const measurements = readoutWindows(payload.measurements);
      const branches = branchOutcomes(payload.branches);
      if (measurements.length === payload.measurements.length && branches.length === payload.branches.length) {
        return { measurements, branches };
      }
    }
  } catch { /* The raw export remains available in Artifacts. */ }
}

function formatLevels(value: unknown) {
  if (!Array.isArray(value)) return "—";
  return value.length ? value.map(formatValue).join(" → ") : "No readouts";
}

function ReadoutWindows({ measurements }: { measurements: ReadoutWindow[] }) {
  if (!measurements.length) return <p className={muted}>No readout windows recorded.</p>;
  return <div className="max-h-56 overflow-auto rounded border border-[var(--border)] bg-[var(--bg)]">
    <table className={compactTable} aria-label="Recorded readout windows">
      <thead className={tableHeader}><tr>{["Window", "Readout", "Qudit", "Iteration", "Start (ns)", "End (ns)"].map(label =>
        <th key={label} scope="col" className="whitespace-nowrap px-2 py-1.5">{label}</th>)}</tr></thead>
      <tbody className="font-mono tabular-nums">
        {measurements.map((measurement, index) => <tr key={index} className="border-t border-[var(--border)]">
          {[index + 1, measurement.readout, measurement.qudit, measurement.iteration, measurement.start, measurement.end].map((value, cell) =>
            <td key={cell} className="whitespace-nowrap px-2 py-1">{formatValue(value)}</td>)}
        </tr>)}
      </tbody>
    </table>
  </div>;
}

function ExternalCalls({ calls }: { calls: FeedbackCall[] }) {
  return <div className="space-y-2">
    <h4 className="font-semibold">External calls</h4>
    {calls.length ? <ol className="space-y-2">
      {calls.map((call, index) => {
        return <li key={index} className="space-y-1 rounded border border-[var(--border)] bg-[var(--bg)] p-2">
          <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
            <span className="break-all font-mono font-medium">{call.name}</span>
            <span className={muted}>{[call.start === undefined ? undefined : `${formatValue(call.start)} ns`,
              call.inTime === true ? "On time" : call.inTime === false ? "Late" : undefined].filter(Boolean).join(" · ")}</span>
          </div>
          <dl className="grid grid-cols-1 gap-2 sm:grid-cols-2">
            {([["Inputs", call.inputs], ["Answer", call.answer]] as const).map(([label, value]) =>
              <div key={label} className="min-w-0">
                <dt className={muted}>{label}</dt>
                <dd className="whitespace-pre-wrap break-all font-mono">{formatValue(value)}</dd>
              </div>)}
          </dl>
        </li>;
      })}
    </ol> : <p className={muted}>No external calls recorded for this branch.</p>}
  </div>;
}

function BranchOutcomes({ branches }: { branches: BranchOutcome[] }) {
  const [page, setPage] = useState(0);
  const [selected, select] = useState<number>();
  const ordered = useMemo(() => branches.map((branch, index) => ({ branch, index }))
    .sort((left, right) => (right.branch.probability ?? -1) - (left.branch.probability ?? -1)), [branches]);
  if (!ordered.length) return <p className={muted}>No branch outcomes recorded.</p>;
  const pageCount = Math.ceil(ordered.length / branchPageSize);
  const current = Math.min(page, pageCount - 1);
  const start = current * branchPageSize;
  const visible = ordered.slice(start, start + branchPageSize);
  const active = visible.find(entry => entry.index === selected) ?? visible[0];
  return <div className="space-y-2">
    <div className="max-h-56 overflow-auto rounded border border-[var(--border)] bg-[var(--bg)]">
      <table className={compactTable} aria-label="Recorded branch outcomes">
        <thead className={tableHeader}><tr>
          <th scope="col" className="px-2 py-1.5">Readout levels</th>
          <th scope="col" className="px-2 py-1.5 text-right">Probability</th>
        </tr></thead>
        <tbody>{visible.map(({ branch, index }) => <tr key={index} className="border-t border-[var(--border)]">
          <td className="px-1 py-1">
            <button type="button" aria-pressed={active.index === index}
              aria-label={`Branch ${index + 1}, ${formatLevels(branch.levels)}`}
              onClick={() => select(index)} className={control + " break-all text-left font-mono aria-pressed:border-[var(--accent)]"}>
              {formatLevels(branch.levels)}
            </button>
          </td>
          <td className="whitespace-nowrap px-2 py-1 text-right font-mono tabular-nums">{branch.probability === undefined ? "—" : percent.format(branch.probability)}</td>
        </tr>)}</tbody>
      </table>
    </div>
    {pageCount > 1 && <div className={`flex flex-wrap items-center justify-between gap-2 ${muted}`}>
      <button type="button" className={control} disabled={current === 0} onClick={() => setPage(current - 1)}>Previous branches</button>
      <span>{start + 1}–{start + visible.length} of {ordered.length}</span>
      <button type="button" className={control} disabled={current === pageCount - 1} onClick={() => setPage(current + 1)}>Next branches</button>
    </div>}
    <ExternalCalls calls={active.branch.calls} />
  </div>;
}

interface Props {
  point?: MeasurementPreview;
  artifact?: RecordedArtifact;
  loading: boolean;
  error?: string;
  download?: string;
  shotsDownload?: string;
}

export default function RecordedMeasurements({ point, artifact, loading, error, download, shotsDownload }: Props) {
  const fromArtifact = useMemo(() => readMeasurements(artifact), [artifact]);
  const measurements = useMemo(() => fromArtifact?.measurements ?? readoutWindows(point?.measurements), [fromArtifact, point?.measurements]);
  const branches = useMemo(() => fromArtifact?.branches ?? branchOutcomes(point?.branches), [fromArtifact, point?.branches]);
  const previewCount = scalar(point?.branch_count);
  const hasPreview = previewCount !== undefined && previewCount > branches.length && branches.length > 0;
  const fallback = artifact?.encoding === "utf-8" && !fromArtifact ? artifact.text : undefined;
  const rawPreview = useMemo(() => !fromArtifact && (point?.measurements != null || point?.branches != null) ?
    JSON.stringify({ measurements: point?.measurements, branches: point?.branches }, null, 2) : undefined,
  [fromArtifact, point?.measurements, point?.branches]);
  const status = error ? `Could not read the measurement artifact: ${error}` :
    loading ? "Loading recorded measurements…" :
      artifact?.encoding === "download" ? "Download the complete measurement artifact to inspect it." :
        artifact && !fromArtifact ? "The artifact has no recognized measurement structure." : undefined;
  const present = measurements.length > 0 || branches.length > 0;

  return <div className="space-y-3 text-xs">
    {(download || shotsDownload || point?.record_count !== undefined) && <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5">
      {download && <a className={artifactLink} href={download} download={browserRuntime ? undefined : true}>Download measurement artifact</a>}
      {shotsDownload && <a className={artifactLink} href={shotsDownload} download={browserRuntime ? undefined : true}>Download shot records</a>}
      {point?.record_count !== undefined && <span className={muted}>{formatValue(point.record_count)} recorded shots</span>}
    </div>}
    {status && <p role={error ? "alert" : "status"} className={`${muted} break-words`}>{status}</p>}
    {hasPreview && <p className={muted}>Showing {branches.length} of {previewCount} recorded branches.</p>}
    {present && <div className="grid min-w-0 grid-cols-1 gap-3 xl:grid-cols-2">
      <div className="min-w-0 space-y-2">
        <h3 className="font-semibold">Readout windows</h3>
        <ReadoutWindows measurements={measurements} />
      </div>
      <div className="min-w-0 space-y-2">
        <h3 className="font-semibold">Branch outcomes</h3>
        <BranchOutcomes branches={branches} />
      </div>
    </div>}
    {!present && !status && <p className={muted}>{rawPreview ? "This readout uses a custom format." : "No measurement or feedback results recorded for this selection."}</p>}
    {rawPreview && <RawReadout title="Raw point readout" text={rawPreview} />}
    {fallback !== undefined && <RawReadout title="Raw measurement artifact" text={fallback} />}
  </div>;
}

function RawReadout({ title, text }: { title: string; text: string }) {
  return <details className="rounded border border-[var(--border)] p-2">
    <summary className="cursor-pointer">{title}</summary>
    <pre className="mt-2 max-h-44 overflow-auto text-[0.6875rem]">{text}</pre>
  </details>;
}
import { browserRuntime } from "../../pulse/runtimeMode";
