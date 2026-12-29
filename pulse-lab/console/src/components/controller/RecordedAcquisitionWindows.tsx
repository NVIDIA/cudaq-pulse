// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useMemo } from "react";
import { formatValue, record, type RecordedArtifact } from "./recordedTypes";
import { browserRuntime } from "../../pulse/runtimeMode";

interface WindowRound { trips: number; shift_cycles: number | null }
interface WindowRow { qudit: number | null; end_cycles: number; input_end_cycles?: number; rounds: WindowRound[] }

function count(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
}

function readWindows(artifact?: RecordedArtifact) {
  if (artifact?.encoding !== "utf-8") return;
  try {
    const { format, clock_ghz, windows, acquisition_end_cycles, raw_shot_duration_ns } = record(JSON.parse(artifact.text));
    if (format !== "pulse-lab.acquisition-windows/1" || typeof clock_ghz !== "number" ||
        !Number.isFinite(clock_ghz) || clock_ghz <= 0 || !Array.isArray(windows)) return;
    const rows: WindowRow[] = [];
    for (const raw of windows) {
      const { qudit, end_cycles, input_end_cycles, rounds } = record(raw);
      if ((qudit !== null && !count(qudit)) || !count(end_cycles) || !Array.isArray(rounds)) return;
      const parsed: WindowRound[] = [];
      for (const item of rounds) {
        const { trips, shift_cycles } = record(item);
        if (!count(trips) || (shift_cycles !== null && (typeof shift_cycles !== "number" || !Number.isSafeInteger(shift_cycles)))) return;
        parsed.push({ trips, shift_cycles });
      }
      rows.push({ qudit, end_cycles,
        input_end_cycles: count(input_end_cycles) && input_end_cycles >= end_cycles ? input_end_cycles : undefined,
        rounds: parsed });
    }
    return { clock: clock_ghz, rows,
      acquisitionEnd: count(acquisition_end_cycles) ? acquisition_end_cycles : undefined,
      rawShot: typeof raw_shot_duration_ns === "number" && Number.isFinite(raw_shot_duration_ns) && raw_shot_duration_ns >= 0
        ? raw_shot_duration_ns : undefined };
  } catch { /* The raw artifact remains available to download. */ }
}

export default function RecordedAcquisitionWindows({ artifact, download, loading, error }: {
  artifact?: RecordedArtifact; download?: string; loading: boolean; error?: string;
}) {
  const data = useMemo(() => readWindows(artifact), [artifact]);
  const showRounds = data?.rows.some(row => row.rounds.length > 0);
  const showInput = data?.rows.some(row => row.input_end_cycles !== undefined);
  const shown = data?.rows.slice(0, 64) ?? [];
  const cell = "px-2 py-1.5 align-top";
  const timing = (cycles: number, clock: number) => `${cycles.toLocaleString()} cycles · ${formatValue(cycles / clock)} ns`;
  return <section aria-label="Scheduled acquisition windows" className="space-y-2 text-xs">
    <div className="flex flex-wrap items-baseline justify-between gap-2">
      <h3 className="font-semibold">Acquisition windows</h3>
      {download && <a className="text-[var(--accent)] underline underline-offset-2" href={download}
        download={browserRuntime ? undefined : true}>Download acquisition windows</a>}
    </div>
    {error ? <p role="alert" className="break-words text-[var(--danger)]">Could not read acquisition windows. {error}</p> :
      loading ? <p role="status" className="text-[var(--muted)]">Loading scheduled windows…</p> :
      !data ? <p className="text-[var(--muted)]">Open the acquisition artifact to inspect its windows.</p> :
      !shown.length ? <p className="text-[var(--muted)]">No acquisition windows were retained.</p> : <>
        {(data.acquisitionEnd !== undefined || data.rawShot !== undefined) && <dl className="flex flex-wrap gap-x-5 gap-y-1 text-[var(--muted)]">
          {data.acquisitionEnd !== undefined && <div className="flex gap-2">
            <dt>Acquisition complete</dt><dd className="font-mono tabular-nums">{timing(data.acquisitionEnd, data.clock)}</dd>
          </div>}
          {data.rawShot !== undefined && <div className="flex gap-2">
            <dt>Raw shot duration</dt><dd className="font-mono tabular-nums">{formatValue(data.rawShot)} ns</dd>
          </div>}
        </dl>}
        {showRounds && <p className="text-[var(--muted)]">Window ends refer to the first round. Loop shifts are listed from outermost to innermost.</p>}
        <div className="max-h-56 overflow-auto rounded border border-[var(--border)]">
          <table className="w-full text-left font-mono tabular-nums">
            <thead><tr className="border-b border-[var(--border)] text-[var(--muted)]">
              <th className={cell} scope="col">Window</th><th className={cell} scope="col">Qudit</th>
              <th className={cell} scope="col">Window end</th>{showInput && <th className={cell} scope="col">Input window end</th>}
              {showRounds && <th className={cell} scope="col">Retained loops</th>}
            </tr></thead>
            <tbody>{shown.map((row, index) => <tr key={index} className="border-b border-[var(--border)] last:border-b-0">
              <th className={cell} scope="row">{index + 1}</th><td className={cell}>{row.qudit ?? "Unplaced"}</td>
              <td className={cell}>{timing(row.end_cycles, data.clock)}</td>
              {showInput && <td className={cell}>{row.input_end_cycles === undefined ? "—" : timing(row.input_end_cycles, data.clock)}</td>}
              {showRounds && <td className={cell}>{row.rounds.length ? <ul>{row.rounds.map((round, level) =>
                <li key={level}>{round.trips.toLocaleString()} trips · {round.shift_cycles === null ? "Shift unavailable" :
                  `${round.shift_cycles >= 0 ? "+" : ""}${round.shift_cycles.toLocaleString()} cycles/round`}</li>)}</ul> : "—"}</td>}
            </tr>)}</tbody>
          </table>
        </div>
        {shown.length < data.rows.length && <p className="text-[var(--muted)]">Showing {shown.length} of {data.rows.length.toLocaleString()} windows.</p>}
      </>}
  </section>;
}
