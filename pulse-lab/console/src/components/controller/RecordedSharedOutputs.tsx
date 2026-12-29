// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useState } from "react";
import { formatValue, type RecordedSharedOutput } from "./recordedTypes";

const pageSize = 100;
const pageButton = "rounded border border-[var(--border)] px-2 py-1 text-xs hover:border-[var(--accent)] disabled:opacity-40";

function Output({ output }: { output: RecordedSharedOutput }) {
  const [page, setPage] = useState(0);
  const qudits = output.qudits.map(qudit => `q${qudit}`).join(", ");
  const pageCount = Math.ceil(output.tones.length / pageSize);
  const tones = output.tones.slice(page * pageSize, (page + 1) * pageSize);

  return <div className="space-y-1.5">
    <div className="flex flex-wrap items-baseline gap-x-3 text-xs">
      <span className="min-w-0 break-words font-mono">{qudits}</span>
      <span className="text-[var(--muted)]">Up to {output.toneCapacity} {output.toneCapacity === 1 ? "tone" : "tones"} at once</span>
    </div>
    {tones.length > 0 ? <div className="max-h-56 overflow-auto rounded border border-[var(--border)] bg-[var(--bg)]">
      <table aria-label={`Tone slots for ${qudits}`} className="w-full text-left font-mono text-[10px]">
        <thead className="sticky top-0 bg-[var(--panel)] text-[var(--muted)]">
          <tr>{["Export instruction", "Qudit", "Logical line", "Tone slot", "Start (cycles)", "Duration (cycles)"].map(label =>
            <th key={label} scope="col" className="px-1 py-1.5 sm:px-2">{label}</th>)}</tr>
        </thead>
        <tbody>{tones.map(tone => <tr key={tone.eventIndex}>
          <td className="break-words px-1 py-1 sm:px-2">#{tone.eventIndex} {tone.instruction}</td>
          <td className="px-1 py-1 sm:px-2">q{tone.qudit}</td>
          <td className="px-1 py-1 sm:px-2">{tone.logicalLine}</td>
          <td className="px-1 py-1 sm:px-2">{tone.slot}</td>
          <td className="px-1 py-1 sm:px-2">{formatValue(tone.startCycles)}</td>
          <td className="px-1 py-1 sm:px-2">{formatValue(tone.durationCycles)}</td>
        </tr>)}</tbody>
      </table>
    </div> : <p className="text-xs text-[var(--muted)]">No tone slots recorded.</p>}
    {pageCount > 1 && <div className="flex items-center justify-between gap-2 text-xs text-[var(--muted)]">
      <button type="button" className={pageButton} disabled={page === 0} onClick={() => setPage(page - 1)}>Previous tone page</button>
      <span>{page + 1} / {pageCount}</span>
      <button type="button" className={pageButton} disabled={page + 1 === pageCount} onClick={() => setPage(page + 1)}>Next tone page</button>
    </div>}
  </div>;
}

export default function RecordedSharedOutputs({ outputs, role }: { outputs: RecordedSharedOutput[]; role: "drive" | "readout" }) {
  if (!outputs.length) return null;
  return <section aria-label={`Recorded shared ${role} outputs`} className="space-y-3 border-t border-[var(--border)] pt-3">
    <h3 className="text-xs font-semibold">Shared {role} outputs</h3>
    {outputs.map(output => <Output output={output} key={`${output.qudits.join(",")}:${output.toneCapacity}`} />)}
  </section>;
}
