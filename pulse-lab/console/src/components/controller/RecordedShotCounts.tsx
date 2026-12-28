// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useMemo, useState } from "react";
import { record, type RecordedArtifact } from "./recordedTypes";

const PAGE_SIZE = 25;
const percent = new Intl.NumberFormat("en-US", { style: "percent", maximumSignificantDigits: 5 });
const button = "rounded border border-[var(--border)] px-2 py-1 hover:border-[var(--accent)] disabled:opacity-40";

export function summarizeShots(payload: unknown) {
  const records = Array.isArray(payload) ? payload : record(payload).records;
  if (!Array.isArray(records)) return undefined;
  const grouped = new Map<string, { levels: number[]; count: number }>();
  for (const shot of records) {
    if (!Array.isArray(shot) || !shot.every(level => typeof level === "number" && Number.isSafeInteger(level))) return undefined;
    const key = JSON.stringify(shot);
    const existing = grouped.get(key);
    if (existing) existing.count += 1;
    else grouped.set(key, { levels: shot, count: 1 });
  }
  return { total: records.length, outcomes: [...grouped.entries()].sort(([, left], [, right]) => right.count - left.count) };
}

export default function RecordedShotCounts({ artifact, loading, error }: {
  artifact?: RecordedArtifact;
  loading: boolean;
  error?: string;
}) {
  const [page, setPage] = useState(0);
  const summary = useMemo(() => {
    if (artifact?.encoding !== "utf-8") return undefined;
    try { return summarizeShots(JSON.parse(artifact.text)); }
    catch { return undefined; }
  }, [artifact]);
  if (error) return <p role="alert" className="break-words text-rose-400">Could not read shot records. {error}</p>;
  if (loading) return <p role="status" className="text-[var(--muted)]">Loading retained shots…</p>;
  if (!summary) return <p className="text-[var(--muted)]">Use the shot artifact download to inspect this export.</p>;
  if (!summary.total) return <p className="text-[var(--muted)]">The artifact contains no shot records.</p>;

  const pageCount = Math.ceil(summary.outcomes.length / PAGE_SIZE);
  const current = Math.min(page, pageCount - 1);
  const start = current * PAGE_SIZE;
  const outcomes = summary.outcomes.slice(start, start + PAGE_SIZE);

  return (
    <div className="space-y-2">
      <p className="text-[var(--muted)]">{summary.total.toLocaleString()} retained shots</p>
      <div className="max-h-64 overflow-auto rounded border border-[var(--border)]" tabIndex={0} role="region" aria-label="Shot outcomes">
        <table aria-label="Recorded shot counts" className="w-full text-left">
          <thead className="sticky top-0 bg-[var(--panel)] text-[var(--muted)]">
            <tr><th scope="col" className="px-2 py-1.5">Readout levels</th><th scope="col" className="px-2 py-1.5 text-right">Count</th><th scope="col" className="px-2 py-1.5 text-right">Share</th></tr>
          </thead>
          <tbody>{outcomes.map(([key, { levels, count }]) => (
            <tr key={key} className="border-t border-[var(--border)] font-mono tabular-nums">
              <td className="break-words px-2 py-1">{levels.length ? levels.join(" → ") : "No readouts"}</td>
              <td className="whitespace-nowrap px-2 py-1 text-right">{count.toLocaleString()}</td>
              <td className="whitespace-nowrap px-2 py-1 text-right">{percent.format(count / summary.total)}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      {pageCount > 1 && <div className="flex flex-wrap items-center justify-between gap-2">
        <button type="button" className={button} onClick={() => setPage(current - 1)} disabled={current === 0}>Previous outcomes</button>
        <span>{start + 1}–{start + outcomes.length} of {summary.outcomes.length}</span>
        <button type="button" className={button} onClick={() => setPage(current + 1)} disabled={current + 1 === pageCount}>Next outcomes</button>
      </div>}
    </div>
  );
}
