// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState } from "react";
import type { RecordedArtifact } from "../components/controller/recordedTypes";
import { analyzeQecReadouts, recordedReadoutChange } from "./recordedQecReadouts";
import { rpc } from "./rpc";

const muted = "text-[var(--muted)]";
const field = "h-8 rounded border border-[var(--border)] bg-[var(--bg)] px-2 text-xs text-[var(--text)]";

function observed(value: number | undefined) {
  if (value === undefined) return "—";
  if (value === -1) return "Skipped";
  return value > 1 ? `Level ${value}` : value;
}

function ReadoutComparison({ result }: { result: ReturnType<typeof analyzeQecReadouts> }) {
  const [transition, setTransition] = useState(0);
  const [shot, setShot] = useState("1");
  const selected = result.records[Number(shot) - 1];
  const excluded = result.records.length - result.completeShots;

  return <div className="space-y-2">
    <p className={muted}>
      {result.code.experiment} · {result.completeShots.toLocaleString()} complete binary shots
      {excluded > 0 && ` · ${excluded.toLocaleString()} skipped or nonbinary`}
    </p>
    <div className="flex flex-wrap items-baseline gap-3">
      <label className="flex flex-wrap items-baseline gap-2">Compare rounds
        <select className={field} value={transition} onChange={event => setTransition(Number(event.currentTarget.value))}>
          {result.changeCounts.map((_, index) => <option value={index} key={index}>{index + 1} → {index + 2}</option>)}
        </select>
      </label>
      <label className="flex flex-wrap items-baseline gap-2">Recorded shot
        <input className={`${field} w-24`} type="number" min={1} max={result.records.length} step={1}
          value={shot} onChange={event => setShot(event.currentTarget.value)} />
      </label>
    </div>
    <div className="overflow-x-auto rounded border border-[var(--border)] bg-[var(--bg)]">
      <table aria-label="Recorded QEC detector changes" className="w-full text-left tabular-nums">
        <thead><tr className={muted}>
          {["Check", "Prior level", "Next level", "Shot change", "Total changes"].map(label =>
            <th key={label} scope="col" className="px-1.5 py-1.5 font-medium sm:px-2">{label}</th>)}
        </tr></thead>
        <tbody>{result.code.checks.map((check, index) => {
          const prior = selected?.[result.rounds[transition][index]];
          const next = selected?.[result.rounds[transition + 1][index]];
          const change = prior === undefined || next === undefined ? undefined : recordedReadoutChange(prior, next);
          return <tr key={check.id} className="border-t border-[var(--border)] font-mono">
            <th scope="row" className="px-1.5 py-1 font-normal sm:px-2">{check.id}</th>
            <td className="px-1.5 py-1 sm:px-2">{observed(prior)}</td>
            <td className="px-1.5 py-1 sm:px-2">{observed(next)}</td>
            <td className={`px-1.5 py-1 sm:px-2 ${change === 1 ? "text-[var(--accent)]" : ""}`}>{change ?? "—"}</td>
            <td className="px-1.5 py-1 sm:px-2">{result.completeShots ? result.changeCounts[transition][index].toLocaleString() : "—"}</td>
          </tr>;
        })}</tbody>
      </table>
    </div>
    {!selected && <p role="status" className={muted}>Choose a shot from 1 to {result.records.length.toLocaleString()}.</p>}
  </div>;
}

export default function RecordedDetectorRounds({ run, point, mapping, hasShots, pointMeasurements }: {
  run: string; point: number; mapping: unknown; hasShots: boolean; pointMeasurements?: unknown;
}) {
  const [state, setState] = useState<{ result?: ReturnType<typeof analyzeQecReadouts>; error?: string }>();
  useEffect(() => {
    if (!hasShots) return;
    let current = true;
    rpc<RecordedArtifact>("read_artifact", { id: run, name: "shot_records", index: point }).then(artifact => {
      if (!current) return;
      if (artifact.encoding !== "utf-8") throw new Error("Use the shot artifact download for this point.");
      setState({ result: analyzeQecReadouts(mapping, artifact.text, pointMeasurements) });
    }).catch(error => {
      if (current) setState({ error: error instanceof Error ? error.message : String(error) });
    });
    return () => { current = false; };
  }, [hasShots, mapping, point, pointMeasurements, run]);

  return <section aria-label="Recorded QEC readouts" className="space-y-2 border-t border-[var(--border)] pt-3 text-xs">
    <h3 className="font-semibold">Recorded detector changes</h3>
    {!hasShots ? <p className={muted}>This point has no retained shot records.</p>
      : state?.error ? <p role="status" className={muted}>{state.error}</p>
      : state?.result ? <ReadoutComparison result={state.result} />
      : <p role="status" className={muted}>Reading captured shots…</p>}
  </section>;
}
