// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useMemo, useState } from "react";
import type { SweepRun } from "../sweeps/sweepData";
import "./runHistory.css";

type Filter = "all" | "run" | "compile" | "failed";
const FILTERS: Array<[Filter, string]> = [["all", "All"], ["run", "Runs"], ["compile", "Compiles"], ["failed", "Failed"]];
const relative = new Intl.RelativeTimeFormat("en", { numeric: "auto" });

export function relativeTime(iso?: string, now = Date.now()) {
  if (!iso) return "";
  const seconds = (Date.parse(iso) - now) / 1000;
  if (!Number.isFinite(seconds)) return "";
  const units: Array<[Intl.RelativeTimeFormatUnit, number]> = [["day", 86400], ["hour", 3600], ["minute", 60], ["second", 1]];
  const [unit, size] = units.find(([, length]) => Math.abs(seconds) >= length) ?? ["second", 1];
  return relative.format(Math.round(seconds / size), unit);
}

/** Recorded and queued runs with status, progress and age; the newest run is first. */
export default function RunHistory({ runs, selectedId, busy, onChoose }: {
  runs: SweepRun[]; selectedId?: string; busy: boolean; onChoose: (run: SweepRun) => void;
}) {
  const [filter, setFilter] = useState<Filter>("all");
  const [query, setQuery] = useState("");
  const counts = useMemo(() => ({
    all: runs.length,
    run: runs.filter(run => run.action === "run").length,
    compile: runs.filter(run => run.action === "compile").length,
    failed: runs.filter(run => run.status === "failed" || run.status === "interrupted").length,
  }), [runs]);
  const shown = runs.filter(run => (filter === "all" || (filter === "failed" ? run.status === "failed" || run.status === "interrupted" : run.action === filter)) &&
    (!query.trim() || `${run.recipe.name} ${run.id} ${run.recipe_path} ${run.status}`.toLowerCase().includes(query.trim().toLowerCase())));

  if (!runs.length) return <p className="text-xs text-[var(--muted)]">No runs recorded yet.</p>;
  return <div className="pl-history">
    <div className="pl-history__tools">
      <div className="pl-segmented" role="group" aria-label="Filter run history">
        {FILTERS.map(([value, label]) => <button key={value} type="button" aria-pressed={filter === value} onClick={() => setFilter(value)}>
          {label} <span className="pl-history__count">{counts[value]}</span>
        </button>)}
      </div>
      <input type="search" className="pl-history__search" aria-label="Search run history" placeholder="Search runs"
        value={query} onChange={event => setQuery(event.target.value)} />
    </div>
    <ul className="pl-history__list">
      {shown.map(item => {
        const progress = item.point_count ? item.completed_points / item.point_count : 0;
        return <li key={item.id}>
          <button type="button" disabled={busy} aria-pressed={item.id === selectedId} className="pl-history__row" onClick={() => onChoose(item)}>
            <span className="pl-history__name">{item.recipe.name}</span>
            <span className="pl-history__meta font-mono">{item.id.slice(0, 12)} · {item.action} · {item.status}</span>
            <span className="pl-history__aside" aria-hidden="true">
              <span className={`pl-chip pl-chip--${item.status}`}>{item.status}</span>
              <span className="pl-history__time">{relativeTime(item.created_at)}</span>
            </span>
            {item.point_count > 0 && <span className="pl-history__progress" aria-hidden="true">
              <span style={{ width: `${Math.round(progress * 100)}%` }} />
            </span>}
          </button>
        </li>;
      })}
      {!shown.length && <li className="pl-history__none">No runs match this filter.</li>}
    </ul>
  </div>;
}
