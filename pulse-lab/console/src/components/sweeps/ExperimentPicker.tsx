// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { RecipeSummary } from "./sweepData";

export default function ExperimentPicker({ recipes, path, busy, onChoose, label = "Experiment", placeholder = "Choose an experiment" }: {
  recipes: RecipeSummary[];
  path?: string;
  busy: boolean;
  onChoose: (path: string) => void;
  label?: string;
  placeholder?: string;
}) {
  if (!recipes.length) return null;
  const selected = recipes.find(item => item.path === path);
  const names = new Map<string, number>();
  for (const { name } of recipes) names.set(name, (names.get(name) ?? 0) + 1);

  return <label className="grid min-w-0 gap-1 text-xs text-[var(--pl-fg-muted)]">
    <span>{label}</span>
    <select className="w-full min-w-0 rounded-[var(--pl-radius-md)] border border-[var(--pl-line-input)] bg-[var(--pl-surface-1)] px-2 py-1.5 text-xs text-[var(--pl-fg)]"
      value={selected?.path ?? ""} disabled={busy} onChange={event => onChoose(event.currentTarget.value)}>
      {!selected && <option value="" disabled>{busy ? "Loading…" : placeholder}</option>}
      {recipes.map(item => <option key={item.path} value={item.path}>
        {names.get(item.name) === 1 ? item.name : `${item.name} · ${item.path}`}
      </option>)}
    </select>
  </label>;
}
