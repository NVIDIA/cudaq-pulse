// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useState } from "react";
import { modePopulations, recordedMetricLabel, type SimulationModel } from "../../pulse/simulationModel";
import { formatValue } from "./recordedTypes";

function withUnit(value: number | undefined, scale: number, unit: string) {
  return value === undefined ? "—" : `${formatValue(value / scale)} ${unit}`;
}

export default function RecordedSimulationModel({ model, populations, hasDensityMatrix }: {
  model: SimulationModel; populations?: number[]; hasDensityMatrix: boolean;
}) {
  const [chosen, setChosen] = useState<number>();
  const mode = model.modes.find(item => item.id === (chosen ?? model.populationMode)) ?? model.modes[0];
  const values = mode ? modePopulations(model, populations, mode.id) : populations;
  const probability = recordedMetricLabel("population", model);
  return <details className="space-y-2 border-t border-[var(--pl-line)] pt-2 text-xs">
    <summary className="cursor-pointer font-semibold">Recorded simulation model</summary>
    <p className="break-words text-[var(--pl-fg-muted)]">
      The sweep plots {probability}. These settings were captured when the run started.
      {model.stepNs !== undefined && ` Integration step ${formatValue(model.stepNs)} ns.`}
    </p>
    {model.modes.length > 1 && <label className="flex flex-wrap items-center gap-2">
      Physical mode
      <select className="min-w-0 rounded border border-[var(--pl-line)] bg-[var(--pl-surface-2)] px-2 py-1"
        value={mode?.id} onChange={event => setChosen(Number(event.currentTarget.value))}>
        {model.modes.map(item => <option key={item.id} value={item.id}>{item.label} · ID {item.id}</option>)}
      </select>
    </label>}
    {mode && <dl className="grid grid-cols-2 gap-2 sm:grid-cols-3">
      {[
        ["Physical mode", `${mode.label} · ID ${mode.id}`],
        ["Modeled levels", mode.levels ?? "—"],
        ["Thermal population input", withUnit(mode.thermalPopulation, 0.01, "%")],
        ["T1", withUnit(mode.t1Ns, 1000, "µs")],
        ["T2", withUnit(mode.t2Ns, 1000, "µs")],
        ["Anharmonicity", withUnit(mode.anharmonicityHz, 1e6, "MHz")],
      ].map(([label, value]) => <div key={label} className="min-w-0 break-words">
        <dt className="text-[var(--pl-fg-muted)]">{label}</dt>
        <dd className="font-mono">{value}</dd>
      </div>)}
    </dl>}
    {values && values.length > 0 && <div className="space-y-2">
      <h3 className="font-semibold">Final populations at this point</h3>
      <dl className="grid grid-cols-2 gap-2 sm:grid-cols-3">
        {values.map((value, index) => <div key={index} className="min-w-0">
          <dt className="text-[var(--pl-fg-muted)]">{mode ? `|${index}⟩` : `Basis state ${index}`}</dt>
          <dd className="font-mono">{withUnit(value, 0.01, "%")}</dd>
        </div>)}
      </dl>
      {mode && values.length > 2 && <p className="text-[var(--pl-fg-muted)]">
        For a two-level experiment, population in |2⟩ and higher levels is leakage.
      </p>}
    </div>}
    {hasDensityMatrix && <p className="text-[var(--pl-fg-muted)]">The density matrix also records coherences between basis states.</p>}
  </details>;
}
