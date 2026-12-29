// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export interface SimulationMode {
  id: number;
  label: string;
  levels?: number;
  thermalPopulation?: number;
  t1Ns?: number;
  t2Ns?: number;
  anharmonicityHz?: number;
}

export interface SimulationModel {
  modes: SimulationMode[];
  populationIndex: number;
  populationMode?: number;
  stepNs?: number;
}

function natural(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
}

function physicalValue(values: unknown, id: number) {
  const value = Array.isArray(values) ? values[id] : undefined;
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

export function capturedSimulationModel(
  options: Record<string, unknown>,
  labels: ReadonlyMap<number, string>,
): SimulationModel {
  const ids = Array.isArray(options.modes) && options.modes.every(natural) ? options.modes : [];
  return {
    modes: ids.map(id => ({
      id, label: labels.get(id) ?? `Qudit ${id}`,
      levels: physicalValue(options.level_counts, id),
      thermalPopulation: physicalValue(options.thermal_populations, id),
      t1Ns: physicalValue(options.t1_ns, id),
      t2Ns: physicalValue(options.t2_ns, id),
      anharmonicityHz: physicalValue(options.anharmonicity_hz, id),
    })),
    populationIndex: natural(options.population_level) ? options.population_level : 1,
    ...(natural(options.population_qudit) && { populationMode: options.population_qudit }),
    ...(typeof options.dt_ns === "number" && Number.isFinite(options.dt_ns) && { stepNs: options.dt_ns }),
  };
}

function observedMode(model: SimulationModel) {
  return model.populationMode === undefined
    ? (model.modes.length === 1 ? model.modes[0] : undefined)
    : model.modes.find(row => row.id === model.populationMode);
}

function populationIdentity(model: SimulationModel): string | undefined {
  const mode = observedMode(model);
  if (mode) return JSON.stringify(["level", mode.id, model.populationIndex]);
  if (model.populationMode !== undefined || model.modes.length < 2 ||
      model.modes.some(({ levels }) => !levels || !natural(levels))) return;
  // A flattened basis index denotes a different state when mode order or
  // the modeled level counts change.
  return JSON.stringify(["basis", model.populationIndex, model.modes.map(({ id, levels }) => [id, levels])]);
}

export function hasComparablePopulation(first: SimulationModel, second: SimulationModel) {
  const identity = populationIdentity(first);
  return identity !== undefined && identity === populationIdentity(second);
}

export function recordedMetricLabel(metric: string, model?: SimulationModel) {
  if (metric !== "population" || !model) return metric;
  const mode = observedMode(model);
  return mode ? `${mode.label} |${model.populationIndex}⟩ population` : `Basis state ${model.populationIndex} population`;
}

/** The engine stores the first captured simulation mode in the fastest varying basis index. */
export function modePopulations(model: SimulationModel, populations: number[] | undefined, id: number) {
  const dimensions = model.modes.map(mode => mode.levels ?? 0);
  const axis = model.modes.findIndex(mode => mode.id === id);
  if (axis < 0 || !dimensions.every(value => natural(value) && value > 0) ||
      !populations || populations.length !== dimensions.reduce((a, b) => a * b, 1) ||
      !populations.every(Number.isFinite)) return;
  const levels = dimensions[axis];
  const stride = dimensions.slice(0, axis).reduce((a, b) => a * b, 1);
  const totals = Array<number>(levels).fill(0);
  for (let index = 0; index < populations.length; index++) {
    totals[Math.floor(index / stride) % levels] += populations[index];
  }
  return totals;
}
