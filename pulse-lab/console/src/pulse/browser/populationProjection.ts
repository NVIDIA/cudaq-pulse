// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export interface PopulationProjection {
  modes?: number[];
  level_counts?: number[];
  population_qudit?: number;
  population_level?: number;
}

export function carrierPopulation(populations: number[] | undefined, options: PopulationProjection): number {
  const modes = Array.isArray(options.modes) ? options.modes : [];
  const counts = Array.isArray(options.level_counts) ? options.level_counts : [];
  const active = options.population_qudit;
  const axis = active === undefined ? -1 : modes.indexOf(active);
  const level = options.population_level ?? 1;
  const dimensions = modes.map(mode => counts[mode]);
  if (axis < 0 || new Set(modes).size !== modes.length ||
      modes.some(mode => !Number.isSafeInteger(mode) || mode < 0) ||
      dimensions.some(count => !Number.isSafeInteger(count) || count <= 0) ||
      !Number.isSafeInteger(level) || level < 0 || level >= dimensions[axis]) {
    throw new Error("The recorded population needs a carrier and level in its simulation register.");
  }
  const size = dimensions.reduce((product, count) => product * count, 1);
  if (!Array.isArray(populations) || populations.length !== size || populations.some(value => !Number.isFinite(value))) {
    throw new Error("The runtime returned a population basis that differs from the recorded simulation register.");
  }
  const stride = dimensions.slice(0, axis).reduce((product, count) => product * count, 1);
  return populations.reduce((population, value, index) =>
    Math.floor(index / stride) % dimensions[axis] === level ? population + value : population, 0);
}
