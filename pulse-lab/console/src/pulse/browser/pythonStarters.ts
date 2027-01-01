// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import transmonRabi from "../../../../examples/starters/transmons/experiments/lattice-rabi-python.lab.json";
import transmonRamsey from "../../../../examples/starters/transmons/experiments/lattice-ramsey-python.lab.json";
import catDisplacement from "../../../../examples/starters/cat-qubits/experiments/storage-displacement-python.lab.json";
import catCancellation from "../../../../examples/starters/cat-qubits/experiments/displacement-cancellation-python.lab.json";
import rydbergRabi from "../../../../examples/starters/neutral-atoms/experiments/rydberg-rabi-python.lab.json";
import rydbergRamsey from "../../../../examples/starters/neutral-atoms/experiments/rydberg-ramsey-python.lab.json";
import type { Recipe } from "../../components/sweeps/sweepData";

const units = { Hz: 1, kHz: 1e3, MHz: 1e6, GHz: 1e9, rad: 1, "": 1 };
const extraRecipes = Object.entries(import.meta.glob<Recipe>(
  "../../../../examples/starters/*/experiments/*-python.lab.json", { eager: true, import: "default" },
)).flatMap(([path, recipe]) => {
  const family = /\/starters\/([^/]+)\/experiments\//.exec(path)?.[1];
  return family && recipe.routine.source.startsWith("examples/") ? [{ family, recipe }] : [];
});
const exampleDevices = {
  transmons: { device: "devices/surface17-d1-system.json", projection: "transmon" },
  "neutral-atoms": { device: "devices/system.json", projection: "neutral_atom" },
  "cat-qubits": { device: "devices/system.json", projection: "cat" },
} as const;

function starter(recipe: Recipe, device: string, projection: "transmon" | "cat" | "neutral_atom") {
  const { device_profile, metric_level, simulation } = recipe.routine.options ?? {};
  const bindings: Record<string, number> = {};
  for (const axis of recipe.axes) {
    const value = axis.values?.[Math.floor(axis.values.length / 2)] ??
      (typeof axis.start === "number" && typeof axis.stop === "number" ? (axis.start + axis.stop) / 2 : undefined);
    const scale = units[(axis.unit ?? "") as keyof typeof units];
    if (typeof value === "number" && scale !== undefined) bindings[axis.name] = value * scale;
  }
  return {
    device, projection, target: recipe.target, axes: recipe.axes, bindings,
    inventory: typeof device_profile === "string" ? device_profile : undefined,
    metricLevel: typeof metric_level === "number" ? metric_level : 1,
    dt: (simulation as { dt_ns?: number } | undefined)?.dt_ns ?? 0.025,
  };
}

export const pythonStarters = new Map([
  ...[transmonRabi, transmonRamsey].map(recipe =>
    [recipe.routine.source, starter(recipe as Recipe, "devices/surface17-d1-system.json", "transmon")] as const),
  ...[catDisplacement, catCancellation].map(recipe =>
    [recipe.routine.source, starter(recipe as Recipe, "devices/system.json", "cat")] as const),
  ...[rydbergRabi, rydbergRamsey].map(recipe =>
    [recipe.routine.source, starter(recipe as Recipe, "devices/system.json", "neutral_atom")] as const),
  ...extraRecipes.map(({ family, recipe }) => {
    const { device, projection } = exampleDevices[family as keyof typeof exampleDevices];
    return [recipe.routine.source, starter(recipe, device, projection)] as const;
  }),
]);

export function starterPythonExamplePaths(family: string) {
  return extraRecipes.filter(item => item.family === family).map(({ recipe }) => recipe.routine.source);
}
