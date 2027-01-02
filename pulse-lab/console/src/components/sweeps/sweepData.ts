// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { SimulationModel } from "../../pulse/simulationModel";

export type AxisValue = number | boolean | string;
export type Coordinates = Record<string, AxisValue>;
export type AxisKind = "float" | "integer" | "boolean" | "string";
export type Spacing = "linear" | "log" | "values";

export interface SweepAxis {
  name: string;
  analysis_role?: "drive_amplitude";
  label?: string;
  unit?: string;
  type?: AxisKind;
  spacing?: Spacing;
  start?: AxisValue;
  stop?: AxisValue;
  count?: number;
  values?: AxisValue[];
  samples?: AxisValue[];
}

export interface Recipe {
  name: string;
  target: string;
  backend?: string;
  shots?: number;
  calibration?: string;
  routine: { kind: string; source: string; entry: string; options?: Record<string, unknown> };
  axes: SweepAxis[];
  parameters?: Record<string, unknown>;
}

export function shotsPerPoint(recipe: { shots?: number; backend?: string; routine: Pick<Recipe["routine"], "kind" | "options"> }) {
  const { kind, options } = recipe.routine;
  const adapter = kind === "visual" ? options?.language : kind;
  if ((recipe.backend ?? "simulator") === "simulator" && adapter === "python" && options?.mode !== "protocol") {
    const simulation = options?.simulation as { shots_count?: unknown } | undefined;
    if (typeof simulation?.shots_count === "number") return recipe.shots ?? simulation.shots_count;
  }
  return recipe.shots ?? 1;
}

export interface RecipeSummary {
  path: string;
  name: string;
  kind?: string;
  source?: string;
}

export function requestedSweepRecipe(search: URLSearchParams, starterCalibration?: string) {
  if (starterCalibration && search.get("setup") === "starter" && !search.has("run")) return null;
  return search.get("recipe");
}

export function preferredSweepRecipe(recipes: RecipeSummary[], workspaceDefault?: string, starterCalibration?: string) {
  return recipes.find(recipe => recipe.path === starterCalibration) ??
    recipes.find(recipe => recipe.path === workspaceDefault) ?? recipes[0];
}

export interface RecipeFile {
  path: string;
  revision: string;
  recipe: Recipe;
}

export interface SweepPoint {
  index: number;
  point: Coordinates;
  display_point?: Coordinates;
  metrics: Record<string, unknown>;
  measurements?: unknown;
  simulation_modes?: number[];
  branches?: unknown;
  branch_count?: number;
  record_count?: number;
  artifacts?: Record<string, { size: number }>;
  schedule?: unknown;
}

export interface Execution {
  mode: string;
  backend: string;
  target: string;
  shots: number;
  point_count: number;
  total_shots: number;
  host_environment?: string[];
}

export interface SweepRun {
  id: string;
  status: "queued" | "running" | "succeeded" | "failed" | "cancelled" | "interrupted";
  action: string;
  recipe_path: string;
  recipe_revision: string;
  reproduced_from?: string;
  recipe: Recipe;
  axes?: SweepAxis[];
  execution?: Execution;
  simulation_model?: SimulationModel;
  point_count: number;
  completed_points: number;
  point_index?: number;
  files?: Record<string, unknown>;
  results?: SweepPoint[];
  error?: string;
  created_at?: string;
}

export interface Comparison {
  matched_points: number;
  points: Array<{ point: Coordinates; delta: Record<string, number> }>;
  population_warning?: string;
}

export interface Fit {
  method: "peak" | "rabi";
  value: AxisValue | null;
  unit?: string;
  peak: number;
  stderr?: number;
  rmse?: number;
  point_index: number;
  fixed?: Coordinates;
  samples?: Array<{ x: number; observed: number; fitted: number }>;
}

export interface Calibration {
  id: string;
  parameter: string;
  status: string;
  target: string;
  backend: string;
  analysis: Fit;
}

export interface HeatmapData {
  data: number[][];
  pointIndices: Array<Array<number | null>>;
  xName: string;
  yName: string;
  xLabel: string;
  yLabel: string;
  xValues: AxisValue[];
  yValues: AxisValue[];
}

export const displayPoint = (point: SweepPoint) => point.display_point ?? point.point;

const amplitudeAxisNames = new Set([
  "amp", "amplitude", "driveamp", "driveamplitude", "drivegain", "rabiamplitude", "rabirate", "rabiratehz",
]);

export function isRabiAmplitudeAxis(axis: SweepAxis | undefined): boolean {
  if (!axis || axis.type === "boolean" || axis.type === "string") return false;
  return axis.analysis_role === "drive_amplitude" || [axis.name, axis.label].some(value =>
    value !== undefined && amplitudeAxisNames.has(value.toLowerCase().replace(/[^a-z0-9]/g, "")));
}

export function axisLabel(axis: SweepAxis) {
  return [axis.label || axis.name, axis.unit && "(" + axis.unit + ")"].filter(Boolean).join(" ");
}

export function formatValue(value: unknown, digits = 6): string {
  if (typeof value === "number") return Number.isFinite(value) ? Number(value.toPrecision(digits)).toString() : "—";
  if (value === undefined || value === null) return "—";
  return typeof value === "object" ? JSON.stringify(value) : String(value);
}

export function axisValues(axis: SweepAxis, points: SweepPoint[]) {
  if (axis.samples?.length) return axis.samples;
  if (axis.values?.length) return axis.values;
  const seen = new Set<AxisValue>();
  const out: AxisValue[] = [];
  const name = axis.name;
  for (let i = 0; i < points.length; i++) {
    const value = displayPoint(points[i])[name];
    if (value !== undefined && !seen.has(value)) {
      seen.add(value);
      out.push(value);
    }
  }
  return out;
}

export function sweepAxes(run: SweepRun | null) {
  return run?.axes ?? run?.recipe.axes ?? [];
}

export function getMetrics(points: SweepPoint[]) {
  const seen = new Set<string>();
  const out: string[] = [];
  for (let i = 0; i < points.length; i++) {
    const metrics = points[i].metrics;
    for (const key in metrics) {
      if (seen.has(key)) continue;
      const value = metrics[key];
      if (typeof value === "number" && Number.isFinite(value)) {
        seen.add(key);
        out.push(key);
      }
    }
  }
  return out;
}

export function activeRun(run: SweepRun | null) {
  return run?.status === "queued" || run?.status === "running";
}

export function matchingPoints(run: SweepRun | null, slices: Coordinates) {
  const results = run?.results;
  if (!results?.length) return [];
  const entries = Object.entries(slices);
  if (!entries.length) return results;
  const out: SweepPoint[] = [];
  for (let i = 0; i < results.length; i++) {
    const point = results[i];
    const coords = displayPoint(point);
    let ok = true;
    for (let j = 0; j < entries.length; j++) {
      if (coords[entries[j][0]] !== entries[j][1]) { ok = false; break; }
    }
    if (ok) out.push(point);
  }
  return out;
}

function pointKey(point: Coordinates) {
  return JSON.stringify(Object.keys(point).sort().map(key => [key, point[key]]));
}

export function metricValues(points: SweepPoint[], metric: string, comparison: Comparison | null) {
  const deltas = comparison && new Map<string, number>();
  if (comparison && deltas) {
    for (let i = 0; i < comparison.points.length; i++) {
      const entry = comparison.points[i];
      deltas.set(pointKey(entry.point), entry.delta[metric]);
    }
  }
  const result = new Map<number, number>();
  for (let i = 0; i < points.length; i++) {
    const point = points[i];
    const value = deltas ? deltas.get(pointKey(point.point)) : point.metrics[metric];
    if (typeof value === "number" && Number.isFinite(value)) result.set(point.index, value);
  }
  return result;
}

export function buildHeatmap(x: SweepAxis | undefined, y: SweepAxis | undefined, points: SweepPoint[],
  values: Map<number, number>): HeatmapData | null {
  if (!x || !y || !points.length || !values.size) return null;
  const xValues = axisValues(x, points);
  const yValues = axisValues(y, points);
  if (!xValues.length || !yValues.length) return null;

  const xIndex = new Map(xValues.map((value, index) => [value, index]));
  const yIndex = new Map(yValues.map((value, index) => [value, index]));
  const data = yValues.map(() => xValues.map(() => Number.NaN));
  const pointIndices = yValues.map(() => xValues.map<number | null>(() => null));

  for (const point of points) {
    const coordinates = displayPoint(point);
    const col = xIndex.get(coordinates[x.name]);
    const row = yIndex.get(coordinates[y.name]);
    if (col === undefined || row === undefined) continue;
    const value = values.get(point.index);
    if (value !== undefined) {
      data[row][col] = value;
      pointIndices[row][col] = point.index;
    }
  }

  return { data, pointIndices, xValues, yValues, xName: x.name, yName: y.name, xLabel: axisLabel(x), yLabel: axisLabel(y) };
}
