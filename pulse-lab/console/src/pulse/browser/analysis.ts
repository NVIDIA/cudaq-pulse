// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { isRabiAmplitudeAxis, type AxisValue, type SweepAxis } from "../../components/sweeps/sweepData";

interface Point {
  index: number;
  display_point: Record<string, AxisValue>;
  metrics?: Record<string, unknown>;
}

const finite = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);

export function requireRabiAmplitudeAxis(axis: SweepAxis | undefined) {
  if (!isRabiAmplitudeAxis(axis)) throw new Error("A Rabi fit requires a drive amplitude axis.");
}

function fitRabi(samples: Array<[number, number]>) {
  const end = samples[samples.length - 1]?.[0] ?? 0;
  if (samples.length < 5 || samples[0][0] < 0 || end <= 0) {
    throw new Error("A Rabi fit needs at least five distinct nonnegative amplitudes.");
  }
  const gap = Math.min(...samples.slice(1).map(([x], index) => x - samples[index][0]));
  const start = Math.max((end - samples[0][0]) / 5, 1.1 * gap);
  const stop = 2 * end;
  const average = samples.reduce((sum, [, y]) => sum + y, 0) / samples.length;
  const waveAt = (x: number, amplitude: number) => Math.sin(Math.PI * x / (2 * amplitude)) ** 2;

  function evaluate(amplitude: number) {
    const wave = samples.map(([x]) => waveAt(x, amplitude));
    const mean = wave.reduce((sum, value) => sum + value, 0) / wave.length;
    const variance = wave.reduce((sum, value) => sum + (value - mean) ** 2, 0);
    const contrast = wave.reduce((sum, value, index) => sum + (value - mean) * (samples[index][1] - average), 0) / variance;
    const offset = average - contrast * mean;
    const residual = variance > 1e-12 && contrast > 0
      ? wave.reduce((sum, value, index) => sum + (samples[index][1] - offset - contrast * value) ** 2, 0)
      : Infinity;
    return { amplitude, offset, contrast, residual };
  }

  let low = start, high = stop, step = 0, best = evaluate(start);
  for (let pass = 0; pass < 3; pass++) {
    step = (high - low) / 160;
    best = evaluate(low);
    for (let index = 1; index <= 160; index++) {
      const candidate = evaluate(low + index * step);
      if (candidate.residual < best.residual) best = candidate;
    }
    low = Math.max(start, best.amplitude - 2 * step);
    high = Math.min(stop, best.amplitude + 2 * step);
  }
  const { amplitude: value, residual, offset, contrast } = best;
  if (!Number.isFinite(residual) || value <= start + step || value >= stop - step) {
    throw new Error("The sweep does not resolve a Rabi pi amplitude.");
  }
  const delta = Math.max(step, value * 1e-4);
  const curvature = (evaluate(value + delta).residual + evaluate(value - delta).residual - 2 * residual) / delta ** 2;
  const stderr = finite(curvature) && curvature > 0 ? Math.sqrt(2 * residual / ((samples.length - 3) * curvature)) : null;
  return { value, offset, contrast, stderr, rmse: Math.sqrt(residual / samples.length),
    samples: samples.map(([x, observed]) => ({ x, observed, fitted: offset + contrast * waveAt(x, value) })) };
}

export function analyzePoints(points: Point[], axes: SweepAxis[], input: Record<string, unknown>) {
  const method = input.method ?? "peak";
  if (method !== "peak" && method !== "rabi") throw new Error("Choose peak or Rabi analysis.");
  const axis = input.axis ?? axes[0]?.name;
  const definition = axes.find(candidate => candidate.name === axis);
  if (axis !== undefined && !definition) throw new Error("Select an axis from the run.");
  if (method === "rabi") requireRabiAmplitudeAxis(definition);
  const metric = typeof input.metric === "string" ? input.metric : "population";
  const fixed = input.fixed as Record<string, AxisValue> | undefined;
  const candidates = points.flatMap(point => {
    const value = point.metrics?.[metric];
    return finite(value) && (!fixed || Object.entries(fixed).every(([name, scalar]) => point.display_point[name] === scalar))
      ? [{ point, value }] : [];
  });
  if (!candidates.length) throw new Error(`The selected sweep slice has no numeric ${metric} result.`);
  const best = candidates.reduce((left, right) => right.value > left.value ? right : left);
  const chosen = input.point_index == null ? best : candidates.find(row => row.point.index === input.point_index);
  if (!chosen) throw new Error("The selected point has no result for this metric.");
  const common = { point_index: best.point.index, point: best.point.display_point, metric, peak: best.value,
    method, axis, unit: definition?.unit ?? "", value: typeof axis === "string" ? best.point.display_point[axis] : undefined,
    stderr: null, ...(fixed && { fixed }) };
  if (method === "peak") return common;
  if (typeof axis !== "string") throw new Error("Select a Rabi amplitude axis.");
  const slice = Object.entries(chosen.point.display_point).filter(([name]) => name !== axis);
  const samples = new Map<number, number>();
  for (const { point, value } of candidates) {
    const x = point.display_point[axis];
    if (finite(x) && slice.every(([name, scalar]) => point.display_point[name] === scalar)) samples.set(x, value);
  }
  return { ...common, ...fitRabi([...samples].sort(([a], [b]) => a - b)), fixed: Object.fromEntries(slice) };
}
