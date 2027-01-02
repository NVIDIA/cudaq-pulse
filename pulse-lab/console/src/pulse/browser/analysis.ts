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
  const n = samples.length;
  const end = samples[n - 1]?.[0] ?? 0;
  if (n < 5 || samples[0][0] < 0 || end <= 0) {
    throw new Error("A Rabi fit needs at least five distinct nonnegative amplitudes.");
  }
  const xs = new Float64Array(n);
  const ys = new Float64Array(n);
  const phaseNumerators = new Float64Array(n);
  let ySum = 0;
  let gap = Infinity;
  for (let i = 0; i < n; i++) {
    const x = samples[i][0];
    const y = samples[i][1];
    xs[i] = x;
    ys[i] = y;
    phaseNumerators[i] = Math.PI * x;
    ySum += y;
    if (i > 0) {
      const diff = x - xs[i - 1];
      if (diff < gap) gap = diff;
    }
  }
  const span = end - xs[0];
  // Resolving a pi rotation takes a point for each; look for up to 100.
  const rotations = Math.min(0.9 * (n - 1), 100);
  const start = Math.max(span / Math.max(rotations, 5), 1.1 * gap);
  const stop = 2 * end;
  const average = ySum / n;
  const wave = new Float64Array(n);

  function evaluate(amplitude: number) {
    const denominator = 2 * amplitude;
    let wSum = 0;
    for (let i = 0; i < n; i++) {
      const s = Math.sin(phaseNumerators[i] / denominator);
      const w = s * s;
      wave[i] = w;
      wSum += w;
    }
    const mean = wSum / n;
    let variance = 0;
    let cov = 0;
    for (let i = 0; i < n; i++) {
      const dw = wave[i] - mean;
      variance += dw * dw;
      cov += dw * (ys[i] - average);
    }
    const contrast = cov / variance;
    const offset = average - contrast * mean;
    let residual = Infinity;
    if (variance > 1e-12 && contrast > 0) {
      residual = 0;
      for (let i = 0; i < n; i++) {
        const diff = ys[i] - offset - contrast * wave[i];
        residual += diff * diff;
      }
    }
    return { amplitude, offset, contrast, residual };
  }

  // The error has a minimum for each number of rotations that nearly fits, all
  // about as wide. Step evenly through them, at least four times per rotation,
  // then refine the best one.
  const fewest = span / stop, most = span / start;
  const tried = (index: number) => span / (fewest + (most - fewest) * index / 400);
  let step = 0, best = evaluate(tried(0)), nearest = 0;
  for (let index = 1; index <= 400; index++) {
    const candidate = evaluate(tried(index));
    if (candidate.residual < best.residual) [best, nearest] = [candidate, index];
  }
  let low = tried(Math.min(nearest + 2, 400)), high = tried(Math.max(nearest - 2, 0));
  for (let pass = 0; pass < 3; pass++) {
    step = (high - low) / 80;
    best = evaluate(low);
    for (let index = 1; index <= 80; index++) {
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
  const curvature = (evaluate(value + delta).residual + evaluate(value - delta).residual - 2 * residual) / (delta * delta);
  const stderr = finite(curvature) && curvature > 0 ? Math.sqrt(2 * residual / ((n - 3) * curvature)) : null;
  const fitted = new Array<{ x: number; observed: number; fitted: number }>(n);
  for (let i = 0; i < n; i++) {
    const response = Math.sin(phaseNumerators[i] / (2 * value));
    fitted[i] = { x: xs[i], observed: ys[i], fitted: offset + contrast * (response * response) };
  }
  return { value, offset, contrast, stderr, rmse: Math.sqrt(residual / n), samples: fitted };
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
  const fixedEntries = fixed ? Object.entries(fixed) : undefined;
  const candidates: Array<{ point: Point; value: number }> = [];
  for (let i = 0; i < points.length; i++) {
    const point = points[i];
    const value = point.metrics?.[metric];
    if (!finite(value)) continue;
    if (fixedEntries) {
      let ok = true;
      for (let j = 0; j < fixedEntries.length; j++) {
        if (point.display_point[fixedEntries[j][0]] !== fixedEntries[j][1]) { ok = false; break; }
      }
      if (!ok) continue;
    }
    candidates.push({ point, value });
  }
  if (!candidates.length) throw new Error(`The selected sweep slice has no numeric ${metric} result.`);
  const peak = (rows: typeof candidates) => rows.reduce((best, row) => row.value > best.value ? row : best);
  const best = peak(candidates);
  const chosen = input.point_index == null ? best : candidates.find(row => row.point.index === input.point_index);
  if (!chosen) throw new Error("The selected point has no result for this metric.");
  const summary = ({ point, value }: typeof best) => ({
    point_index: point.index, point: point.display_point, metric, peak: value, method, axis, unit: definition?.unit ?? "",
  });
  if (method === "peak") {
    return { ...summary(best), value: typeof axis === "string" ? best.point.display_point[axis] : undefined,
      stderr: null, ...(fixed && { fixed }) };
  }
  if (typeof axis !== "string") throw new Error("Select a Rabi amplitude axis.");
  const slice = Object.entries(chosen.point.display_point).filter(([name]) => name !== axis);
  const samples = new Map<number, typeof best>();
  for (const row of candidates) {
    const coordinates = row.point.display_point;
    const x = coordinates[axis];
    if (finite(x) && slice.every(([name, scalar]) => coordinates[name] === scalar)) samples.set(x, row);
  }
  const fit = fitRabi([...samples].sort(([a], [b]) => a - b).map(([x, row]) => [x, row.value]));
  return { ...summary(peak([...samples.values()])), ...fit, fixed: Object.fromEntries(slice) };
}
