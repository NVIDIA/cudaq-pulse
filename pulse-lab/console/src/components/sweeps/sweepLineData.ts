// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export interface LineSample {
  index: number;
  x: number | string;
  value: number | null;
}

// Keep the first, lowest, highest and last measurement per pixel in x order.
// A single null between retained points breaks the path even if multiple gaps
// fall in one pixel. This keeps the work for the renderer proportional to width.
export function sampleLine(points: LineSample[], width: number): LineSample[] {
  if (points.length <= 2) return points;
  const firstX = Number(points[0].x);
  const span = Number(points[points.length - 1].x) - firstX || 1;
  const column = (i: number) => Math.min(width - 1, Math.round((Number(points[i].x) - firstX) / span * width));
  const result: LineSample[] = [];
  let next = 0;
  let i = 0;
  while (i < points.length) {
    const pixel = column(i);
    let first = -1, low = -1, high = -1, last = -1;
    do {
      const value = points[i].value;
      if (value !== null) {
        if (first === -1) first = i;
        if (low === -1 || value < points[low].value!) low = i;
        if (high === -1 || value > points[high].value!) high = i;
        last = i;
      }
      i++;
    } while (i < points.length && column(i) === pixel);
    for (const index of [first, Math.min(low, high), Math.max(low, high), last]) {
      if (index < next) continue;
      for (let j = next; j < index; j++) {
        if (points[j].value === null) {
          result.push(points[j]);
          break;
        }
      }
      result.push(points[index]);
      next = index + 1;
    }
  }
  // Preserve the x domain even if no measurements are present.
  if (next === 0) result.push(points[0]);
  if (next < points.length) result.push(points[points.length - 1]);
  return result;
}

export function nearestPoint(points: LineSample[], x: number): number {
  let left = 0;
  let right = points.length - 1;
  while (left < right) {
    const mid = Math.floor((left + right) / 2);
    if (Number(points[mid].x) < x) left = mid + 1;
    else right = mid;
  }
  return left > 0 && x - Number(points[left - 1].x) <= Number(points[left].x) - x ? left - 1 : left;
}
