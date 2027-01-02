// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, it } from "vitest";
import { analyzePoints } from "./analysis";

it("reports the peak of the Rabi slice selected by point", () => {
  const axes = [{ name: "amplitude" }, { name: "bias" }];
  const points = [0, 1].flatMap(bias => Array.from({ length: 9 }, (_, i) => ({
    index: bias * 9 + i,
    display_point: { amplitude: i / 20, bias },
    metrics: { population: 0.1 + (0.4 + 0.3 * bias) * Math.sin(Math.PI * i / 8) ** 2 },
  })));
  const fit = analyzePoints(points, axes, { method: "rabi", point_index: 3 });
  expect(fit).toEqual(analyzePoints(points, axes, { method: "rabi", fixed: { bias: 0 } }));
  expect(fit).toMatchObject({ point_index: 4, point: { amplitude: 0.2, bias: 0 }, peak: 0.5 });
  expect(analyzePoints(points, axes, { method: "peak", point_index: 3 }).point_index).toBe(13);
});

it("fits finite subnormal amplitudes without overflowing a reciprocal", () => {
  const step = 1e-310;
  const samples = Array.from({ length: 21 }, (_, index) => ({
    index, display_point: { amplitude: index * step }, metrics: { population: Math.sin(Math.PI * index / 14) ** 2 },
  }));
  const fit = analyzePoints(samples, [{ name: "amplitude" }], { method: "rabi" });
  expect(Number(fit.value) / step).toBeCloseTo(7, 3);
});

it("fits a sweep of many pi rotations", () => {
  for (const angle of [0.03, 0.05, 0.12, 0.2, 0.3]) {
    const samples = Array.from({ length: 41 }, (_, index) => ({
      index,
      display_point: { amplitude: index / 40 },
      metrics: { population: 0.1 + 0.8 * Math.sin(Math.PI * index / 80 / angle) ** 2 },
    }));
    const fit = analyzePoints(samples, [{ name: "amplitude" }], { method: "rabi" });
    expect(fit.value).toBeCloseTo(angle, 4);
  }
});
