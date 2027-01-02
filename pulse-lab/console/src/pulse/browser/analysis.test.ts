// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, it } from "vitest";
import { analyzePoints } from "./analysis";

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
