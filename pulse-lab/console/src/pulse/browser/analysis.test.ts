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
