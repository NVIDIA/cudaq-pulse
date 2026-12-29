// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, it } from "vitest";
import { carrierPopulation } from "./populationProjection";

const diagonal = [0.02, 0.08, 0.1, 0.2, 0.25, 0.35];
const register = { modes: [5, 0], level_counts: [3, 0, 0, 0, 0, 2] };

it("marginalizes the recorded physical carrier using the simulator's mode order", () => {
  expect(carrierPopulation(diagonal, { ...register, population_qudit: 5, population_level: 1 })).toBeCloseTo(0.63);
  expect(carrierPopulation(diagonal, { ...register, population_qudit: 0, population_level: 1 })).toBeCloseTo(0.3);
  expect(carrierPopulation(diagonal, { ...register, population_qudit: 0, population_level: 2 })).toBeCloseTo(0.6);
});

it("rejects a density diagonal that does not match the captured register", () => {
  expect(() => carrierPopulation([0.4, 0.6], { ...register, population_qudit: 5 })).toThrow(/differs from the recorded/);
  expect(() => carrierPopulation(diagonal, { ...register, population_qudit: 1 })).toThrow(/carrier and level/);
});
