// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, it } from "vitest";
import { capturedSimulationModel, modePopulations, recordedMetricLabel } from "./simulationModel";

it("describes the actual observed level and captured settings for a single physical mode", () => {
  const model = capturedSimulationModel({
    modes: [1], level_counts: [1, 3], t1_ns: [0, 29100], t2_ns: [0, 35000],
    anharmonicity_hz: [0, -183995398.7], thermal_populations: [0, 0.021],
  }, new Map([[1, "D2"]]));
  expect(recordedMetricLabel("population", model)).toBe("D2 |1⟩ population");
  expect(model.modes).toEqual([{
    id: 1, label: "D2", levels: 3, t1Ns: 29100, t2Ns: 35000,
    anharmonicityHz: -183995398.7, thermalPopulation: 0.021,
  }]);
  expect(modePopulations(model, [0.13, 0.869, 0.001], 1)).toEqual([0.13, 0.869, 0.001]);
});

it("distinguishes a marginal observable from a flattened basis index and verifies the register shape", () => {
  const options = { modes: [2, 0], level_counts: [3, 1, 2], population_level: 2 };
  const names = new Map([[0, "D1"], [2, "D3"]]);
  const basis = capturedSimulationModel(options, names);
  expect(recordedMetricLabel("population", basis)).toBe("Basis state 2 population");
  const marginal = capturedSimulationModel({ ...options, population_qudit: 0 }, names);
  expect(recordedMetricLabel("population", marginal)).toBe("D1 |2⟩ population");
  const populations = [0.06, 0.09, 0.15, 0.22, 0.13, 0.35];
  expect(modePopulations(marginal, populations, 0)).toEqual([0.15, 0.37, 0.48]);
  expect(modePopulations(marginal, populations, 2)?.[1]).toBeCloseTo(0.66);
  expect(modePopulations(marginal, [0.5, 0.5], 2)).toBeUndefined();
  expect(recordedMetricLabel("population")).toBe("population");
});
