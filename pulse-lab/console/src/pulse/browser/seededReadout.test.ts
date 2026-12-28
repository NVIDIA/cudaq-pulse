// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { decodeIqSamples } from "../recordedIq";
import type { EnginePoint, EngineRequest } from "./engine";
import { prepareIqReplay } from "./seededReadout";

const measurements = [{ readout: 0, qudit: 0, iteration: [], start_ns: 0, end_ns: 0.5 }];
const model = {
  format: "pulse-lab.iq-replay/1", source_revision: "0".repeat(64), clock_ghz: 2, measurements,
  windows: [{
    frequency_hz: 6e9, initial_frequency_hz: 6e9, offset_cycles: 0, window_cycles: 1, levels: 2,
    envelope: [[0, 0]], weights: [], acquisition: false,
    calibration: { frequency_hz: 6e9, dispersive_shift_hz: -2e6, linewidth_hz: 6.3e6,
      photons_at_unit_amplitude: 1600, efficiency: 0.5, phase_rad: 0, delay_ns: 0, loss_db: 0, integration_cycles: null },
  }],
};
const request: EngineRequest = {
  action: "run", source: "scheduled Pulse MLIR", entry: "main", shots: 3, points: [{}],
  options: { clock_ghz: 2, concrete: true, modes: [0], level_counts: [2], seed: 11, iq_replay: model },
};

beforeEach(() => {
  vi.stubGlobal("crypto", { subtle: { digest: async () => new ArrayBuffer(32) } });
});
afterEach(() => { vi.unstubAllGlobals(); });

it("uses the pinned seed for each ideal outcome and leaves skipped measurements empty", async () => {
  const applyReplay = await prepareIqReplay(request);
  const point: EnginePoint = {
    artifacts: { shot_records: JSON.stringify({ measurements, records: [[0], [1], [-1]] }) },
  };
  applyReplay(point);
  const result = decodeIqSamples(point.artifacts!.iq_samples)!;
  expect(result.measurements).toEqual(measurements);
  expect(result.shots[0][0]![0]).toBeCloseTo(0.2574138388752758, 13);
  expect(result.shots[0][0]![1]).toBeCloseTo(0.18544406284121775, 13);
  expect(result.shots[1][0]![0]).toBeCloseTo(0.37746555574492346, 13);
  expect(result.shots[1][0]![1]).toBeCloseTo(1.4694872291283056, 13);
  expect(result.shots.map(row => row[0]?.[2] ?? null)).toEqual([0, 1, null]);
});

it("rejects a different assembly revision, one shot, and mismatched measurement windows", async () => {
  await expect(prepareIqReplay({
    ...request, options: { ...request.options, iq_replay: { ...model, source_revision: "1".repeat(64) } },
  })).rejects.toThrow(/different Pulse MLIR revision/);
  await expect(prepareIqReplay({ ...request, shots: 1 })).rejects.toThrow(/captured concrete Rust readout/);
  const applyReplay = await prepareIqReplay(request);
  const different = [{ ...measurements[0], end_ns: 1 }];
  expect(() => applyReplay({ artifacts: { shot_records: JSON.stringify({ measurements: different, records: [[0], [1], [1]] }) } }))
    .toThrow(/measurement schedule/);
});
