// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, it } from "vitest";
import { compositionControls } from "./compositionControls";

// Timing fields returned by the SDK's one-carrier feedback and measured instrument racks.
const single = {
  reference_clock_ghz: 0.01, links: {}, max_concurrent_drives: null,
  max_concurrent_readouts: null, line_switch_penalty_cycles: 0,
  controllers: [{
    clock_ghz: 2, sample_rate_ghz: 2, cycles_per_timestep: 2, feedback_latency_cycles: 56,
    drive_lines: [0], readout_lines: [{ qudit: 0, return_delay_ns: 4 }],
  }],
};
const measured = {
  reference_clock_ghz: 0.1, links: {}, max_concurrent_drives: null,
  max_concurrent_readouts: null, line_switch_penalty_cycles: 0,
  controllers: [{
    clock_ghz: 0.5, sample_rate_ghz: 2, cycles_per_timestep: 2, feedback_latency_cycles: 0,
    drive_lines: [0, 1], readout_lines: [],
  }, {
    clock_ghz: 0.5, sample_rate_ghz: 2, cycles_per_timestep: 2, feedback_latency_cycles: 24,
    acquisition_stop_dead_cycles: 6,
    max_fine_delay_ns: 1, fine_delay_step_ns: 0.25, peer_latency_cycles: { "0": 6 },
    drive_lines: [], readout_lines: [{ qudit: 0, delay_ns: 4, return_delay_ns: 36 }],
  }],
};

it("uses the fastest compatible clock and retains the single-controller feedback budget", () => {
  expect(compositionControls(single, 1)).toEqual({
    clock_ghz: 2, sample_rate_ghz: 2, readout_latency_cycles: 56, switch_penalty_cycles: 0,
    control_attributes: {
      controllers: [{
        grid_cycles: 2, clock_ratio_numerator: 1, clock_ratio_denominator: 1,
        feedback_latency_cycles: 56, start_uncertainty_cycles: 0,
      }],
      lines: [{ kind: "drive", qudit: 0, owner: 0 }, { kind: "readout", qudit: 0, owner: 0, return_delay_ns: 4 }],
    },
  });
});

it("maps the measured multi-controller instrument and uses directed peer latency", () => {
  expect(compositionControls(measured)).toEqual({
    clock_ghz: 0.5, sample_rate_ghz: 2, readout_latency_cycles: 30, switch_penalty_cycles: 0,
    control_attributes: {
      controllers: [{
        grid_cycles: 2, clock_ratio_numerator: 1, clock_ratio_denominator: 1,
        feedback_latency_cycles: 0, start_uncertainty_cycles: 0,
      }, {
        grid_cycles: 2, clock_ratio_numerator: 1, clock_ratio_denominator: 1,
        feedback_latency_cycles: 24, acquisition_stop_dead_cycles: 6, start_uncertainty_cycles: 0,
        peers: [{ controller: 0, latency_cycles: 6 }],
      }],
      lines: [{ kind: "drive", qudit: 0, owner: 0 }, { kind: "drive", qudit: 1, owner: 0 },
        { kind: "readout", qudit: 0, owner: 1, delay_cycles: 2, return_delay_ns: 36 }],
    },
  });
});

it("uses an explicit clock for different clock ratios and budgets each controller's start uncertainty", () => {
  const rack = {
    max_concurrent_drives: 2, max_concurrent_readouts: 1, line_switch_penalty_cycles: 3,
    controllers: [
      { clock_ghz: 1, sample_rate_ghz: 3, cycles_per_timestep: 2, drive_lines: [0], model: "drive",
        max_program_duration: 100, persistent_frames: true },
      { clock_ghz: 1.5, sample_rate_ghz: 3, feedback_latency_cycles: 2, peer_latency_cycles: 2,
        alignment_tolerance_cycles: 1, readout_lines: [0], blocks_on_calls: true },
    ],
  };
  expect(() => compositionControls(rack)).toThrow(/explicit program clock/);
  const controls = compositionControls(rack, 3);
  expect(controls).toMatchObject({
    clock_ghz: 3, readout_latency_cycles: 13, max_drives: 2, max_readouts: 1, switch_penalty_cycles: 3,
    control_attributes: {
      controllers: [
        { grid_cycles: 6, clock_ratio_numerator: 1, clock_ratio_denominator: 3, start_uncertainty_cycles: 1, persistent_frames: true },
        { grid_cycles: 2, clock_ratio_numerator: 1, clock_ratio_denominator: 2, start_uncertainty_cycles: 1, blocks_on_calls: true },
      ],
      program_limits: [{ controller: 0, duration_ns: 100, name: "controllers[0] (drive)" }],
      unclocked_alignment_tolerances: [0, 1],
    },
  });
});

it("joins sample and instruction grids and separates fine readout delay from round-trip feedback", () => {
  const controller = { clock_ghz: 2.4, cycles_per_timestep: 3, sample_rate_ghz: 1,
    feedback_latency_cycles: 5, max_fine_delay_ns: 1, fine_delay_step_ns: 0.25,
    readout_lines: [{ qudit: 0, delay_ns: 5.37, return_delay_ns: 30 }] };
  const result = compositionControls({ controllers: [controller] });
  expect(result).toMatchObject({ clock_ghz: 2.4, sample_rate_ghz: 1, readout_latency_cycles: 5,
    control_attributes: {
      controllers: [{ grid_cycles: 12, clock_ratio_numerator: 1, clock_ratio_denominator: 1 }],
      lines: [{ kind: "readout", qudit: 0, owner: 0, delay_cycles: 12, fine_delay_ns: 0.25, return_delay_ns: 30 }],
    },
  });
});

it("emits sample rates in controller order while preserving mixed rack ownership", () => {
  const [drive, reader] = measured.controllers;
  const result = compositionControls({ ...measured, controllers: [drive, { ...reader, sample_rate_ghz: 4 }] });
  expect(result.sample_rate_ghz).toBeUndefined();
  expect(result.controller_sample_rates_ghz).toEqual([2, 4]);
  expect(result.control_attributes).toEqual(compositionControls(measured).control_attributes);
  expect(result.readout_latency_cycles).toBe(30);
});

it("uses independent whole-sample grids and defaults each unspecified rate to its controller clock", () => {
  const result = compositionControls({
    reference_clock_ghz: 0.5,
    controllers: [
      { clock_ghz: 1, cycles_per_timestep: 2, sample_rate_ghz: 2.25, drive_lines: [{ qudit: 0, delay_ns: 4 }] },
      { clock_ghz: 1.5, readout_lines: [{ qudit: 0, delay_ns: 2 }], feedback_latency_cycles: 2 },
    ],
  }, 3);
  expect(result.sample_rate_ghz).toBeUndefined();
  expect(result.controller_sample_rates_ghz).toEqual([2.25, 1.5]);
  expect(result.control_attributes).toMatchObject({
    controllers: [
      { grid_cycles: 12, clock_ratio_numerator: 1, clock_ratio_denominator: 3 },
      { grid_cycles: 2, clock_ratio_numerator: 1, clock_ratio_denominator: 2 },
    ],
    lines: [{ kind: "drive", qudit: 0, owner: 0, delay_cycles: 12 },
      { kind: "readout", qudit: 0, owner: 1, delay_cycles: 6 }],
  });
});

it("uses the legacy scalar when sample rates resolve to the same program-clock ratio", () => {
  const [drive, reader] = measured.controllers;
  const result = compositionControls({ ...measured, controllers: [drive, { ...reader, sample_rate_ghz: 2 + 1e-10 }] });
  expect(result).toEqual(compositionControls(measured));
});

it("keeps a shared output's physical membership and expands its logical drive handles", () => {
  const rack = {
    reference_clock_ghz: 0.5,
    controllers: [
      { clock_ghz: 1.5, drive_lines: [2] },
      { clock_ghz: 1, sample_rate_ghz: 2.25, max_frequencies_per_line: 2, waveform_memory_samples: 64,
        drive_lines: [{ qudits: [1, 0], max_concurrent_tones: 2, delay_ns: 0 }] },
    ],
  };
  const controls = compositionControls(rack, 3);
  expect(controls.shared_drive_lines).toEqual([{
    owner: 1, qudits: [1, 0], max_concurrent_tones: 2, clock_ghz: 1, sample_rate_ghz: 2.25,
    samples_num: 3, samples_den: 4, max_frequencies_per_line: 2, waveform_memory_samples: 64,
  }]);
  expect(controls.control_attributes.lines).toEqual([
    { kind: "drive", qudit: 2, owner: 0 }, { kind: "drive", qudit: 1, owner: 1 }, { kind: "drive", qudit: 0, owner: 1 },
  ]);
  expect(controls.control_attributes.controllers.map(row => row.grid_cycles)).toEqual([2, 12]);
  expect(controls.controller_sample_rates_ghz).toEqual([1.5, 2.25]);
});

it("defaults an independent shared drive to one tone and rejects unsupported routing", () => {
  const line = { qudits: [0, 1] };
  const controller = { clock_ghz: 1, drive_lines: [line] };
  const controls = compositionControls({ controllers: [controller] });
  expect(controls.shared_drive_lines?.[0].max_concurrent_tones).toBe(1);
  expect(() => compositionControls({ controllers: [{ ...controller, drive_lines: [line, 1] }] }))
    .toThrow(/Qudit 1 has more than one drive line/);
  expect(() => compositionControls({ controllers: [{ ...controller, drive_lines: [{ ...line, broadcast: true }] }] }))
    .toThrow(/broadcast drive line/);
  expect(() => compositionControls({ controllers: [{ ...controller, waveform_memory: "shared" }] }))
    .toThrow(/waveform memory across physical lines/);
});

it("carries shared probe membership, the common output delay, and per-carrier acquisition delays", () => {
  const line = { qudits: [0, 1], max_concurrent_tones: 2, delay_ns: 1.25 };
  const readout = { ...line, return_delay_ns: { 0: 0, 1: 6 } };
  const controller = {
    clock_ghz: 1, max_fine_delay_ns: 0.5, fine_delay_step_ns: 0.25, sample_rate_ghz: 2,
    drive_lines: [line], readout_lines: [readout],
  };
  const controls = compositionControls({ controllers: [controller] });
  expect(controls.shared_readout_lines).toEqual(controls.shared_drive_lines);
  expect(controls.control_attributes.lines).toEqual([
    { kind: "drive", qudit: 0, owner: 0, delay_cycles: 1, fine_delay_ns: 0.25 },
    { kind: "drive", qudit: 1, owner: 0, delay_cycles: 1, fine_delay_ns: 0.25 },
    { kind: "readout", qudit: 0, owner: 0, delay_cycles: 1, fine_delay_ns: 0.25, return_delay_ns: 0 },
    { kind: "readout", qudit: 1, owner: 0, delay_cycles: 1, fine_delay_ns: 0.25, return_delay_ns: 6 },
  ]);
  expect(() => compositionControls({ controllers: [{ ...controller, readout_lines: [{ ...readout, return_delay_ns: { 0: 0 } }] }] }))
    .toThrow(/return delay must give one delay per carrier/);
});

it("rejects timing conflicts outside the browser scheduler's representable model", () => {
  const [drive, reader] = measured.controllers;
  expect(() => compositionControls({ controllers: [drive, { ...reader, sample_rate_ghz: Math.SQRT2 }] }))
    .toThrow(/Controller 1 sample rate.*no whole-cycle ratio/);
  expect(() => compositionControls({ controllers: [
    { clock_ghz: 1, cycles_per_timestep: 131_072, sample_rate_ghz: 1 / 9973, drive_lines: [0] },
    { clock_ghz: 1, cycles_per_timestep: 131_072, sample_rate_ghz: 1 / 997, drive_lines: [1] },
  ] })).toThrow(/beyond the scheduler's supported grid/);
  expect(() => compositionControls({ controllers: [{ ...drive, drive_lines: [{ qudits: [0, 1], max_concurrent_tones: 3 }] }] }))
    .toThrow(/tone capacity exceeds its member carriers/);
  expect(() => compositionControls({ controllers: [{ ...drive, drive_lines: [{ qudit: 0, delay_ns: 0.4 }] }] }))
    .toThrow(/off the controller timestep/);
  expect(() => compositionControls({ controllers: [drive, { ...reader, peer_latency_cycles: { "2": 0 } }] }))
    .toThrow(/invalid peer controller index/);
  expect(() => compositionControls({ ...single, links: { host: { fixed_ns: 5 } } })).toThrow(/classical call links/);
});
