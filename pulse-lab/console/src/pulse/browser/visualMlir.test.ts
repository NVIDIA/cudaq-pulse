// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import { browserVisualOperations, browserVisualShapes, generateBrowserVisual } from "./visualMlir";

const drive = { id: "drive_q0", kind: "drive", carrier: 0 };
const readout = { id: "read_q0", kind: "readout", carrier: 0 };
const chevron = {
  version: 2, name: "visual_chevron", channels: [drive],
  parameters: [
    { name: "amplitude", type: "float", default: 0.16 },
    { name: "detuning", type: "float", unit: "Hz", default: 0 },
    { name: "unused", type: "integer", unit: "cycles", default: 3 },
  ],
  operations: [
    { id: "frame", kind: "frequency", channel: drive.id, hz: "detuning" },
    { id: "pulse", kind: "gaussian", channel: drive.id,
      amplitude: { op: "*", left: "amplitude", right: 0.5 }, duration_ns: 32, sigma_ns: 8 },
  ],
};

describe("broadcast visual drive", () => {
  const line = { qudits: [0, 1], broadcast: true, name: "rydberg" };
  const options = { clock_ghz: 1, drive_frequencies_hz: [5e9, 5e9],
    control_system: { controllers: [{ limits: { drive_lines: [line] } }] } };
  const program = { version: 2, name: "global_laser",
    channels: [{ id: "laser", kind: "broadcast_drive", carriers: [1, 0], line: "rydberg" }],
    operations: [
      { id: "frame", kind: "frequency", channel: "laser", hz: 20e6 },
      { id: "pulse", kind: "square", channel: "laser", duration_ns: 8, amplitude: 0.3 },
    ] };

  it("uses one allocated line and carries its tone through the waveform", () => {
    const result = generateBrowserVisual(program, options);
    expect(result).toMatchObject({ entry: "main", carriers: [0, 1],
      routine_options: { place_qudits: false, modes: [0, 1] } });
    expect(result.text).toContain("#pulse.line<drive, qudits = [0, 1]>");
    expect(result.text).toMatch(/pulse.get_drive_line %carrier_0, %carrier_1 \{frequency_hz = 5\.0+e\+9 : f64\}/);
    expect(result.text).toContain("pulse.shift_frequency");
    expect(result.text).toMatch(/pulse.drive [^\n]+ : !pulse.drive_line, !pulse.waveform, !pulse.tone/);
  });

  it("preserves explicit line frequencies and own-carrier offsets", () => {
    const explicit = { ...options, drive_frequencies_hz: [5e9, 5.1e9],
      control_system: { controllers: [{ drive_lines: [{ ...line, frequency_hz: 5.25e9 }] }] } };
    expect(generateBrowserVisual(program, explicit).text).toMatch(/frequency_hz = 5\.25\d*e\+9 : f64/);
    expect(generateBrowserVisual(program, { ...options, own_carrier: true }).text).toMatch(/frequency_hz = 0\.0+e\+0 : f64/);
    expect(() => generateBrowserVisual(program, { ...explicit, own_carrier: true })).toThrow(/absolute carrier frequencies/);
  });

  it("rejects missing capture and unrepresentable lines or timing", () => {
    expect(() => generateBrowserVisual(program)).toThrow(/captured target with one controller/);
    expect(() => generateBrowserVisual(program, { ...options, drive_frequencies_hz: [5e9, 5.1e9] }))
      .toThrow(/shared carrier frequency or an explicit line frequency/);
    expect(() => generateBrowserVisual({ ...program, channels: [...program.channels, readout] }, options))
      .toThrow(/graph's only physical line/);
    expect(() => generateBrowserVisual(program, { ...options,
      control_system: { controllers: [{ limits: { drive_lines: [{ ...line, name: "another-line" }] } }] } }))
      .toThrow(/captured broadcast line.*named rydberg/);
    expect(() => generateBrowserVisual(program, { ...options,
      control_system: { controllers: [{ limits: { drive_lines: [{ ...line, delay_ns: 2 }] } }] } }))
      .toThrow(/captured line delays/);
  });
});

describe("browser visual Pulse MLIR", () => {
  it("emits only the referenced parameters and maps their operations to unscheduled source", () => {
    const result = generateBrowserVisual(chevron);
    expect(result).toMatchObject({ version: 2, language: "mlir", entry: "visual_chevron", carriers: [0],
      suggested_path: "routines/visual_chevron.mlir", program: { profile: "stable" },
      routine_options: { clock_ghz: 2, carriers: [0], modes: [0], level_counts: [2], drive_frequencies_hz: [0] } });
    expect(result.parameters.map(parameter => parameter.name)).toEqual(["amplitude", "detuning"]);
    expect(result.text).toContain('pulse.param_names = ["amplitude","detuning"]');
    expect(result.text).toContain("pulse.shift_frequency");
    expect(result.text).toContain("arith.mulf");
    expect(result.text).toContain("pulse.gaussian");
    expect(result.text).not.toContain("start_cycles");
    const lines = result.text.split("\n");
    const span = result.source_map.pulse;
    expect(lines[span.start_line - 1].trim()).toBe("// Pulse Lab: pulse");
    expect(lines[span.end_line - 1]).toContain("pulse.drive");
  });

  it("authorizes sampled waveforms and keeps the capture rate on whole controller cycles", () => {
    const capture = { id: "capture", kind: "waveform", shape: "samples", result: "input",
      samples: [0, 0.1, 0.2, 0.2, 0.1, 0], sample_rate_ghz: 3.75 };
    const driveCapture = { id: "pulse", kind: "drive_waveform", channel: drive.id, waveform: "input" };
    const options = { clock_ghz: 2.5 };
    expect(browserVisualShapes.has("samples")).toBe(true);
    const program = { ...chevron, operations: [capture, driveCapture] };
    const output = generateBrowserVisual(program, options);
    expect(output.text).toContain("pulse.custom_samples");
    expect(output.text).toContain("rate = array<i64: 3, 2>");
    expect(output.text).toContain("pulse.drive");
    const partial = { ...capture, samples: capture.samples.slice(1) };
    expect(() => generateBrowserVisual({ ...program, operations: [partial, driveCapture] }, options))
      .toThrow(/capture.*whole number of controller cycles/);
    const useDefaults = { ...capture, samples: undefined, sample_rate_ghz: undefined };
    expect(generateBrowserVisual({ ...program, operations: [useDefaults, driveCapture] }, options).text)
      .toContain("pulse.custom_samples");
  });

  it("lowers explicit readouts, conditional waits and retained repeat lanes", () => {
    const result = generateBrowserVisual({ version: 2, name: "feedback", channels: [drive, readout], operations: [
      { id: "shape", kind: "waveform", shape: "square", result: "sample", amplitude: 0.1, duration_ns: 4 },
      { id: "align", kind: "sync", channels: [drive.id, readout.id] },
      { id: "read", kind: "measure", channel: readout.id, waveform: "sample", result: "state" },
      { id: "gate", kind: "conditional", condition: "state", negate: true,
        body: [{ id: "delay", kind: "wait", channel: drive.id, duration_ns: 8 }] },
      { id: "repeat", kind: "repeat", count: 2, body: [
        { id: "period", kind: "round_period", duration_ns: 8 },
        { id: "recheck", kind: "measure", channel: readout.id, waveform: "sample", result: "round" },
      ] },
    ] });
    expect(result.text).toContain("pulse.sync");
    expect(result.text).toContain("pulse.readout");
    expect(result.text).toContain("pulse.is_set");
    expect(result.text).toContain("arith.xori");
    expect(result.text).toContain("scf.if");
    expect(result.text).toContain("scf.for");
    expect(result.text).toContain("pulse.period_cycles = 16");
    expect(result.source_map.recheck.start_line).toBeGreaterThan(result.source_map.repeat.start_line);
    expect(browserVisualOperations.has("drag_area")).toBe(false);
  });

  it("threads the last readout of a positive repeat into a later branch", () => {
    const program = { ...chevron, channels: [drive, readout], operations: [
      { id: "envelope", kind: "waveform", shape: "square", result: "probe", duration_ns: 16 },
      { id: "rounds", kind: "repeat", count: 3, carry: "inside", result: "last", body: [
        { id: "read", kind: "measure", channel: readout.id, waveform: "probe", result: "inside" },
      ] },
      { id: "correct", kind: "conditional", condition: "last", body: [
        { id: "pulse", kind: "square", channel: drive.id, duration_ns: 4 },
      ] },
    ] };
    const emitted = generateBrowserVisual(program).text;
    expect(emitted).toContain("ub.poison : !pulse.measurement");
    expect(emitted).toMatch(/scf.for .* -> \(!pulse.readout_line, !pulse.tone, !pulse.measurement\)/);
    expect(emitted).toMatch(/pulse.is_set %lab_v\d+#2 : !pulse.measurement/);
  });

  it("selects an alternate captured drive tone and keeps the base tone independent", () => {
    const program = { ...chevron, operations: [
      { id: "offset", kind: "phase", channel: drive.id, transition: [1, 2], radians: 0.25 },
      { id: "upper", kind: "square", channel: drive.id, transition: [1, 2], duration_ns: 12 },
      { id: "base", kind: "square", channel: drive.id, transition: [0, 1], duration_ns: 12 },
    ] };
    const options = { line_tones: [{ qudit: 0, is_readout: false, default_transition: [0, 1],
      tones: [{ transition: [1, 2], frequency_hz: 4.7e9 }] }] };
    expect(generateBrowserVisual(program, options).text).toContain("pulse.tone");
    expect(() => generateBrowserVisual(program)).toThrow(/captured tone for \[1, 2\]/);
  });

  it("allocates the carriers and physical line for a graph containing only moves", () => {
    const graph = { version: 2, name: "rearrange", channels: [{ id: "tweezers", kind: "move", index: 2 }], operations: [
      { id: "transfer", kind: "move", channel: "tweezers", duration_ns: 40_000,
        moves: [{ carrier: 0, from: 0, to: 4 }, { carrier: 1, from: 1, to: 5 }] },
    ] };
    const output = generateBrowserVisual(graph, { clock_ghz: 1 });
    expect(output.entry).toBe("main");
    expect(output.routine_options.place_qudits).toBe(false);
    expect(output.carriers).toEqual([0, 1]);
    expect(output.text).toContain("pulse.get_move_line {line = 2 : i64}");
    expect(output.text).toContain("from_sites = array<i64: 0, 1>, to_sites = array<i64: 4, 5>");
    const duplicate = { ...graph.operations[0], moves: [{ carrier: 0, from: 0, to: 5 }, { carrier: 1, from: 1, to: 5 }] };
    expect(() => generateBrowserVisual({ ...graph, operations: [duplicate] })).toThrow(/distinct carriers, source sites, and destination sites/);
  });

  it("returns named Number and Parity checkpoints as simulation options", () => {
    const result = generateBrowserVisual({ version: 2, name: "storage", channels: [drive], operations: [
      { id: "before", kind: "expectation", operator: "number", metric: "before" },
      { id: "pulse", kind: "square", channel: drive.id, amplitude: 0.25, duration_ns: 4 },
      { id: "after", kind: "expectation", operator: "parity", metric: "after" },
    ] });
    expect(result.text).toContain('operator_name = "before__0"');
    expect(result.text).toContain('operator_name = "after__1"');
    expect(result.routine_options.visual_observations).toEqual([
      { carrier: 0, operator: "number", metric: "before" }, { carrier: 0, operator: "parity", metric: "after" },
    ]);
  });

  it("reports invalid graph fields with the operation identity", () => {
    expect(() => generateBrowserVisual({ ...chevron, operations: [
      { id: "bad_unit", kind: "phase", channel: drive.id, radians: "detuning" },
    ] })).toThrow(/bad_unit.*declared parameter with rad units/);
    expect(() => generateBrowserVisual({ ...chevron, channels: [readout], operations: [
      { id: "unresolved", kind: "measure", channel: readout.id },
    ] })).toThrow(/unresolved.*target profile with readout calibration/);
    expect(() => generateBrowserVisual({ ...chevron, operations: [
      { id: "preset", kind: "gaussian_area", channel: drive.id, area_rad: 1.57 },
    ] })).toThrow(/preset.*explicit linear Rabi rate/);
    expect(() => generateBrowserVisual({ ...chevron, operations: [chevron.operations[0], chevron.operations[0]] }))
      .toThrow(/Operation ID frame is duplicated/);
  });
});

describe("captured browser calibrations", () => {
  const options = { clock_ghz: 2, drive_frequencies_hz: [5e9], readout_frequencies_hz: [6.5e9],
    line_tones: [{ qudit: 0, is_readout: false, default_transition: [0, 1] },
      { qudit: 0, is_readout: true, default_transition: [0, 1] }],
    gate_calibrations: [
      { qudit: 0, gate: "y90", transition: [0, 1], pulse: { shape: "drag", duration_ns: 40, sigma_ns: 10,
        amplitude: 0.065, beta_ns: 0.5, phase_rad: Math.PI / 2, phase_rotation: [0, 1] } },
      { qudit: 0, gate: "z", transition: [0, 1], pulse: { shape: "virtual_z", phase_rad: Math.PI } },
      { qudit: 0, gate: "readout", transition: [0, 1], pulse: { shape: "readout", duration_ns: 300, sigma_ns: 10,
        amplitude: null, integration_ns: 400 } },
    ] };
  const graph = { version: 2, name: "calibrated", channels: [drive, readout], operations: [
    { id: "prepare", kind: "calibrated_gate", channel: drive.id, gate: "Y90", transition: [0, 1] },
    { id: "rotate_frame", kind: "calibrated_gate", channel: drive.id, gate: "Z" },
    { id: "align", kind: "sync", channels: [drive.id, readout.id] },
    { id: "read", kind: "measure", channel: readout.id },
  ] };

  it("uses captured DRAG rotation, virtual Z, and calibrated readout edge timing", () => {
    const result = generateBrowserVisual(graph, options);
    const lines = result.text.split("\n");
    const segment = ({ start_line, end_line }: { start_line: number; end_line: number }) => lines.slice(start_line - 1, end_line).join("\n");
    expect(segment(result.source_map.prepare)).toMatch(/pulse\.drag[\s\S]*pulse\.square[\s\S]*pulse\.mul/);
    expect(segment(result.source_map.rotate_frame)).toContain("pulse.shift_phase");
    expect(segment(result.source_map.read)).toMatch(/arith\.constant 40 : i64[\s\S]*pulse\.gaussian_square[\s\S]*pulse\.readout/);
    expect(result.routine_options).not.toHaveProperty("gate_calibrations");
    expect(browserVisualOperations.has("calibrated_gate")).toBe(true);
  });

  it("requires both a calibration and a tone for the chosen transition", () => {
    expect(() => generateBrowserVisual(graph)).toThrow(/prepare.*target profile with Y90 calibration/);
    expect(() => generateBrowserVisual({ ...graph, operations: [{ ...graph.operations[0], transition: [1, 2] }] }, options))
      .toThrow(/Carrier 0 needs a captured tone for \[1, 2\]/);
    expect(() => generateBrowserVisual({ ...graph, operations: [{ ...graph.operations[0], transition: [1, 2] }] }, {
      ...options, derived_numeric: { line_tones: [{ qudit: 0, is_readout: false, transition: [1, 2], frequency_hz: 4.8e9 }] },
    })).toThrow(/prepare.*Y90 calibration.*transition \[1, 2\]/);
  });

  it("preserves a separate calibrated tone through a retained loop and virtual phase shift", () => {
    const upper = { ...graph.operations[0], id: "upper", transition: [1, 2] };
    const phase = { ...graph.operations[1], id: "upper_phase", transition: [1, 2] };
    const lower = { ...graph.operations[0], id: "lower" };
    const result = generateBrowserVisual({ ...graph, operations: [
      { id: "rounds", kind: "repeat", count: 2, body: [phase, upper] }, lower,
    ] }, {
      ...options,
      derived_numeric: { line_tones: [{ qudit: 0, is_readout: false, transition: [1, 2], frequency_hz: 4.8e9 }] },
      gate_calibrations: [...options.gate_calibrations,
        ...options.gate_calibrations.slice(0, 2).map(row => ({ ...row, transition: [1, 2] })),
      ],
    });
    expect(result.text).toContain("4.80000000000000000e+9");
    expect(result.text).toMatch(/pulse\.tone [\s\S]*scf\.for [^\n]+ -> \(!pulse\.drive_line, !pulse\.tone, !pulse\.tone\)/);
    expect(result.text).toMatch(/pulse\.shift_phase [\s\S]*pulse\.drive [\s\S]*scf\.yield [^\n]+ : !pulse\.drive_line, !pulse\.tone, !pulse\.tone/);
  });

  it("uses captured line order and distinct calibrated readouts on the same carrier", () => {
    const a = { ...readout, id: "read_01", line: "r01" };
    const b = { ...readout, id: "read_12", line: "r12" };
    const program = { ...graph, channels: [a, b], operations: [
      { id: "read_first", kind: "measure", channel: a.id, result: "first" },
      { id: "sync", kind: "sync", channels: [a.id, b.id] },
      { id: "read_second", kind: "measure", channel: b.id, result: "second" },
    ] };
    const captured = {
      ...options,
      control_system: { controllers: [{ limits: { readout_lines: [
        { qudit: 0, name: "r12", transition: [1, 2] }, { qudit: 0, name: "r01", transition: [0, 1] },
      ] } }] },
      gate_calibrations: [...options.gate_calibrations, { qudit: 0, gate: "readout", transition: [1, 2],
        pulse: { shape: "readout", duration_ns: 24, amplitude: 0.037 } }],
    };
    const result = generateBrowserVisual(program, captured);
    expect(result.entry).toBe("main");
    expect(result.routine_options.place_qudits).toBe(false);
    expect(result.text).toMatch(/pulse.get_readout_line [^\n]+line = 1 : i64, transition = array<i64: 0, 1>/);
    expect(result.text).toMatch(/pulse.get_readout_line [^\n]+transition = array<i64: 1, 2>/);
    expect(result.text).toContain("arith.constant 48 : i64");
    expect(() => generateBrowserVisual(program, options)).toThrow(/captured readout line named r01/);
    expect(() => generateBrowserVisual({ ...program, channels: [readout, b] }, captured)).toThrow(/name of one captured readout line/);
  });
});

const reusableRead = {
  version: 2, name: "read_block",
  channels: [{ id: "line", kind: "drive", carrier: 0 }, { id: "sensor", kind: "readout", carrier: 0 }],
  parameters: [{ name: "delay_ns", type: "float", unit: "ns", default: 2 },
    { name: "iterations", type: "integer", default: 1 }],
  operations: [
    { id: "delay", kind: "wait", channel: "line", duration_ns: "delay_ns" },
    { id: "align", kind: "sync", channels: ["line", "sensor"] },
    { id: "wave", kind: "waveform", shape: "square", result: "envelope", duration_ns: 4 },
    { id: "measure", kind: "measure", channel: "sensor", waveform: "envelope", result: "measured" },
  ],
  exports: { result: { type: "measurement", value: "measured" } },
};
const readBindings = { channels: { line: drive.id, sensor: readout.id } };
const firstInclude = { id: "first", kind: "include", block: "readout", bindings: {
  ...readBindings, parameters: { delay_ns: "duration" },
}, outputs: { result: "before" } };
const reusableReset = {
  version: 2, name: "reusable_reset", channels: [drive, readout],
  parameters: [{ name: "duration", unit: "ns", default: 4 }],
  blocks: { readout: { program: reusableRead } },
  operations: [
    firstInclude,
    { id: "feedback", kind: "conditional", condition: "before", body: [
      { id: "correction", kind: "square", channel: drive.id, amplitude: Math.PI / 8, duration_ns: 4 },
    ] },
    { id: "second", kind: "include", block: "readout", bindings: readBindings, outputs: { result: "after" } },
  ],
};

describe("reusable browser visual blocks", () => {
  it("gives each invocation a local scope and exports its typed measurement to feedback", () => {
    const result = generateBrowserVisual(reusableReset);
    expect(result.parameters.map(item => item.name)).toEqual(["duration"]);
    expect(result.text).toContain("pulse.is_set");
    expect(result.text).toContain("scf.if");
    expect(result.source_map["first:measure"].start_line).toBeLessThan(result.source_map.feedback.start_line);
    expect(result.source_map["second:measure"].start_line).toBeGreaterThan(result.source_map.feedback.end_line);
    expect(result.source_map.first.end_line).toBe(result.source_map["first:measure"].end_line);
  });

  it("follows nested block libraries when determining the lanes held across a repeat", () => {
    const wrapper = { ...reusableRead, name: "nested", blocks: { inner: reusableRead }, operations: [
      { id: "nested_call", kind: "include", block: "inner", bindings: {
        channels: { line: "line", sensor: "sensor" }, parameters: { delay_ns: "delay_ns" },
      }, outputs: { result: "measured" } },
    ] };
    const result = generateBrowserVisual({ ...reusableReset, blocks: { readout: wrapper }, operations: [
      { id: "rounds", kind: "repeat", count: 2, body: [firstInclude] },
    ] });
    expect(result.text).toContain("scf.for");
    expect(result.text).toContain("iter_args(");
    expect(result.text).toContain("scf.yield");
    expect(result.source_map["first:nested_call:measure"]).toBeDefined();
  });

  it("rejects incompatible channels, units, integer ports, and output type mismatches", () => {
    const input = (operation: unknown) => ({ ...reusableReset, operations: [operation] });
    expect(() => generateBrowserVisual(input({ ...firstInclude, bindings: { channels: { line: readout.id, sensor: readout.id } } })))
      .toThrow(/Channel port line needs a drive channel/);
    expect(() => generateBrowserVisual({ ...reusableReset, parameters: [{ name: "duration", unit: "Hz" }] }))
      .toThrow(/Block parameter delay_ns needs a declared parameter with ns units/);
    expect(() => generateBrowserVisual(input({ ...firstInclude, bindings: { ...readBindings, parameters: { iterations: 1.5 } } })))
      .toThrow(/iterations needs an integer binding/);
    expect(() => generateBrowserVisual({ ...input(firstInclude), blocks: { readout: { ...reusableRead,
      exports: { result: { type: "measurement", value: "envelope" } },
    } } })).toThrow(/envelope must reference an earlier measurement/);
    expect(() => generateBrowserVisual(input({ ...firstInclude, outputs: { unknown: "before" } })))
      .toThrow(/Export port bindings contains unsupported field unknown/);
  });

  it("bounds recursive or deeply nested snapshots", () => {
    const recursive: Record<string, unknown> = { version: 2, name: "recursive", operations: [
      { id: "loop", kind: "include", block: "loop" },
    ] };
    recursive.blocks = { loop: { program: recursive } };
    const root = { ...reusableReset, blocks: { loop: recursive }, operations: [{ id: "start", kind: "include", block: "loop" }] };
    expect(() => generateBrowserVisual(root)).toThrow(/recursively includes itself/);
    let level: Record<string, unknown> = { version: 2, name: "bottom", operations: [] };
    for (let depth = 0; depth < 17; ++depth) level = { version: 2, name: "nested", blocks: { loop: level }, operations: recursive.operations };
    expect(() => generateBrowserVisual({ ...root, blocks: { loop: level } })).toThrow(/nest up to 16 levels/);
  });
});

describe("bounded browser classical feedback", () => {
  const link = { id: "link", kind: "link", index: 0, line: "gpu" };
  const submit = { id: "send", kind: "classical_submit", channel: link.id, function: "provide_delay",
    arguments: [{ type: "float", value: "delay" }], reply: "float", simulator_handler: "identity", result: "pending" };
  const wait = { id: "await", kind: "classical_wait", call: "pending", result: "delay_reply" };
  const graph = { version: 2, name: "classical_delay", channels: [drive, link], parameters: [{ name: "delay", default: 4 }],
    operations: [submit, wait,
      { id: "pause", kind: "variable_wait", channel: drive.id, duration: "delay_reply", min_cycles: 8, max_cycles: 128 },
      { id: "compare", kind: "classical_compare", left: "delay_reply", operator: ">=", right: 8, result: "decision" },
      { id: "respond", kind: "conditional", condition: "decision", body: [
        { id: "pulse", kind: "square", channel: drive.id, duration_ns: 8, amplitude: 0.1 },
      ] },
    ] };

  it("lowers named bounded replies, numeric comparisons and variable durations with compiler timing", () => {
    const result = generateBrowserVisual(graph, { drive_frequencies_hz: [5e9], classical_links: [
      { id: 0, name: "gpu", feedback_ns: 50, slots: 64, slot_bytes: 1024 },
    ] });
    expect(result.entry).toBe("main");
    expect(result.suggested_path).toBe("routines/classical_delay.mlir");
    expect(result.routine_options).toMatchObject({ place_qudits: false, classical_handlers: { provide_delay: { kind: "identity" } } });
    expect(result.text).toMatch(/classical\.callable @provide_delay.*dispatch_key = 1399124986 : i64/);
    expect(result.text).toContain('args = ["f64"], results = ["f64"]');
    expect(result.text).toContain("pulse.qudit_alloc");
    expect(result.text).toContain("classical.submit");
    expect(result.text).toContain("classical.wait");
    expect(result.text).toContain("arith.cmpf oge");
    expect(result.text).toContain("pulse.max_cycles = 128 : i64");
    expect(result.text).not.toContain("start_cycles");
    expect(result.text.split("\n")[result.source_map.send.start_line - 1].trim()).toBe("// Pulse Lab: send");
  });

  it("supports measurement-bit handlers and preserves per-function recipe overrides", () => {
    const result = generateBrowserVisual({ ...graph, channels: [drive, readout, link], operations: [
      { id: "envelope", kind: "waveform", shape: "square", result: "shape" },
      { id: "read", kind: "measure", channel: readout.id, result: "state", waveform: "shape" },
      { ...submit, function: "decode_bit", reply: "bit", simulator_handler: "not_bit", arguments: [{ type: "bits", measurements: ["state"] }] },
      { ...wait, result: "decision" },
      graph.operations[4],
    ] }, { classical_handlers: { decode_bit: { kind: "identity" }, other: { kind: "not_bit" } } });
    expect(result.text).toContain('args = ["bits:1"], results = ["bits:1"]');
    expect(result.text).toMatch(/classical\.wait .*@decode_bit : i1/);
    expect(result.text).toContain("scf.if");
    expect(result.routine_options.classical_handlers).toEqual({ decode_bit: { kind: "identity" }, other: { kind: "not_bit" } });
  });

  it("reports timed waits, retained submits and incompatible handler shapes", () => {
    expect(() => generateBrowserVisual({ ...graph, operations: [submit, { ...wait, timeout_ns: 10, in_time_result: "in_time" }] }))
      .toThrow(/await.*no timeout/);
    expect(() => generateBrowserVisual({ ...graph, operations: [{ id: "repeat", kind: "repeat", count: 2, body: [submit] }] }))
      .toThrow(/send.*distinct sites/);
    expect(() => generateBrowserVisual({ ...graph, operations: [{ ...submit, simulator_handler: "not_bit" }] }))
      .toThrow(/send.*not_bit needs one measurement bit/);
    expect(() => generateBrowserVisual({ ...graph, operations: [submit, wait, { ...wait, id: "second_wait" }] }))
      .toThrow(/second_wait.*has not been consumed/);
  });
});
