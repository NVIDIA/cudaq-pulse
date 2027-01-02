// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const enginePath = process.argv[2];
assert(enginePath, "Pass the path to the built pulse_engine.mjs");
const { default: createPulseEngine } = await import(pathToFileURL(resolve(enginePath)));
const engine = await createPulseEngine();
assert.equal(engine._cqp_abi_version(), 58);

function call(request) {
  const result = engine.ccall("pulse_engine_run_json", "number", ["string"], [JSON.stringify(request)]);
  assert(result, "The engine could not allocate its response");
  try {
    return JSON.parse(engine.UTF8ToString(result));
  } finally {
    engine._pulse_engine_free_json(result);
  }
}

const source = await readFile(new URL("./browser-rabi.mlir", import.meta.url), "utf8");
const options = { concrete: true, clock_ghz: 2, modes: [0], level_counts: [2],
  drive_scale_rad_per_ns: [1], drive_frequencies_hz: [5e9] };
const request = { action: "run", source, entry: "main", options, points: [{}] };
assert.equal(call({ ...request, source: "invalid Pulse MLIR" }).ok, false);
const compiled = call({ ...request, action: "compile" });
assert.equal(compiled.ok, true, compiled.error);
assert.equal(compiled.schedule.duration_ns, 20);
// Every event line names its role and qudits.
for (const event of compiled.schedule.events) {
  if (typeof event.line !== "number") continue;
  const line = compiled.schedule.lines[event.line];
  assert(line && ["drive", "readout", "coupling"].includes(line.role), `line ${event.line} has a role`);
  if (typeof event.qudit === "number") assert(line.qudits.includes(event.qudit), `line ${event.line} reaches qudit ${event.qudit}`);
}
assert.match(compiled.artifacts.scheduled_mlir, /pulse\.drive/);
assert.equal(JSON.parse(compiled.artifacts.controller).format, "cudaq-pulse.controller/1");

const compactOptions = { ...options, controller: { version: 2, sample_rate_ghz: 4 } };
const compact = call({ ...request, action: "compile", options: compactOptions });
assert.equal(compact.ok, true, compact.error);
assert.deepEqual(compact.schedule, compiled.schedule);
const compactProgram = JSON.parse(compact.artifacts.controller);
assert.equal(compactProgram.format, "cudaq-pulse.controller/2");
assert.equal(compactProgram.sample_rate_ghz, 4);
assert.equal(compactProgram.samples.length, 1);
assert.equal(compactProgram.samples[0].re.length, 80);
const noController = call({ ...request, action: "compile", options: { ...compactOptions, controller_export: false } });
assert.equal(noController.ok, true, noController.error);
assert.equal(noController.artifacts.controller, undefined);
assert.equal(noController.artifacts.scheduled_mlir, compiled.artifacts.scheduled_mlir);
assert.deepEqual(noController.schedule, compiled.schedule);
assert.match(call({ ...request, options: { ...options, controller: { version: 2, controller: 1 } } }).error, /index 0/);
assert.match(call({ ...request, options: { ...options, controller: { version: 3 } } }).error, /version must be 1 or 2/);
const longPulse = call({ ...request, action: "compile",
  source: source.replace("constant 40 : i64", "constant 300000 : i64").replace("duration_cycles = 40 :", "duration_cycles = 300000 :"),
  options: compactOptions });
assert.equal(longPulse.ok, true, longPulse.error);
assert.equal(JSON.parse(longPulse.artifacts.controller).samples, undefined);
assert.match(longPulse.diagnostics[0].message, /skipped above 200,000 samples/);

const result = call(request);
assert.equal(result.ok, true, result.error);
const [point] = result.results;
assert.equal(point.schedule.events.filter(event => event.operation === "drive").length, 1);
assert(Math.abs(point.metrics.population - Math.sin(1) ** 2) < 1e-8, JSON.stringify(point.metrics));
assert(Math.abs(point.populations.reduce((sum, population) => sum + population, 0) - 1) < 1e-8);

const unscheduled = source
  .replace(" attributes {pulse.schedule_state = #pulse.schedule_state<timed>}", "")
  .replace("<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>", "");
const scheduled = call({ ...request, source: unscheduled,
  options: { ...options, concrete: false, place_qudits: false } });
assert.equal(scheduled.ok, true, scheduled.error);
assert.match(scheduled.artifacts.scheduled_mlir, /schedule_state<timed>/);
assert.equal(scheduled.schedule.duration_ns, 20);
assert.deepEqual(scheduled.results[0].metrics, point.metrics);

const motionSource = `
module attributes {pulse.moves, pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>, pulse.qudit_count = 1 : i64} {
  func.func @main() {
    %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %m = pulse.get_move_line {line = 0 : i64} : !pulse.move_line

    %prep_ticks = arith.constant 20 : i64
    %prep_len = pulse.duration_from_int %prep_ticks : (i64) -> !pulse.duration
    %prepared = pulse.wait %m, %prep_len : (!pulse.move_line, !pulse.duration) -> !pulse.move_line
    %ticks = arith.constant 40000 : i64
    %length = pulse.duration_from_int %ticks : (i64) -> !pulse.duration
    %m1 = pulse.move %prepared, %length, %q {from_sites = array<i64: 0>, to_sites = array<i64: 4>} : (!pulse.move_line, !pulse.duration, !pulse.qudit) -> !pulse.move_line
    %l, %t = pulse.get_drive_line %q {frequency_hz = 0.0 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %m2, %l1 = pulse.sync %m1, %l : !pulse.move_line, !pulse.drive_line -> !pulse.move_line, !pulse.drive_line
    %count = arith.constant 100 : i64
    %amp = arith.constant 0.01 : f64
    %phase = arith.constant 0.0 : f64
    %w = pulse.square %count, %amp, %phase : i64, f64, f64 -> !pulse.waveform
    %l2, %t1 = pulse.drive %l1, %w, %t : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone

    %m3, %l3 = pulse.sync %m2, %l2 : !pulse.move_line, !pulse.drive_line -> !pulse.move_line, !pulse.drive_line
    %tail_ticks = arith.constant 300 : i64
    %tail_len = pulse.duration_from_int %tail_ticks : (i64) -> !pulse.duration
    %hold = pulse.wait %m3, %tail_len : (!pulse.move_line, !pulse.duration) -> !pulse.move_line
    return
  }
}
`;
const motionOptions = { place_qudits: false, clock_ghz: 1, carriers: [0], drive_frequencies_hz: [0],
  modes: [0], level_counts: [2], t1_ns: [200], dt_ns: 0.25 };
const motionRequest = { action: "compile", source: motionSource, entry: "main", points: [{}], options: motionOptions };
const transport = call(motionRequest);
const waiting = schedule => schedule.events.filter(event => event.operation === "wait" && event.channel === "motion line 0");
const windows = schedule => waiting(schedule).map(event => [event.start_ns, event.duration_ns]);
assert.equal(transport.ok, true, transport.error);
assert.equal(transport.schedule.duration_ns, 40420);
assert.deepEqual(windows(transport.schedule), [[0, 20], [40120, 300]]);
assert.deepEqual(transport.schedule.motion_events.map(event => [event.start_ns, event.duration_ns]), [[20, 40000]]);
assert.match(call({ ...motionRequest, action: "run" }).error, /cannot evolve qudit motion/);

const stationarySource = motionSource.split("\n")
  .filter(line => !line.includes("%ticks =") && !line.includes("%length =") && !line.includes("pulse.move %"))
  .join("\n").replace("pulse.sync %m1,", "pulse.sync %prepared,");
const stationary = call({ ...motionRequest, source: stationarySource, action: "run" });
assert.equal(stationary.ok, true, stationary.error);
const [parked] = stationary.results;
assert.equal(parked.schedule.duration_ns, 420);
assert.deepEqual(windows(parked.schedule), [[0, 20], [120, 300]]);
assert.deepEqual(parked.schedule.motion_events, []);
// Independent pinned native CPU result, including the terminal idle with T1.
assert(Math.abs(parked.metrics.population - 0.04032698961911051) < 1e-12);

const repeatedWait = stationarySource.replace(
  "    %prepared = pulse.wait %m, %prep_len : (!pulse.move_line, !pulse.duration) -> !pulse.move_line",
  `    %zero = arith.constant 0 : index
    %end = arith.constant 3 : index
    %one = arith.constant 1 : index
    %prepared = scf.for %i = %zero to %end step %one iter_args(%m_iter = %m) -> (!pulse.move_line) {
      %m_wait = pulse.wait %m_iter, %prep_len : (!pulse.move_line, !pulse.duration) -> !pulse.move_line
      scf.yield %m_wait : !pulse.move_line
    }`);
const retainedWait = call({ ...motionRequest, source: repeatedWait });
assert.equal(retainedWait.ok, true, retainedWait.error);
assert.equal(retainedWait.schedule.duration_ns, 460);
assert.deepEqual(windows(retainedWait.schedule), [[0, 20], [160, 300]]);
assert.deepEqual(waiting(retainedWait.schedule)[0].context, [{ kind: "loop", trips: 3, shift_cycles: 20 }]);
const skippedWait = call({ ...motionRequest, source: repeatedWait.replace("constant 3 : index", "constant 0 : index") });
assert.equal(skippedWait.ok, true, skippedWait.error);
assert.deepEqual(windows(skippedWait.schedule), [[100, 300]]);

const broadcastSource = await readFile(new URL("./browser-broadcast.mlir", import.meta.url), "utf8");
const broadcastQudits = [0, 1];
const broadcastRequest = { action: "run", source: broadcastSource, entry: "main", points: [{}], shots: 0,
  options: { clock_ghz: 1, place_qudits: false, carriers: broadcastQudits, modes: broadcastQudits,
    level_counts: [2, 2], anharmonicity_hz: [-210e6, -210e6], readout_frequencies_hz: [5e9, 5e9], dt_ns: 0.025 } };
// Pinned native CPU simulation for the same square pulse and physical modes.
const broadcastCases = [
  { drive_scale_rad_per_ns: [1, 1], qudit_frequency_hz: [5e9, 5e9],
    populations: [0.017240515159307964, 0.11406262707006885, 0.11406262707006888, 0.7546342307005537] },
  { drive_scale_rad_per_ns: [1, 0.25], qudit_frequency_hz: [5e9, 5e9],
    populations: [0.11983615093041686, 0.7928316565244224, 0.011466991298960586, 0.07586520124620022] },
  { drive_scale_rad_per_ns: [1, 1], qudit_frequency_hz: [5e9, 5.15e9],
    populations: [0.1249094928100189, 0.8263967028657022, 0.00639364944087601, 0.04230015488340094] },
];
function assertBroadcastSchedule(schedule) {
  assert.deepEqual(schedule.events.map(({ line, qudit, qudits, start_cycles, duration_cycles }) =>
    ({ line, qudit, qudits, start_cycles, duration_cycles })),
  [{ line: 0, qudit: 0, qudits: broadcastQudits, start_cycles: 0, duration_cycles: 8 }]);
}
for (const { populations, ...physical } of broadcastCases) {
  const broadcast = call({ ...broadcastRequest, options: { ...broadcastRequest.options, ...physical,
    drive_frequencies_hz: physical.qudit_frequency_hz } });
  assert.equal(broadcast.ok, true, broadcast.error);
  assertBroadcastSchedule(broadcast.schedule);
  assertBroadcastSchedule(broadcast.results[0].schedule);
  const controller = JSON.parse(broadcast.artifacts.controller);
  assert.equal(controller.lines[0].broadcast, true);
  assert.deepEqual(controller.lines[0].qudits, broadcastQudits);
  assert.deepEqual(controller.events[0].qudits, broadcastQudits);
  assert.equal(broadcast.results[0].populations.length, populations.length);
  for (const [index, value] of broadcast.results[0].populations.entries()) {
    assert(Math.abs(populations[index] - value) < 1e-9, `Broadcast population ${index}: ${value}`);
  }
}
const broadcastCompile = { ...broadcastRequest, action: "compile",
  options: { ...broadcastRequest.options, drive_frequencies_hz: [5e9, 5e9] } };
const delayedBroadcast = call({ ...broadcastCompile,
  source: broadcastSource.replace("qudits = [0, 1]>", "qudits = [0, 1], delay_cycles = 2>") });
assert.equal(delayedBroadcast.ok, true, delayedBroadcast.error);
const delayedController = JSON.parse(delayedBroadcast.artifacts.controller);
assert.deepEqual(delayedController.events[0].qudits, broadcastQudits);
assert.deepEqual(delayedBroadcast.schedule.events[0].qudits, broadcastQudits);
assert.equal(delayedController.events[0].start_cycles, 2);
assert.equal(delayedBroadcast.schedule.events[0].start_cycles, 2);

const mixedDriveSource = broadcastSource.replace("    return", `
    %local, %localTone = pulse.get_drive_line %q0 {line = 1 : i64, frequency_hz = 5.0e+09 : f64}
      : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %localDriven, %localUpdated = pulse.drive %local, %waveform, %localTone
      : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return`);
const mixedDrive = call({ ...broadcastCompile, source: mixedDriveSource });
assert.equal(mixedDrive.ok, true, mixedDrive.error);
assert.deepEqual(mixedDrive.schedule.events.map(({ line, qudit, qudits }) => ({ line, qudit, qudits })),
  [{ line: 0, qudit: 0, qudits: broadcastQudits }, { line: 1, qudit: 0, qudits: undefined }]);

const mixedRatesSource = await readFile(new URL("./browser-mixed-rates.mlir", import.meta.url), "utf8");
const mixedRatesRequest = { action: "run", source: mixedRatesSource, entry: "main", points: [{}], shots: 0,
  options: { clock_ghz: 1, place_qudits: false, carriers: [0, 1], modes: [0, 1], level_counts: [2, 2],
    qudit_frequency_hz: [5e9, 5e9], drive_frequencies_hz: [5e9, 5e9], drive_scale_rad_per_ns: [1, 1],
    dt_ns: 0.025, control_attributes: {
      controllers: [{ grid_cycles: 4 }, { grid_cycles: 12, clock_ratio_numerator: 1, clock_ratio_denominator: 2 }],
      lines: [{ kind: "drive", qudit: 0, owner: 0 }, { kind: "drive", qudit: 1, owner: 1 }],
    } } };
const unsampledRack = call(mixedRatesRequest);
assert.equal(unsampledRack.ok, true, unsampledRack.error);
assert.deepEqual(unsampledRack.schedule.events.map(({ qudit, start_cycles, duration_cycles }) =>
  [qudit, start_cycles, duration_cycles]), [[0, 0, 12], [1, 0, 12]]);
const perControllerRates = [2, 1.5];
function runMixedRates(controller, changes = {}) {
  return call({ ...mixedRatesRequest, options: { ...mixedRatesRequest.options,
    controller: { controller }, controller_sample_rates_ghz: perControllerRates, ...changes } });
}
for (const [index, clock, cycles, samples, amplitude] of [[0, 1, 12, 24, 0.2], [1, 0.5, 6, 18, 0.1]]) {
  const selected = runMixedRates(index);
  assert.equal(selected.ok, true, selected.error);
  assert.deepEqual(selected.schedule, unsampledRack.schedule);
  assert.deepEqual(selected.results[0].populations, unsampledRack.results[0].populations);
  assert.equal(selected.results[0].diagnostics, undefined);
  const program = JSON.parse(selected.artifacts.controller);
  assert.equal(program.format, "cudaq-pulse.controller/1");
  assert.equal(program.controller, index);
  assert.equal(program.clock_ghz, clock);
  assert.equal(program.sample_rate_ghz, perControllerRates[index]);
  assert.equal(program.events.length, 1);
  assert.equal(program.events[0].qudit, index);
  assert.equal(program.events[0].duration_cycles, cycles);
  assert.deepEqual(program.events[0].samples, { re: Array(samples).fill(amplitude), im: Array(samples).fill(0) });
}

const implicitRate = call({ ...mixedRatesRequest,
  source: mixedRatesSource.replace(/^.*(%d0, %t0 =|%d0a, %t0a =).*\n/gm, ""),
  options: { ...mixedRatesRequest.options, controller_sample_rates_ghz: perControllerRates } });
assert.equal(implicitRate.ok, true, implicitRate.error);
const implicitPart = JSON.parse(implicitRate.artifacts.controller);
assert.equal(implicitPart.controller, 1);
assert.equal(implicitPart.sample_rate_ghz, 1.5);
assert.equal(implicitPart.events[0].samples.re.length, 18);

const ambiguousRates = runMixedRates(undefined);
assert.equal(ambiguousRates.ok, true, ambiguousRates.error);
assert.equal(ambiguousRates.artifacts.controller, undefined);
assert.match(ambiguousRates.results[0].diagnostics[0].message, /pass controller=/);
const invalidRates = runMixedRates(0, { controller_sample_rates_ghz: [2] });
assert.equal(invalidRates.ok, false);
assert.match(invalidRates.error, /one positive waveform sample rate per composed controller/);

const fractionalRate = runMixedRates(1, { controller_sample_rates_ghz: [2, 0.75] });
assert.equal(fractionalRate.ok, true, fractionalRate.error);
assert.deepEqual(fractionalRate.schedule, unsampledRack.schedule);
assert.deepEqual(fractionalRate.results[0].populations, unsampledRack.results[0].populations);
assert.equal(fractionalRate.artifacts.controller, runMixedRates(1, { controller_sample_rates_ghz: undefined }).artifacts.controller);
const fractionalPart = JSON.parse(fractionalRate.artifacts.controller);
assert.equal(fractionalPart.sample_rate_ghz, null);
assert.equal(fractionalPart.events[0].samples, undefined);
assert.match(fractionalRate.results[0].diagnostics[0].message, /Controller 1 waveform preview: .*whole multiple of the clock/);

const limitedRate = runMixedRates(0, { controller_sample_rates_ghz: [20000, 1.5] });
assert.equal(limitedRate.ok, true, limitedRate.error);
assert.equal(JSON.parse(limitedRate.artifacts.controller).sample_rate_ghz, null);
assert.match(limitedRate.results[0].diagnostics[0].message, /skipped above 200,000 samples/);
const selectedSmallRate = runMixedRates(1, { controller_sample_rates_ghz: [20000, 1.5] });
assert.equal(selectedSmallRate.ok, true, selectedSmallRate.error);
assert.equal(JSON.parse(selectedSmallRate.artifacts.controller).events[0].samples.re.length, 18);

const serialSharedSource = await readFile(new URL("./browser-shared-drive.mlir", import.meta.url), "utf8");
const overlapSharedSource = serialSharedSource.replace(/^.*%joined0, %joined1 = pulse\.sync.*\n/m, "")
  .replace("pulse.drive %joined1,", "pulse.drive %line1,");
const distinctSharedSource = serialSharedSource.replace("%q1 {frequency_hz = 5.0e+09", "%q1 {frequency_hz = 5.1e+09");
const sharedOwners = owner => ({ controllers: owner ? [{}, {}] : [{}],
  lines: [0, 1].map(qudit => ({ kind: "drive", qudit, owner })) });
const sharedLine = { owner: 0, qudits: [0, 1], max_concurrent_tones: 1, clock_ghz: 1,
  sample_rate_ghz: 2, samples_num: 2, samples_den: 1 };
const sharedRequest = { action: "run", source: serialSharedSource, entry: "main", points: [{}], shots: 0,
  options: { clock_ghz: 1, place_qudits: false, carriers: [0, 1], modes: [0, 1], level_counts: [2, 2],
    qudit_frequency_hz: [5e9, 5e9], drive_frequencies_hz: [5e9, 5e9], drive_scale_rad_per_ns: [1, 1],
    dt_ns: 0.025, sample_rate_ghz: 2, control_attributes: sharedOwners(0), shared_drive_lines: [sharedLine] } };
function rejectShared(source, settings, diagnostic, action = "run") {
  const out = call({ ...sharedRequest, action, source, options: { ...sharedRequest.options, ...settings } });
  assert.equal(out.ok, false, JSON.stringify(out));
  assert.match(out.error, diagnostic);
}
rejectShared(overlapSharedSource, {}, /plays 2 tones at once from cycle 0.*at most 1/);
rejectShared(overlapSharedSource, { controller_export: false }, /plays 2 tones at once from cycle 0.*at most 1/);
rejectShared(overlapSharedSource, { controller: { version: 2 } }, /plays 2 tones at once from cycle 0.*at most 1/);
const sharedCompact = call({ ...sharedRequest, action: "compile",
  options: { ...sharedRequest.options, controller: { version: 2 } } });
assert.equal(sharedCompact.ok, true, sharedCompact.error);
assert.equal(sharedCompact.artifacts.controller, undefined);
assert.match(sharedCompact.diagnostics[0].message, /does not carry composed shared outputs/);
rejectShared(distinctSharedSource, { shared_drive_lines: [{ ...sharedLine, max_frequencies_per_line: 1 }] },
  /2 tone frequencies.*holds 1 per line/, "compile");
rejectShared(serialSharedSource, { own_carrier: true,
  shared_drive_lines: [{ ...sharedLine, max_frequencies_per_line: 1 }] }, /2 tone frequencies.*holds 1 per line/);
rejectShared(serialSharedSource, { shared_drive_lines: [{ ...sharedLine, waveform_memory_samples: 27 }] },
  /its waveforms take 28 samples.*holds 27/);
rejectShared(overlapSharedSource, { control_attributes: sharedOwners(1), controller: { controller: 0 },
  shared_drive_lines: [{ ...sharedLine, owner: 1 }] }, /Controller 1 shared drive line.*plays 2 tones/);
rejectShared(serialSharedSource, { control_attributes: sharedOwners(1) }, /requires distinct logical lines/);
rejectShared(serialSharedSource, { shared_drive_lines: [{ ...sharedLine, samples_num: 1 }] },
  /sample or clock settings inconsistent/);

// Captured native SDK populations and starts for an allowed serial or overlapping group.
const sharedNativePopulations = [0.09659501873361077, 0.6390691633532591, 0.034708123495766484, 0.22962769441736355];
for (const [source, max_concurrent_tones, starts] of [[serialSharedSource, 1, [0, 8]], [overlapSharedSource, 2, [0, 0]]]) {
  const settings = { ...sharedRequest.options, shared_drive_lines: [
    { ...sharedLine, max_concurrent_tones, max_frequencies_per_line: 1, waveform_memory_samples: 28 },
  ] };
  const validated = call({ ...sharedRequest, source, options: settings });
  assert.equal(validated.ok, true, validated.error);
  assert.deepEqual(validated.schedule.events.filter(event => event.operation === "drive").map(event => event.start_cycles), starts);
  const baseline = call({ ...sharedRequest, source, options: { ...settings, shared_drive_lines: undefined } });
  assert.deepEqual(validated, baseline);
  const artifact = JSON.parse(validated.artifacts.controller);
  assert.deepEqual(artifact.events.filter(event => event.kind === "drive").map(event => event.samples.re.length), [16, 12]);
  for (const [index, value] of validated.results[0].populations.entries())
    assert(Math.abs(sharedNativePopulations[index] - value) < 1e-9, `Shared drive population ${index}: ${value}`);
}
const slowerSharedOwner = sharedOwners(0);
slowerSharedOwner.controllers[0] = { grid_cycles: 2, clock_ratio_numerator: 1, clock_ratio_denominator: 2 };
const slowerSettings = { ...sharedRequest.options, control_attributes: slowerSharedOwner,
  shared_drive_lines: [{ ...sharedLine, clock_ghz: 0.5, waveform_memory_samples: 28 }] };
const slowerShared = call({ ...sharedRequest, options: slowerSettings });
assert.equal(slowerShared.ok, true, slowerShared.error);
const slowerExport = JSON.parse(slowerShared.artifacts.controller);
assert.equal(slowerExport.clock_ghz, 0.5);
assert.deepEqual(slowerExport.events.filter(event => event.kind === "drive").map(event =>
  [event.start_cycles, event.duration_cycles, event.samples.re.length]), [[0, 4, 16], [4, 3, 12]]);
rejectShared(serialSharedSource, { ...slowerSettings,
  shared_drive_lines: [{ ...slowerSettings.shared_drive_lines[0], waveform_memory_samples: 27 }] }, /takes? 28 samples/);

const repeatedSharedSource = serialSharedSource.replace(/^.*%after1, %next1 = pulse\.drive.*$/m, `
    %lower = arith.constant 0 : index
    %upper = arith.constant 2 : index
    %step = arith.constant 1 : index
    %rounds:2 = scf.for %i = %lower to %upper step %step iter_args(%wire = %joined1, %frame = %tone1) -> (!pulse.drive_line, !pulse.tone) {
      %wireAfter, %frameAfter = pulse.drive %wire, %wave1, %frame : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %wireAfter, %frameAfter : !pulse.drive_line, !pulse.tone
    }`);
const repeatedShared = call({ ...sharedRequest, action: "compile", source: repeatedSharedSource });
assert(repeatedShared.ok, repeatedShared.error);
assert.deepEqual(JSON.parse(repeatedShared.artifacts.controller).events.filter(event => event.kind === "drive")
  .map(event => [event.qudit, event.start_cycles, event.duration_cycles]), [[0, 0, 8], [1, 8, 6], [1, 14, 6]]);
const retainedSharedSource = repeatedSharedSource.replace("%upper = arith.constant 2", "%upper = arith.constant 130");
const retainedShared = call({ ...sharedRequest, action: "compile", source: retainedSharedSource });
assert(retainedShared.ok, retainedShared.error);
assert.equal(retainedShared.schedule.layout, "loops");
assert.equal(JSON.parse(retainedShared.artifacts.controller).events.filter(event => event.kind === "drive").length, 131);
const repeatedOverlap = repeatedSharedSource.replace("iter_args(%wire = %joined1", "iter_args(%wire = %line1");
rejectShared(repeatedOverlap, {}, /plays 2 tones at once/, "compile");
const branchedSharedSource = serialSharedSource.replace(/^.*%after1, %next1 = pulse\.drive.*$/m, `
    %read, %readTone = pulse.get_readout_line %q0 {frequency_hz = 6.0e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %readAfter, %readFrame, %outcome = pulse.readout %read, %wave1, %readTone, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %bit = pulse.is_set %outcome : !pulse.measurement -> i1
    %conditional:2 = scf.if %bit -> (!pulse.drive_line, !pulse.tone) {
      %wireAfter, %frameAfter = pulse.drive %joined1, %wave1, %tone1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %wireAfter, %frameAfter : !pulse.drive_line, !pulse.tone
    } else {
      scf.yield %joined1, %tone1 : !pulse.drive_line, !pulse.tone
    }`);
const sharedReadout = sharedOwners(0);
sharedReadout.lines.push({ kind: "readout", qudit: 0, owner: 0 });
const extraDrive =
  "      %other, %otherTone = pulse.drive %joined0, %wave1, %next0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone";
const alternateSharedSource = branchedSharedSource.replace("    } else {", `    } else {\n${extraDrive}`);
const branchSettings = { control_attributes: sharedReadout, readout_frequencies_hz: [6e9, 6e9] };
const alternateShared = call({ ...sharedRequest, source: alternateSharedSource,
  options: { ...sharedRequest.options, ...branchSettings } });
assert(alternateShared.ok, alternateShared.error);
const alternatives = JSON.parse(alternateShared.artifacts.controller).events.filter(event =>
  event.kind === "drive" && event.conditions.length);
assert.equal(alternatives.length, 2);
assert.equal(alternatives[0].start_cycles, alternatives[1].start_cycles);
assert.deepEqual(alternatives.map(event => event.conditions[0].arm), [true, false]);
const branchOverlap = branchedSharedSource.replace("      scf.yield %wireAfter", `${extraDrive}\n      scf.yield %wireAfter`);
rejectShared(branchOverlap, branchSettings, /plays 2 tones at once/, "compile");
const broadcastOnShared = broadcastSource.replace(/,\s+lines = \[#pulse\.line<drive, qudits = \[0, 1\]>\]/, "");
rejectShared(broadcastOnShared, {}, /broadcast drive cannot use a composed independent shared drive line/, "compile");

const parameterized = unscheduled
  .replace("module attributes {", 'module attributes {pulse.param_names = ["amplitude"],')
  .replace("func.func @main() {", "func.func @scan(%q: !pulse.qudit, %amplitude: f64) {")
  .replace(/^\s*%q = pulse\.qudit_alloc.*$/m, "")
  .replace(/^\s*%amplitude = arith\.constant.*$/m, "");
const points = [{ amplitude: 0 }, { amplitude: 0.05 }, { amplitude: 0.1 }];
const sweep = call({ ...request, source: parameterized, entry: "scan", points,
  options: { ...options, concrete: false, carriers: [0] } });
assert.equal(sweep.ok, true, sweep.error);
assert.deepEqual(sweep.results.map(row => row.point), points);
for (const row of sweep.results) {
  const expected = Math.sin(10 * row.point.amplitude) ** 2;
  assert(Math.abs(row.metrics.population - expected) < 1e-8, JSON.stringify(row.metrics));
  assert.equal(row.schedule.duration_ns, 20);
  assert.equal(JSON.parse(row.artifacts.controller).events[0].kind, "drive");
}
assert.equal(call({ ...request, source: parameterized, entry: "scan",
  points: [{}], options: { ...options, concrete: false } }).ok, false);
// Placed on carrier 3, the kernel's qudit argument 0 appears as physical ID 3
// in the events and the line list, so the Lab names rows by carrier ID.
const placedOnThree = call({ ...request, action: "compile", source: parameterized, entry: "scan",
  points: [{ amplitude: 0.05 }], options: { ...options, concrete: false, carriers: [3],
    drive_frequencies_hz: [5e9, 5e9, 5e9, 5e9] } });
assert.equal(placedOnThree.ok, true, placedOnThree.error);
const placedSchedule = placedOnThree.schedule;
const placedDrives = placedSchedule.events.filter(event => event.operation === "drive");
assert(placedDrives.length > 0);
for (const event of placedDrives) {
  assert.equal(event.qudit, 3);
  assert.deepEqual(placedSchedule.lines[event.line], { role: "drive", qudits: [3] });
}

const readoutSource = source.replace("    return", `
    %readLine, %readTone = pulse.get_readout_line %q {frequency_hz = 6.0e+9 : f64}
      : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %readLineAfter, %readToneAfter, %measured = pulse.readout %readLine, %waveform, %readTone, iq
      <{duration_cycles = 40 : i64, start_cycles = 40 : i64}>
      : !pulse.readout_line, !pulse.waveform, !pulse.tone
      -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    return`);
const measured = call({ ...request, source: readoutSource,
  options: { ...options, readout_frequencies_hz: [6e9] } });
assert.equal(measured.ok, true, measured.error);
const [readout] = measured.results;
assert.deepEqual(readout.measurements, [{ readout: 0, iteration: [], qudit: 0, start_ns: 20, end_ns: 40 }]);
assert.equal(readout.branch_count, 2);
assert.deepEqual(readout.branches.map(({ levels }) => levels), [[1], [0]]);
assert(Math.abs(readout.branches[0].probability - Math.sin(1) ** 2) < 1e-8);
assert(Math.abs(readout.metrics.population - Math.sin(1) ** 2) < 1e-8);
const artifact = JSON.parse(readout.artifacts.measurement_branches);
assert.deepEqual(artifact.branches, readout.branches);

const shotRequest = { ...request, source: readoutSource, shots: 64,
  options: { ...options, readout_frequencies_hz: [6e9], seed: 37 } };
const firstShots = call({ ...shotRequest, points: [{}, {}, {}] });
assert.equal(firstShots.ok, true, firstShots.error);
for (const point of firstShots.results) {
  const shotArtifact = JSON.parse(point.artifacts.shot_records);
  assert.equal(point.record_count, 64);
  assert.deepEqual(point.branches, readout.branches);
  assert.deepEqual(shotArtifact.measurements, readout.measurements);
  assert.equal(shotArtifact.records.length, 64);
  assert(shotArtifact.records.every(row => row.length === 1 && [0, 1].includes(row[0])));
}
assert.notEqual(firstShots.results[0].artifacts.shot_records,
  firstShots.results[1].artifacts.shot_records);
const laterShots = call({ ...shotRequest, point_offset: 1, points: [{}, {}] });
assert.equal(laterShots.ok, true, laterShots.error);
assert.deepEqual(laterShots.results, firstShots.results.slice(1));

const sampledRequest = { ...shotRequest, options: { ...shotRequest.options,
  simulation: { branches: "sampled" } } };
const sampled = call(sampledRequest);
assert.equal(sampled.ok, true, sampled.error);
const [sampledPoint] = sampled.results;
const sampledRows = JSON.parse(sampledPoint.artifacts.shot_records).records;
const excited = sampledRows.filter(row => row[0] === 1).length / sampledRows.length;
assert.equal(sampledPoint.metrics.population, excited);
for (const branch of sampledPoint.branches) {
  const count = sampledRows.filter(row => row[0] === branch.levels[0]).length;
  assert.equal(branch.probability, count / sampledRows.length);
}
assert.deepEqual(call(sampledRequest).results, sampled.results);
for (const [method, original] of [["all", shotRequest], ["sampled", sampledRequest]]) {
  const recorded = call({ ...original, options: { ...original.options,
    simulation: { ...original.options.simulation, record_density_matrix: true } } });
  assert.equal(recorded.ok, true, recorded.error);
  const recordedPoint = recorded.results[0];
  const matrix = JSON.parse(recordedPoint.artifacts.density_matrix);
  assert.equal(matrix.source, method === "all" ? "exact-ensemble" : "sampled-ensemble");
  assert.deepEqual(matrix.row_major.map(([real]) => real),
    [recordedPoint.populations[0], 0, 0, recordedPoint.populations[1]]);
  assert(matrix.row_major.every(([, imaginary]) => imaginary === 0));
}
assert.equal(call({ ...sampledRequest, shots: 0 }).ok, false);
assert.equal(call({ ...shotRequest, options: { ...shotRequest.options, seed: -1 } }).ok, false);
assert.equal(call({ ...shotRequest, shots: 1_000_001 }).ok, false);
const unseeded = call({ ...shotRequest, shots: 16, options: { ...shotRequest.options, seed: null } });
assert.equal(unseeded.ok, true, unseeded.error);
assert.equal(unseeded.results[0].record_count, 16);

const readoutCheckpoints = readoutSource
  .replace("    %readLineAfter", `
    simulation.expectation <{duration_cycles = 0 : i64, start_cycles = 80 : i64}>
      {number = 0 : i64, operator_name = "number", simulation.qudits = array<i64: 0>}
    %readLineAfter`)
  .replace("    return", `
    %checked = simulation.expectation %readLineAfter <{duration_cycles = 0 : i64, start_cycles = 80 : i64}>
      {number = 1 : i64, operator_name = "parity"}
      : !pulse.readout_line -> !pulse.readout_line
    return`);
const checkpoints = call({ ...request, source: readoutCheckpoints,
  options: { ...options, readout_frequencies_hz: [6e9] } });
assert.equal(checkpoints.ok, true, checkpoints.error);
const [observed] = checkpoints.results;
const expectedNumber = Math.sin(1) ** 2;
assert(Math.abs(observed.metrics.expectation_0 - expectedNumber) < 1e-8);
assert(Math.abs(observed.metrics.expectation_1 - (1 - 2 * expectedNumber)) < 1e-8);
assert.deepEqual(observed.branches, readout.branches);
const sampledCheckpoints = call({ ...shotRequest, source: readoutCheckpoints });
assert.equal(sampledCheckpoints.ok, false);
assert.match(sampledCheckpoints.error, /checkpoints require exact branches and one shot/);

// Pinned SDK oracle: a 16-cycle probe, an 8-cycle acquisition at offset 20,
// and a 2-cycle wait. A 4.25 ns output delay at 2 GHz places the probe at
// cycle 8 and leaves 0.25 ns of fine delay. With 5.5 ns return propagation
// the input window ends at 36 + ceil((5.5 + 0.25) * 2) = 48 cycles.
const rawAcquire = `module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.qudit_count = 1 : i64} {
  func.func @main() {
    %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %r, %t = pulse.get_readout_line %q {frequency_hz = 4.6e9 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %probeCycles = arith.constant 16 : i64
    %weightCycles = arith.constant 8 : i64
    %offset = arith.constant 20 : i64
    %tail = arith.constant 2 : i64
    %zero = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %amplitude = arith.constant 0.1 : f64
    %wave = pulse.square %probeCycles, %amplitude, %zero : i64, f64, f64 -> !pulse.waveform
    %weights = pulse.square %weightCycles, %one, %zero : i64, f64, f64 -> !pulse.waveform
    %r1, %t1, %probe = pulse.probe %r, %wave, %t : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.probe
    %outcome = pulse.acquire %probe, %offset, %weights, levels(%zero, %zero, %zero, %one, %zero, %zero) : i64 -> !pulse.measurement
    %delay = pulse.duration_from_int %tail : (i64) -> !pulse.duration
    %r2 = pulse.wait %r1, %delay : (!pulse.readout_line, !pulse.duration) -> !pulse.readout_line
    return
  }
}`;
const rawRequest = { ...request, action: "compile", source: rawAcquire,
  options: { ...options, concrete: false, place_qudits: false } };
const rawWithoutComposition = call(rawRequest);
assert(rawWithoutComposition.ok, rawWithoutComposition.error);
assert.equal(rawWithoutComposition.schedule.duration_ns, 9);
assert.deepEqual(JSON.parse(rawWithoutComposition.artifacts.acquisition_windows), {
  format: "pulse-lab.acquisition-windows/1", clock_ghz: 2,
  windows: [{ qudit: 0, end_cycles: 28, rounds: [] }],
});
const rawComposedRequest = { ...rawRequest, options: { ...rawRequest.options,
  control_attributes: {
    controllers: [{ grid_cycles: 2, acquisition_stop_dead_cycles: 6 }],
    lines: [{ kind: "readout", qudit: 0, owner: 0, delay_cycles: 8, fine_delay_ns: 0.25, return_delay_ns: 5.5 }],
  },
} };
const rawComposed = call(rawComposedRequest);
assert(rawComposed.ok, rawComposed.error);
assert.equal(rawComposed.schedule.duration_ns, 13);
assert.equal(rawComposed.schedule.events.find(event => event.operation === "probe").start_cycles, 8);
assert.equal(rawComposed.schedule.acquisition_end_cycles, 54);
assert.equal(rawComposed.schedule.raw_shot_duration_ns, 27);
assert.deepEqual(JSON.parse(rawComposed.artifacts.acquisition_windows), {
  format: "pulse-lab.acquisition-windows/1", clock_ghz: 2, acquisition_end_cycles: 54,
  acquisition_stop_dead_cycles: 6, raw_shot_duration_ns: 27,
  windows: [{ qudit: 0, end_cycles: 36, input_end_cycles: 48, return_delay_cycles: 12, rounds: [] }],
});
assert.equal(rawComposed.artifacts.controller, rawWithoutComposition.artifacts.controller);
const rawLongPlayback = call({ ...rawComposedRequest,
  source: rawAcquire.replace("%tail = arith.constant 2", "%tail = arith.constant 100") });
assert(rawLongPlayback.ok, rawLongPlayback.error);
assert.equal(rawLongPlayback.schedule.duration_ns, 62);
assert.equal(rawLongPlayback.schedule.raw_shot_duration_ns, 62);

const classicalOptions = { concrete: true, modes: [0], level_counts: [3],
  anharmonicity_hz: [-183995398.73549747], t1_ns: [29100], t2_ns: [35000],
  thermal_populations: [0.021], dt_ns: 0.025 };
const bitSource = await readFile(new URL("./browser-classical-bit.mlir", import.meta.url), "utf8");
const bitRequest = { ...request, source: bitSource, options: { ...classicalOptions,
  population_level: 0, classical_handlers: { decode_bit: { kind: "not_bit" } } } };
const inverted = call(bitRequest);
assert.equal(inverted.ok, true, inverted.error);
const [bitResult] = inverted.results;
assert.equal(bitResult.branch_count, 9);
assert.equal(bitResult.metrics.simulated_duration_ns, 850.5);
assert(Math.abs(bitResult.metrics.population - 0.013866749283271489) < 1e-8);
assert.deepEqual(JSON.parse(bitResult.artifacts.measurement_branches).branches, bitResult.branches);
for (const branch of bitResult.branches) {
  const input = Number(branch.levels[0] !== 0);
  assert.deepEqual(branch.calls, [{ function: "decode_bit", start_ns: bitResult.measurements[0].end_ns,
    in_time: true, inputs: [[input]], answer: [[1 - input]] }]);
}
const seededBitRequest = { ...bitRequest, shots: 64, options: { ...bitRequest.options, seed: 7 } };
const seededBit = call(seededBitRequest);
assert.equal(seededBit.ok, true, seededBit.error);
const bitRows = JSON.parse(seededBit.results[0].artifacts.shot_records).records;
// The stock Rust ideal readout worker produced these rows with the same seed.
const rustRows = "01 01 11 11 01 01 01 01 01 01 01 11 11 11 11 11 11 01 11 11 11 01 01 01 11 11 01 01 11 01 11 01 " +
  "01 01 11 11 01 11 01 01 11 11 01 01 01 01 11 11 11 11 11 01 01 01 11 01 01 01 11 11 01 01 11 01";
assert.deepEqual(bitRows.map(row => row.join("")), rustRows.split(" "));
const sampledBit = call({ ...seededBitRequest, shots: 4096, options: { ...seededBitRequest.options,
  simulation: { branches: "sampled" } } });
assert.equal(sampledBit.ok, true, sampledBit.error);
const [sampledBitPoint] = sampledBit.results;
const sampledBitRows = JSON.parse(sampledBitPoint.artifacts.shot_records).records;
assert.equal(sampledBitRows.length, 4096);
assert(Math.abs(sampledBitPoint.metrics.population - bitResult.metrics.population) < 0.02);
for (const branch of sampledBitPoint.branches) {
  const count = sampledBitRows.filter(row => row.every((level, index) => level === branch.levels[index])).length;
  assert.equal(branch.probability, count / sampledBitRows.length);
  assert.equal(branch.calls[0].answer[0][0], Number(branch.levels[0] === 0));
}
const missing = call({ ...bitRequest, options: classicalOptions });
assert.equal(missing.ok, false);
assert.match(missing.error, /decode_bit has no simulator handler/);

const delaySource = await readFile(new URL("./browser-classical-delay.mlir", import.meta.url), "utf8");
const delayRequest = { ...request, source: delaySource, options: { ...classicalOptions,
  classical_handlers: { provide_delay: { kind: "identity" } } } };
for (const [reply, literal, duration, population] of [[4, "4.000000e+00", 206.5, 0.020990544606566686],
  [16, "1.600000e+01", 218.5, 0.8605521861460927]]) {
  const source = delaySource.replace("%cst_4 = arith.constant 4.000000e+00", `%cst_4 = arith.constant ${literal}`);
  const outcome = call({ ...delayRequest, source });
  assert.equal(outcome.ok, true, outcome.error);
  const [point] = outcome.results;
  assert.equal(point.metrics.simulated_duration_ns, duration);
  assert(Math.abs(point.metrics.population - population) < 1e-8);
  assert.deepEqual(point.measurements, []);
  assert.deepEqual(JSON.parse(point.artifacts.measurement_branches).branches, [{ probability: 1,
    levels: [], calls: [{ function: "provide_delay", start_ns: 0, in_time: true,
      inputs: [[reply]], answer: [[reply]] }] }]);
}
const numericNotBit = call({ ...delayRequest, options: { ...classicalOptions,
  classical_handlers: { provide_delay: { kind: "not_bit" } } } });
assert.equal(numericNotBit.ok, false);
assert.match(numericNotBit.error, /expects a one-bit input/);
const lookupDelay = values => call({ ...delayRequest, options: { ...classicalOptions,
  classical_handlers: { provide_delay: { kind: "lookup", values } } } });
const remappedDelay = lookupDelay([[4, 16], [16, 4]]);
assert(remappedDelay.ok, remappedDelay.error);
assert.equal(remappedDelay.results[0].metrics.simulated_duration_ns, 218.5);
assert(Math.abs(remappedDelay.results[0].metrics.population - 0.8605521861460927) < 1e-8);
assert.deepEqual(remappedDelay.results[0].branches[0].calls[0].answer, [[16]]);
for (const [values, pattern] of [[[[]], /finite pairs/], [[[4, 16], [4, 8]], /unique inputs/],
  [[[1, 16]], /no reply for input/]]) {
  const response = lookupDelay(values);
  assert.equal(response.ok, false);
  assert.match(response.error, pattern);
}

const allocatedSource = await readFile(new URL("./browser-allocated-sweep.mlir", import.meta.url), "utf8");
const allocatedOptions = { ...delayRequest.options, concrete: false, place_qudits: false };
const allocatedRequest = { ...delayRequest, source: allocatedSource, options: allocatedOptions,
  points: [{ delay_command: 4 }, { delay_command: 16 }] };
const allocated = call(allocatedRequest);
assert.equal(allocated.ok, true, allocated.error);
for (const [index, point] of allocated.results.entries()) {
  const reply = index === 0 ? 4 : 16;
  assert.deepEqual(point.point, { delay_command: reply });
  assert.equal(point.metrics.simulated_duration_ns, index === 0 ? 206.5 : 218.5);
  assert(Math.abs(point.metrics.population - (index === 0 ? 0.020990544606566686 : 0.8605521861460927)) < 1e-8);
  assert.deepEqual(point.branches[0].calls, [{ function: "provide_delay", start_ns: 0,
    in_time: true, inputs: [[reply]], answer: [[reply]] }]);
}
const bound = call({ ...allocatedRequest, options: { ...allocatedOptions, bindings: { delay_command: 4 } },
  points: [{}, { delay_command: 16 }] });
assert.equal(bound.ok, true, bound.error);
assert.deepEqual(bound.results.map(row => row.metrics), allocated.results.map(row => row.metrics));
const extra = call({ ...allocatedRequest, points: [{ delay_command: 4, extra: 1 }] });
assert.equal(extra.ok, false);
assert.match(extra.error, /Unknown Pulse MLIR parameter extra/);
const missingValue = call({ ...allocatedRequest, points: [{ extra: 1 }] });
assert.equal(missingValue.ok, false);
assert.match(missingValue.error, /Missing point value for delay_command/);
for (const action of ["compile", "run"]) {
  const noValues = call({ ...allocatedRequest, action, points: [{}] });
  assert.equal(noValues.ok, false);
  assert.match(noValues.error, /Missing point value for delay_command/);
}
const placement = call({ ...allocatedRequest, options: { ...allocatedOptions, place_qudits: true } });
assert.equal(placement.ok, false);
assert.match(placement.error, /takes no qudits: it allocates its own/);

const idlePair = `module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>,
    pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.0e9, 5.0e9]>,
    pulse.qudit_count = 2 : i64} {
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cycles = arith.constant 80 : i64
    %duration = pulse.duration_from_int %cycles : (i64) -> !pulse.duration
    %a = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %b = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %firstLine, %aTone = pulse.get_drive_line %a {frequency_hz = 5.0e9 : f64}
      : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %bLine, %bTone = pulse.get_drive_line %b {frequency_hz = 5.0e9 : f64}
      : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %aEnd = pulse.wait %firstLine, %duration <{duration_cycles = 80 : i64, start_cycles = 0 : i64}>
      : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %bEnd = pulse.wait %bLine, %duration <{duration_cycles = 80 : i64, start_cycles = 0 : i64}>
      : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    return
  }
}`;
const pairOptions = { ...options, carriers: [0, 1], modes: [0, 1],
  drive_frequencies_hz: [5e9, 5e9], thermal_populations: [1, 0] };
const exchange = call({ ...request, source: idlePair, options: { ...pairOptions,
  level_counts: [2, 2], exchange_couplings: [{ carriers: [0, 1], strength_hz: 5e6 }] } });
assert.equal(exchange.ok, true, exchange.error);
assert(Math.abs(exchange.results[0].populations[2] - Math.sin(2 * Math.PI * 5e6 * 40e-9) ** 2) < 1e-8);
assert(!Object.hasOwn(exchange.results[0].artifacts, "density_matrix"));

const densityOptions = { ...pairOptions, level_counts: [2, 2],
  exchange_couplings: [{ carriers: [0, 1], strength_hz: 5e6 }],
  simulation: { record_density_matrix: true } };
const densitySource = idlePair
  .replace("pulse.qudit_count", 'pulse.param_names = ["idle_cycles"], pulse.qudit_count')
  .replace("func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {", "func.func @main(%length: f64) {")
  .replace("arith.constant 80 : i64", "arith.fptosi %length : f64 to i64")
  .replaceAll(" <{duration_cycles = 80 : i64, start_cycles = 0 : i64}>", "");
const densityRequest = { ...request, source: densitySource, options: { ...densityOptions, concrete: false, place_qudits: false },
  points: [{ idle_cycles: 80 }, { idle_cycles: 120 }] };
const densitySweep = call(densityRequest);
assert.equal(densitySweep.ok, true, densitySweep.error);
for (const [i, densityPoint] of densitySweep.results.entries()) {
  const matrix = JSON.parse(densityPoint.artifacts.density_matrix);
  assert.equal(matrix.format, "cudaq-pulse.lab.density-matrix/1");
  assert.equal(matrix.source, "direct");
  assert.equal(matrix.dimension, 4);
  assert.deepEqual(matrix.modes_fastest_first, [{ carrier: 0, levels: 2 }, { carrier: 1, levels: 2 }]);
  assert.deepEqual(matrix.row_major.filter((_, index) => index % 5 === 0).map(([real]) => real), densityPoint.populations);
  assert(Math.abs(matrix.row_major[6][1] - (i === 0 ? 1 : -1) * Math.sin(0.4 * Math.PI) * Math.cos(0.4 * Math.PI)) < 1e-8);
  assert(Math.abs(matrix.row_major[6][1] + matrix.row_major[9][1]) < 1e-12);
}
const densityCompile = call({ ...densityRequest, action: "compile", points: densityRequest.points.slice(0, 1) });
assert.equal(densityCompile.ok, true, densityCompile.error);
assert.equal((densityCompile.results?.[0] ?? densityCompile).artifacts.density_matrix, undefined);
const invalidDensity = call({ ...request, source: idlePair,
  options: { ...densityOptions, simulation: { record_density_matrix: "yes" } } });
assert.equal(invalidDensity.ok, false);
assert.match(invalidDensity.error, /record_density_matrix must be a Boolean/);

// The idle module declares no exchange metadata. Two storage photons still
// exchange with one buffer photon in the resonant rotating frames.
const twoPhoton = call({ ...request, source: idlePair, options: { ...pairOptions,
  level_counts: [3, 2], qudit_frequency_hz: [5e9, 10e9],
  two_photon_couplings: [{ storage: 0, buffer: 1, strength_hz: 4e6 }] } });
assert.equal(twoPhoton.ok, true, twoPhoton.error);
assert(Math.abs(twoPhoton.results[0].populations[3] - Math.sin(2 * Math.PI * Math.SQRT2 * 4e6 * 40e-9) ** 2) < 1e-8);

console.log(JSON.stringify({ abi: engine._cqp_abi_version(), duration_ns: point.schedule.duration_ns, ...point.metrics }));
