// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, it } from "vitest";
import { uniqueMlirOperationLines, uniqueScheduledPythonLines } from "./mlirLineLinks";

it("links preserved Pulse operations across renamed SSA values and added scheduler attributes", () => {
  const source = [
    "func.func @main() {", "  %waveform = pulse.square %duration, %amplitude, %zero",
    "  %end, %finish = pulse.drive %line, %waveform, %tone", "  return", "}",
  ];
  const scheduled = [
    "module {", "  func.func @main() {", "    %1 = pulse.square %c40, %cst, %zero",
    "    %updated_line, %updated_tone = pulse.drive %line, %1, %tone <{start_cycles = 0 : i64}>", "  }", "}",
  ];
  expect([...uniqueMlirOperationLines(source.join("\n"), scheduled)]).toEqual([[3, 2], [4, 3]]);
});

it("skips repeated opcodes and keeps distinct named functions separate", () => {
  const source = [
    "func.func @first() {", " pulse.drive %0", " pulse.drive %1", "}",
    "func.func @second() {", ' "pulse.drive"(%2)', "}",
  ];
  const scheduled = [
    "func.func @first() {", " pulse.drive %0", "}", "func.func @second() {", " pulse.drive %1", "}",
  ];
  expect([...uniqueMlirOperationLines(source.join("\n"), scheduled)]).toEqual([[5, 6]]);
});

it("follows the selected source entry when the ABI renames it to main", () => {
  const source = "func.func @chevron() {\n pulse.drive %0\n}\nfunc.func @main() {\n pulse.drive %1\n}";
  const scheduled = ["func.func @main() {", " pulse.drive %2", "}"];
  expect([...uniqueMlirOperationLines(source, scheduled, "chevron")]).toEqual([[2, 2]]);
});

it("distinguishes repeated drives and their waveforms by the matching SSA producers", () => {
  const source = [
    "func.func @two_drives(%amplitude: f64) {",
    "  %line, %tone = pulse.get_drive_line %qudit",
    "  %first = pulse.square %duration, %fixed, %zero",
    "  %next, %updated = pulse.drive %line, %first, %tone",
    "  %rotated = pulse.shift_phase %updated, %phase",
    "  %second = pulse.square %duration, %amplitude, %zero",
    "  %out, %final = pulse.drive %next, %second, %rotated",
    "}",
  ];
  const output = [
    "func.func @main() {",
    "  %a, %b = pulse.get_drive_line %0",
    "  %c = pulse.square %i, %v, %z",
    "  %d, %e = pulse.drive %a, %c, %b",
    "  %f = pulse.shift_phase %e, %t",
    "  %g = pulse.square %i, %z, %z",
    "  %h, %j = pulse.drive %d, %g, %f",
    "}",
  ];
  const links = uniqueMlirOperationLines(source.join("\n"), output, "two_drives");
  expect([...links].sort(([left], [right]) => left - right)).toEqual([[2, 2], [3, 3], [4, 4], [5, 5], [6, 6], [7, 7]]);
});

const capturedPython = [
  "func.func @main(%amp: f64) {",
  "  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit",
  '  %line, %tone = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone) loc("example.py":5:12)',
  "  %n = arith.constant 48 : i64",
  "  %zero = arith.constant 0.000000e+00 : f64",
  '  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform loc("example.py":8:10)',
  '  %next, %updated = pulse.drive %line, %w, %tone : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone loc("example.py":10:5)',
  '  %end, %final = pulse.drive %next, %w, %updated : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone loc("example.py":14:5)',
  "}",
].join("\n");
const scheduledPython = [
  "func.func @main() {",
  "  %c48 = arith.constant 48 : i64",
  "  %cst = arith.constant 1.000000e-01 : f64",
  "  %cst_0 = arith.constant 0.000000e+00 : f64",
  "  %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit",
  "  %a, %b = pulse.get_drive_line %0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)",
  "  %1 = pulse.square %c48, %cst, %cst_0 : i64, f64, f64 -> !pulse.waveform",
  "  %c, %d = pulse.drive %a, %1, %b <{duration_cycles = 48 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone",
  "  %e, %f = pulse.drive %c, %1, %d <{duration_cycles = 48 : i64, start_cycles = 48 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone",
  "}",
];

it("carries distinct Python locations into scheduled MLIR after binding and SSA renumbering", () => {
  expect([...uniqueScheduledPythonLines(capturedPython, scheduledPython)]).toEqual([[6, 3], [7, 6], [8, 7], [9, 8]]);
});

it("leaves ambiguous and rewritten instructions unlinked without hiding unaffected operations", () => {
  const duplicate = scheduledPython.map(line => line.replace("pulse.drive %c, %1, %d", "pulse.drive %a, %1, %b"));
  expect([...uniqueScheduledPythonLines(capturedPython, duplicate)]).toEqual([[6, 3], [7, 6]]);
  const rewritten = scheduledPython.map(line => line.replace("arith.constant 48", "arith.constant 96"));
  expect([...uniqueScheduledPythonLines(capturedPython, rewritten)]).toEqual([[6, 3]]);
  const retained = [...scheduledPython.slice(0, 7), "  scf.for %counter = %start to %stop step %step {",
    ...scheduledPython.slice(7, 9).map(line => "  " + line), "  }", ...scheduledPython.slice(9)];
  expect([...uniqueScheduledPythonLines(capturedPython, retained)]).toEqual([[6, 3], [7, 6]]);
});

it("maps retained arithmetic and leaves a folded constant without its own source link", () => {
  const captured = [
    "func.func @main() {",
    "  %x = arith.constant 1.0 : f64",
    "  %y = arith.constant 2.0 : f64",
    '  %sum = arith.addf %x, %y : f64 loc("example.py":7:11)',
    '  %value = arith.negf %sum : f64 loc("example.py":8:13)',
    "}",
  ];
  const scheduled = [
    captured[0], captured[2], captured[1],
    "  %tmp = arith.addf %x, %y : f64",
    "  %folded = arith.constant -3.0 : f64",
    "}",
  ];
  expect([...uniqueScheduledPythonLines(captured.join("\n"), scheduled)]).toEqual([[4, 4]]);
});

it("resolves reused SSA names in separate branch arms and follows hoisted constants", () => {
  const captured = [
    "func.func @main() {",
    "  %flag = arith.constant true : i1",
    "  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit",
    "  %line, %tone = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)",
    "  scf.if %flag {",
    "    %n = arith.constant 16 : i64",
    "    %w = pulse.square %n : i64 -> !pulse.waveform",
    '    %a, %b = pulse.drive %line, %w, %tone : !pulse.drive_line, !pulse.waveform, !pulse.tone loc("condition.py":18:9)',
    "  } else {",
    "    %n = arith.constant 12 : i64",
    "    %w = pulse.square %n : i64 -> !pulse.waveform",
    '    %a, %b = pulse.drive %line, %w, %tone : !pulse.drive_line, !pulse.waveform, !pulse.tone loc("condition.py":20:9)',
    "  }",
    "}",
  ];
  const scheduled = [
    ...captured.slice(0, 4),
    "  %c16 = arith.constant 16 : i64",
    "  %c12 = arith.constant 12 : i64",
    captured[4],
    captured[6].replace("%n", "%c16"),
    captured[7].split(" loc")[0],
    captured[8],
    captured[10].replace("%n", "%c12"),
    captured[11].split(" loc")[0],
    ...captured.slice(12),
  ];
  const origins = uniqueScheduledPythonLines(captured.join("\n"), scheduled);
  expect(origins.get(9)).toBe(8);
  expect(origins.get(12)).toBe(12);
});
