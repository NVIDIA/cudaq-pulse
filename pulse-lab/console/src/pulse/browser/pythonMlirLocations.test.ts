// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, it } from "vitest";
import { annotateCapturedPythonMlir, pythonMlirLocations } from "./pythonMlirLocations";

const text = [
  "module {",
  "  %single = pulse.square %0, %1, %2 : i64, f64, f64 -> !pulse.waveform",
  "  %line, %tone = pulse.drive %3, %single, %4 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone",
  "  %out, %last = pulse.drive %line, %single, %tone : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone",
  "}",
].join("\n");

it("keeps repeated drives and unlocated decoded operations aligned with the trace", () => {
  const locations = pythonMlirLocations(text, [
    { operation: "pulse.square", location: null },
    { operation: "pulse.drive", location: { line: 1, column: 1 } },
    { operation: "pulse.drive", location: { line: 3, column: 3 } },
  ]);
  expect(locations).toEqual([{ outputLine: 3, line: 1, column: 1 }, { outputLine: 4, line: 3, column: 3 }]);
  const source = { path: "routines/example.py", text: "drive(a, w)\nif ready:\n  drive(a, w)" };
  expect(annotateCapturedPythonMlir(text, source, locations)?.split("\n").map(line => line.match(/loc\(.*\)/)?.[0]))
    .toEqual([undefined, undefined, 'loc("routines/example.py":1:1)', 'loc("routines/example.py":3:3)', undefined]);
});

it("leaves the output unmapped when decoding changes the traced operations", () => {
  expect(pythonMlirLocations(text, [
    { operation: "pulse.drive", location: { line: 1, column: 1 } },
  ])).toEqual([]);
});

it("does not attach an out-of-bounds location or a location to a comment", () => {
  const source = { path: "example.py", text: "drive(q, envelope)" };
  expect(annotateCapturedPythonMlir(text, source, [{ outputLine: 3, line: 2, column: 1 }])).toBeUndefined();
  expect(annotateCapturedPythonMlir(text, source, [{ outputLine: 1, line: 1, column: 1 }])).toBeUndefined();
});
