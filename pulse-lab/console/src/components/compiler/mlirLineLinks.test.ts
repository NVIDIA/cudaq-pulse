// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, it } from "vitest";
import { uniqueMlirOperationLines } from "./mlirLineLinks";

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
