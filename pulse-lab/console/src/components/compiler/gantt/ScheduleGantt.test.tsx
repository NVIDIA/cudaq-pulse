// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import ScheduleGantt from "./ScheduleGantt";
import { eventSource, linkLines } from "./scheduleLinks";

const events = [
  { id: "op-0", operation: "drive", channel: "line.0", start_cycles: 0, duration_cycles: 80, start_ns: 0, duration_ns: 40 },
  { id: "op-1", operation: "drive", channel: "line.0", start_cycles: 80, duration_cycles: 24, start_ns: 40, duration_ns: 12 },
  { operation: "probe", channel: "line.2", start_cycles: 104, duration_cycles: 800, start_ns: 52, duration_ns: 400 },
];
const rows = (lines: string[]) => lines.map((text, index) => ({ text, number: index + 1 }));
const mlir = [
  "module {",
  '  // pulse.drive <{id = "op-0", duration_cycles = 80 : i64, start_cycles = 0 : i64}>',
  "  %final, %tone = pulse.drive %left, %second, %t <{duration_cycles = 24 : i64, start_cycles = 80 : i64}>",
  "  %first, %next = pulse.drive %in, %shape, %before <{duration_cycles = 80 : i64, start_cycles = 0 : i64}>",
  '  %p = "pulse.probe"(%readout) <{duration_cycles = 800 : i64, start_cycles = 104 : i64}>',
  "}",
];

describe("schedule ↔ output linking", () => {
  it("links by exact opcode and schedule metadata independent of event and output order", () => {
    const { toLine, toEvent } = linkLines(events, rows(mlir), "scheduled_mlir");
    expect(toLine.get(0)).toBe(4);
    expect(toLine.get(1)).toBe(3);
    expect(toLine.get(2)).toBe(5);
    expect(toEvent.get(5)).toBe(2);
  });

  it("links trace lines by their original event even after filtering", () => {
    const lines = rows(["a", "b", "c"]).filter(row => row.number !== 2);
    const { toLine, toEvent } = linkLines(events, lines, "trace");
    expect(toLine.get(1)).toBeUndefined();
    expect(toLine.get(2)).toBe(2);
    expect(toEvent.get(2)).toBe(2);
  });

  it("distinguishes equal-time branch arms and resolves repeated loop rounds in a verified flat walk", () => {
    const lines = rows([
      "func.func @main() {",
      "  %z = arith.constant 0 : index",
      "  %one = arith.constant 1 : index",
      "  %two = arith.constant 2 : index",
      "  scf.for %i = %z to %two step %one {",
      "    scf.if %measured {",
      "      pulse.drive %a, %then, %t <{duration_cycles = 8 : i64, period_cycles = array<i64: 16>, start_cycles = 0 : i64}>",
      "    } else {",
      "      pulse.drive %a, %else, %t <{duration_cycles = 8 : i64, period_cycles = array<i64: 16>, start_cycles = 0 : i64}>",
      "    }",
      "  }",
      "}",
    ]);
    const events = [0, 0, 16, 16].map(start_cycles => ({ operation: "drive", start_cycles, duration_cycles: 8 }));
    const { toLine, toEvent } = linkLines(events, lines, "scheduled_mlir", lines);
    expect([...toLine]).toEqual([[0, 7], [1, 9], [2, 7], [3, 9]]);
    expect(toEvent.size).toBe(0);
    expect(linkLines([...events].reverse(), lines, "scheduled_mlir", lines).toLine.size).toBe(0);
  });

  it("leaves missing or ambiguous schedule coordinates unlinked", () => {
    const duplicate = { ...events[0], channel: "line.1" };
    expect(linkLines([events[0], duplicate], rows([mlir[3]]), "scheduled_mlir").toLine.size).toBe(0);
    expect(linkLines([events[0]], rows([mlir[3], mlir[3]]), "scheduled_mlir").toLine.size).toBe(0);
    expect(linkLines(events, rows(['  pulse.drive %a, %b, %c {id = "op-0"}']), "scheduled_mlir").toLine.size).toBe(0);
    expect(linkLines(events, rows(mlir), "other").toLine.size).toBe(0);
    expect(linkLines(events, rows(["  scf.for %i = %a to %b step %c {", ...mlir]), "scheduled_mlir").toLine.size).toBe(0);
    expect(linkLines(events, rows(['  "scf.for"(%a, %b, %c) ({', ...mlir]), "scheduled_mlir").toLine.size).toBe(0);
    expect(linkLines(events, rows(["func.func @first()", ...mlir, "func.func @second()"]), "scheduled_mlir").toLine.size).toBe(0);
  });

  it("uses explicit source locations and declines inferred call names", () => {
    const source = { path: "routines/drive.py", line: 23 };
    const known = { ...events[0], source };
    const inferred = { ...events[0], source: { ...source, kind: "unique-input-operation" } };
    const output = [{ number: 11, text: "pulse.drive %a, %b, %c", source }];
    expect(eventSource(known)).toEqual(source);
    expect(eventSource(inferred)).toBeUndefined();
    expect(linkLines([known], output, "other").toLine.get(0)).toBe(1);
    expect(linkLines([inferred], output, "other").toLine.size).toBe(0);
    expect(linkLines([known], [{ ...output[0], text: "pulse.wait %a, %b" }], "other").toLine.size).toBe(0);
    const unrelated = [{ number: 4, text: mlir[3], source: { ...source, line: 24 } }];
    expect(linkLines([known], unrelated, "scheduled_mlir").toLine.size).toBe(0);
  });

  it("reports hover and selection from the bars", () => {
    const onLink = vi.fn();
    const onPick = vi.fn();
    render(<ScheduleGantt events={events} linked={null} onLink={onLink} onPick={onPick} />);
    const bar = screen.getByRole("button", { name: /instruction 2 probe on line\.2 at 52 ns for 400 ns/i });
    fireEvent.pointerEnter(bar);
    fireEvent.click(bar);
    expect(onLink).toHaveBeenCalledWith(2);
    expect(onPick).toHaveBeenCalledWith(2);
  });

  it("places overlapping instructions on separate tracks while reusing a finished track", () => {
    const concurrent = [events[0], { ...events[0], id: "op-branch" }, events[1]];
    render(<ScheduleGantt events={concurrent} linked={null} onLink={vi.fn()} onPick={vi.fn()} />);
    for (const [index, row] of ["0", "1", "0"].entries()) {
      const bar = screen.getByRole("button", { name: new RegExp(`Instruction ${index} drive`) });
      expect(bar.style.getPropertyValue("--gantt-row")).toBe(row);
    }
  });
});
