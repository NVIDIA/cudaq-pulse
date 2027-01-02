// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import userEvent from "@testing-library/user-event";
import { layoutSchedule, hitInstruction } from "./scheduleLayout";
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

describe("schedule keyboard and overview", () => {
  it("uses one bar tab stop and navigates by time and channel", async () => {
    const user = userEvent.setup();
    const onLink = vi.fn();
    const onPick = vi.fn();
    render(<ScheduleGantt events={events} linked={null} onLink={onLink} onPick={onPick} />);
    const bars = screen.getAllByRole("button", { name: /^instruction /i });
    expect(bars.map(bar => bar.tabIndex)).toEqual([0, -1, -1]);
    await act(async () => { await user.tab(); }); // Schedule collapse button
    await act(async () => { await user.tab(); });
    expect(bars[0]).toHaveFocus();
    await act(async () => { await user.keyboard("{ArrowRight}"); });
    expect(bars[1]).toHaveFocus();
    expect(onLink).toHaveBeenLastCalledWith(1);
    fireEvent.keyDown(bars[1], { key: "ArrowDown" });
    expect(bars[2]).toHaveFocus();
    expect(onLink).toHaveBeenLastCalledWith(2);
    await act(async () => { await user.keyboard("{Enter}"); });
    expect(onPick).toHaveBeenLastCalledWith(2);
    fireEvent.keyDown(bars[2], { key: "Home" });
    expect(bars[0]).toHaveFocus();
    fireEvent.keyDown(bars[0], { key: "End" });
    expect(bars[2]).toHaveFocus();
    // The next stops resize the pane.
    await act(async () => { await user.tab(); });
    expect(screen.getByRole("separator", { name: "Resize the schedule" })).toHaveFocus();
    await act(async () => { await user.tab(); });
    expect(screen.getByRole("button", { name: "Fit rows" })).toHaveFocus();
  });

  it("bounds per-instruction DOM work for 50,000 events and keeps keyboard picking", async () => {
    const user = userEvent.setup();
    const many = Array.from({ length: 50_000 }, (_, index) => ({ operation: "drive", channel: `line.${index % 4}`, start_ns: index * 2, duration_ns: 1 }));
    const onLink = vi.fn(), onPick = vi.fn();
    const { container } = render(<ScheduleGantt events={many} linked={null} onLink={onLink} onPick={onPick} />);
    expect(screen.getAllByRole("button", { name: /^instruction /i })).toHaveLength(1);
    const paths = [...container.querySelectorAll(".pl-gantt__overview path")];
    expect(paths).toHaveLength(4);
    expect(paths.every(path => path.getAttribute("d")!.split("M").length === 2)).toBe(true);
    await act(async () => { await user.tab(); });
    await act(async () => { await user.tab(); });
    await act(async () => { await user.keyboard("{ArrowRight}"); });
    expect(screen.getByRole("button", { name: /instruction 4 drive/i })).toHaveFocus();
    expect(onLink).toHaveBeenLastCalledWith(4);
    await act(async () => { await user.keyboard("{End}"); });
    await act(async () => { await user.keyboard("{Enter}"); });
    expect(screen.getByRole("button", { name: /instruction 49999 drive/i })).toHaveFocus();
    expect(onPick).toHaveBeenLastCalledWith(49999);
  });

  it("keeps the subpixel pointer hit when browser click coordinates are rounded", () => {
    const many = Array.from({ length: 2001 }, (_, index) => ({ start_ns: index * 2, duration_ns: 1 }));
    const onPick = vi.fn(), onLink = vi.fn();
    const { container } = render(<ScheduleGantt events={many} linked={null} onLink={onLink} onPick={onPick} />);
    const track = container.querySelector(".pl-gantt__track")!;
    vi.spyOn(track, "getBoundingClientRect").mockReturnValue(new DOMRect(0, 0, 1000, 28));
    fireEvent(track, new MouseEvent("pointermove", { bubbles: true, clientX: 100.75, clientY: 14 }));
    expect(onLink).toHaveBeenLastCalledWith(201);
    fireEvent(track, new MouseEvent("pointerdown", { bubbles: true, clientX: 100.75, clientY: 14 }));
    fireEvent.click(track, { clientX: 100, clientY: 14 });
    expect(onPick).toHaveBeenLastCalledWith(201);
  });

  it("preserves first-fit row placement for equal starts, instant events, and overlaps", () => {
    let random = 12345;
    const next = (n: number) => {
      random = (Math.imul(random, 1664525) + 1013904223) >>> 0;
      return random % n;
    };
    for (let trial = 0; trial < 300; trial++) {
      const input = Array.from({ length: 80 }, () => ({ start_ns: next(50), duration_ns: next(15) }));
      const rows: Array<{ start: number; end: number }> = [];
      const expected = input.map((event, index) => ({ ...event, index })).sort((a, b) => a.start_ns - b.start_ns).map(event => {
        const available = rows.findIndex(row => row.end <= event.start_ns && row.start !== event.start_ns);
        const row = available === -1 ? rows.length : available;
        rows[row] = { start: event.start_ns, end: event.start_ns + event.duration_ns };
        return row;
      });
      expect(layoutSchedule(input).lanes[0].chronological.map(item => item.row)).toEqual(expected);
    }
  });

  it("hit tests a sorted overview row without visiting every instruction", () => {
    const { lanes } = layoutSchedule([{ start_ns: 1, duration_ns: 2 }, { start_ns: 9, duration_ns: 0 }, { start_ns: 12, duration_ns: 3 }]);
    const row = lanes[0].rows[0];
    expect(hitInstruction(row, 2, 0.25)?.index).toBe(0);
    expect(hitInstruction(row, 6, 0.25)).toBeUndefined();
    expect(hitInstruction(row, 8.9, 0.25)?.index).toBe(1);
    expect(hitInstruction(row, 14, 0.25)?.index).toBe(2);
  });
});

describe("schedule height", () => {
  // Seventeen qudits, one drive line each.
  const lanes = Array.from({ length: 17 }, (_, qudit) => ({ operation: "drive", channel: `line.${qudit}`,
    start_cycles: 0, duration_cycles: 8, start_ns: 0, duration_ns: 4 }));
  const key = "pulse-lab.schedule-height.default";
  const body = () => screen.getByRole("toolbar", { name: "Scheduled instructions" });
  const handle = () => screen.getByRole("separator", { name: "Resize the schedule" });

  afterEach(() => {
    localStorage.removeItem(key);
    location.hash = "";
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("fits all seventeen rows without an inner scroll and remembers it", async () => {
    render(<ScheduleGantt events={lanes} linked={null} onLink={vi.fn()} onPick={vi.fn()} />);
    expect(body().style.maxHeight).toBe("");
    await userEvent.click(screen.getByRole("button", { name: "Fit rows" }));
    expect(body().style.maxHeight).toBe("none");
    expect(body().style.height).toBe("");
    expect(screen.getByRole("button", { name: "Fit rows" })).toHaveAttribute("aria-pressed", "true");
    expect(handle()).toHaveAttribute("aria-valuetext", "All rows");
    expect(localStorage.getItem(key)).toBe("fit");
  });

  it("resizes from the keyboard", async () => {
    vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue({ height: 144 } as DOMRect);
    render(<ScheduleGantt events={lanes} linked={null} onLink={vi.fn()} onPick={vi.fn()} />);
    handle().focus();
    await userEvent.keyboard("{ArrowDown}");
    expect(body().style.height).toBe("160px");
    await userEvent.keyboard("{Shift>}{ArrowUp}{/Shift}");
    expect(body().style.height).toBe("80px");
    expect(handle()).toHaveAttribute("aria-valuenow", "80");
    await userEvent.keyboard("{Home}");
    expect(body().style.height).toBe("48px");
    await userEvent.keyboard("{End}");
    expect(body().style.maxHeight).toBe("none");
    expect(localStorage.getItem(key)).toBe("fit");
  });

  it("resizes by dragging the handle with a mouse or a finger", () => {
    // jsdom has no PointerEvent: give the handlers one with the pointer fields.
    vi.stubGlobal("PointerEvent", class extends MouseEvent {
      pointerId: number; pointerType: string;
      constructor(type: string, init: PointerEventInit = {}) {
        super(type, init);
        this.pointerId = init.pointerId ?? 0;
        this.pointerType = init.pointerType ?? "mouse";
      }
    });
    vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue({ height: 144 } as DOMRect);
    render(<ScheduleGantt events={lanes} linked={null} onLink={vi.fn()} onPick={vi.fn()} />);
    for (const [pointerType, y, expected] of [["mouse", 80, "224px"], ["touch", -200, "48px"]] as const) {
      fireEvent.pointerDown(handle(), { button: 0, pointerId: 1, pointerType, clientY: 100 });
      fireEvent.pointerMove(handle(), { pointerId: 1, pointerType, clientY: 100 + y });
      fireEvent.pointerUp(handle(), { pointerId: 1, pointerType, clientY: 100 + y });
      expect(body().style.height).toBe(expected);
      expect(localStorage.getItem(key)).toBe(expected.replace("px", ""));
    }
  });

  it("takes the height from a link before the one remembered", () => {
    localStorage.setItem(key, "200");
    const { unmount } = render(<ScheduleGantt events={lanes} linked={null} onLink={vi.fn()} onPick={vi.fn()} />);
    expect(body().style.height).toBe("200px");
    unmount();
    location.hash = "#/?gantt=fit";
    render(<ScheduleGantt events={lanes} linked={null} onLink={vi.fn()} onPick={vi.fn()} />);
    expect(body().style.maxHeight).toBe("none");
  });

  it("follows a link opened in the same page", () => {
    render(<ScheduleGantt events={lanes} linked={null} onLink={vi.fn()} onPick={vi.fn()} />);
    expect(body().style.height).toBe("");
    act(() => {
      location.hash = "#/?gantt=320";
      window.dispatchEvent(new HashChangeEvent("hashchange"));
    });
    expect(body().style.height).toBe("320px");
  });
});
