// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import ScheduleGantt, { linkLines } from "./ScheduleGantt";

const events = [
  { id: "op-0", operation: "drive", channel: "line.0", start_ns: 0, duration_ns: 40 },
  { id: "op-1", operation: "set_phase", channel: "line.0", start_ns: 40, duration_ns: 0 },
  { operation: "probe", channel: "line.2", start_ns: 52, duration_ns: 400 },
];
const mlir = [
  "module {",
  '  pulse.drive line(0) at 0 for 80 {id = "op-0"}',
  '  pulse.set_phase line(0) at 80 for 0 {id = "op-1"}',
  "  pulse.probe line(2) at 104 for 800",
  "}",
];

describe("schedule ↔ output linking", () => {
  it("links by event ID first and by operation order otherwise", () => {
    const { toLine, toEvent } = linkLines(events, mlir, false);
    expect(toLine.get(0)).toBe(2);
    expect(toLine.get(1)).toBe(3);
    expect(toLine.get(2)).toBe(4);
    expect(toEvent.get(4)).toBe(2);
  });

  it("links trace lines one to one", () => {
    expect(linkLines(events, ["a", "b", "c"], true).toLine.get(2)).toBe(3);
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
});
