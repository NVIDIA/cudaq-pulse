// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, within } from "@testing-library/react";
import { beforeEach, expect, it, vi } from "vitest";
import { rpc } from "../../pulse/rpc";
import RecordedMotionRoutes from "./RecordedMotionRoutes";
import { scheduleEvents, type RecordedRun } from "./recordedTypes";

vi.mock("../../pulse/rpc", () => ({ rpc: vi.fn() }));
vi.mock("reactflow", () => ({
  default: ({ edges }: { edges: Array<{ ariaLabel: string }> }) => <>{edges.map((edge, index) =>
    <span key={index}>{edge.ariaLabel}</span>)}</>,
  Background: () => null,
  MarkerType: { ArrowClosed: "arrowclosed" },
}));

const path = "devices/captured.json";
const run: RecordedRun = {
  id: "recorded", action: "compile", status: "succeeded",
  files: { [path]: { revision: "captured" } },
  recipe: { routine: { kind: "mlir", options: { target_profile: path } } },
};
const schedule = {
  clock_ghz: 1,
  motion_events: [
    { operation: "move", line: 0, start_cycles: 0, duration_cycles: 40_000,
      moves: [{ carrier: 0, from: 0, to: 2 }], context: [{ kind: "loop", trips: 3, shift_cycles: 45_000 }] },
    { operation: "move", line: 1, start_cycles: 45_000, duration_cycles: 40_000,
      moves: [{ carrier: 1, from: null, to: 2 }] },
  ],
};

beforeEach(() => { vi.mocked(rpc).mockReset(); });

it("links recorded site coordinates and preserves first-iteration timing while selecting a move", async () => {
  vi.mocked(rpc).mockResolvedValue({ text: JSON.stringify({
    format: "cudaq-pulse.target/1", carrier_ids: [0, 1], sites: [[0, 0], [6, 0], [0, -20]],
  }) });
  const choose = vi.fn();
  render(<RecordedMotionRoutes run={run} schedule={schedule} moves={scheduleEvents(schedule)} onSelect={choose} />);
  const map = await screen.findByRole("region", { name: "Recorded site topology" });
  expect(within(map).getByText("Carrier 0 from Site 0 to Site 2")).toBeVisible();
  expect(screen.getByText("0–40000 cycles")).toBeVisible();
  expect(screen.getByText("0–40000 ns")).toBeVisible();
  expect(screen.getByText("First iteration · 3 trips · shift 45000 cycles")).toBeVisible();
  expect(rpc).toHaveBeenCalledWith("read_snapshot_file", { id: run.id, path });
  fireEvent.change(screen.getByRole("combobox", { name: "Motion instruction" }), { target: { value: "1" } });
  expect(choose).toHaveBeenCalledWith(1);
});

it("shows only recorded endpoints and timing when a capture has no matching device snapshot", () => {
  const moves = scheduleEvents(schedule);
  render(<RecordedMotionRoutes run={{ ...run, files: {} }} schedule={schedule} moves={moves}
    selected={moves[1]} onSelect={vi.fn()} />);
  expect(screen.getByText("Unknown site → Site 2")).toBeVisible();
  expect(screen.getByText("45000–85000 cycles")).toBeVisible();
  expect(screen.getByText("Site coordinates are unavailable for this capture.")).toBeVisible();
  expect(screen.queryByRole("region", { name: "Recorded site topology" })).not.toBeInTheDocument();
  expect(rpc).not.toHaveBeenCalled();
});
