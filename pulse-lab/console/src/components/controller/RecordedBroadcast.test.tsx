// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterAll, beforeAll, expect, it, vi } from "vitest";
import { rpc } from "../../pulse/rpc";
import RecordedController from "./ControllerTab";
import type { RecordedPoint, RecordedRun } from "./recordedTypes";

vi.mock("../../pulse/rpc", () => ({ rpc: vi.fn(), scopedUrl: (url: string) => url }));
const canvas = vi.hoisted(() => ({
  fillRect: vi.fn(), strokeRect: vi.fn(), fillText: vi.fn(), beginPath: vi.fn(),
  moveTo: vi.fn(), lineTo: vi.fn(), stroke: vi.fn(), save: vi.fn(),
  rect: vi.fn(), clip: vi.fn(), setLineDash: vi.fn(), restore: vi.fn(),
}));
vi.mock("../../hooks/useCanvasResize", async () => {
  const { useRef } = await import("react");
  return { useCanvasResize: () => ({
    canvasRef: useRef<HTMLCanvasElement>(null),
    dimensions: { width: 600, height: 180 },
    prepareCanvas: () => canvas,
  }) };
});

beforeAll(() => {
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
});
afterAll(() => { vi.unstubAllGlobals(); });

it("renders one broadcast in the timeline and inspector and pins its source to the selected run point", async () => {
  const broadcast = { operation: "drive", line: 0, qudit: 0, qudits: [0, 1], start_cycles: 0, duration_cycles: 8,
    operation_id: "shared", source: { path: "routines/shared.mlir", line: 12 } };
  const dedicated = { operation: "drive", line: 1, qudit: 2, start_cycles: 0, duration_cycles: 8 };
  const samples: RecordedPoint[] = [
    { index: 1, schedule: { clock_ghz: 2, events: [broadcast, dedicated] } },
    { index: 2, schedule: { clock_ghz: 2, events: [dedicated] } },
  ];
  const run: RecordedRun = { id: "saved-run", action: "run", status: "succeeded", results: samples.map(({ index }) => ({ index })),
    files: { "routines/shared.mlir": {} }, recipe: { routine: { source: "routines/shared.mlir" } },
    visual_source: { path: "visual/shared.pulse.json", source: "routines/shared.mlir" } };
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    if (method === "get_point") return samples.find(point => point.index === params?.index) as never;
    throw new Error(method);
  });
  render(<MemoryRouter initialEntries={["/run?run=saved-run&point=1"]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
    <RecordedController run={run} runs={[run]} loading={false} selectRun={vi.fn()} refresh={vi.fn()} />
  </MemoryRouter>);

  const inspect = await screen.findByRole("button", { name: "Inspect instruction 0 drive broadcast to q0, q1" });
  expect(screen.getAllByRole("button", { name: /^Inspect instruction \d/ })).toHaveLength(2);
  await waitFor(() => expect(canvas.fillText).toHaveBeenCalledWith(
    "drive · broadcast q0, q1", expect.any(Number), expect.any(Number), expect.any(Number),
  ));
  fireEvent.click(inspect);
  expect(screen.getByText("Selected #0 · drive · broadcast q0, q1 · line 0")).toBeInTheDocument();
  expect(screen.getByText("Broadcast qudits").nextElementSibling).toHaveTextContent("q0, q1");
  expect(screen.getByRole("link", { name: "Open recorded source · line 12" })).toHaveAttribute("href",
    "/?run=saved-run&source=routines%2Fshared.mlir&line=12&point=1");
  expect(screen.getByRole("link", { name: "Open recorded graph" })).toHaveAttribute("href",
    "/?run=saved-run&source=routines%2Fshared.mlir&visual=recorded&operation=shared&point=1");

  fireEvent.change(screen.getByRole("combobox", { name: "Recorded point" }), { target: { value: "2" } });
  fireEvent.click(await screen.findByRole("button", { name: "Inspect instruction 0 drive" }));
  expect(screen.getByText("Qudit").nextElementSibling).toHaveTextContent("2");
  expect(screen.queryByText("Broadcast qudits")).not.toBeInTheDocument();
  expect(screen.getByRole("link", { name: "Open recorded source" })).toHaveAttribute("href",
    "/?run=saved-run&source=routines%2Fshared.mlir&point=2");
  expect(rpc).toHaveBeenCalledWith("get_point", { id: "saved-run", index: 2 });
  expect(screen.queryByText("Controller export partition")).not.toBeInTheDocument();
  expect(screen.queryByText("Requested controller partition")).not.toBeInTheDocument();
});

it("identifies the partition and actual sample rate for each recorded point", async () => {
  const exports = [
    { format: "cudaq-pulse.controller/1", controller: 1, clock_ghz: 2, sample_rate_ghz: 4 },
    { format: "cudaq-pulse.controller/1", controller: 0, clock_ghz: 1, sample_rate_ghz: null },
    { format: "cudaq-pulse.controller/2", controller: { clock_ghz: 2 }, sample_rate_ghz: 3 },
  ];
  const run: RecordedRun = {
    id: "partition-run", action: "run", status: "succeeded", results: exports.map((_, index) => ({ index })),
    recipe: { routine: { options: { controller: { controller: 1 } } } },
  };
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    const index = Number(params?.index);
    if (method === "get_point") return { index, artifacts: ["controller"] } as never;
    if (method === "read_artifact") {
      const text = JSON.stringify(exports[index]);
      return { name: "controller", encoding: "utf-8", size: text.length, text } as never;
    }
    throw new Error(method);
  });
  render(<MemoryRouter initialEntries={["/run?run=partition-run&point=0"]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
    <RecordedController run={run} runs={[run]} loading={false} selectRun={vi.fn()} refresh={vi.fn()} />
  </MemoryRouter>);

  const partitionTerm = "Controller export partition";
  const rateTerm = "Export sample rate";
  const requestedTerm = "Requested controller partition";
  const points = await screen.findByRole("combobox", { name: "Recorded point" });
  expect((await screen.findByText(partitionTerm)).nextElementSibling).toHaveTextContent(/^1$/);
  expect(screen.getByText("Export clock").nextElementSibling).toHaveTextContent("2 GHz");
  expect(screen.getByText(rateTerm).nextElementSibling).toHaveTextContent("4 GSa/s");
  expect(screen.queryByText(requestedTerm)).not.toBeInTheDocument();

  fireEvent.change(points, { target: { value: "1" } });
  expect((await screen.findByText(rateTerm)).nextElementSibling).toHaveTextContent("No samples");
  expect(screen.getByText(partitionTerm).nextElementSibling).toHaveTextContent(/^0$/);
  expect(screen.getByText("Export clock").nextElementSibling).toHaveTextContent("1 GHz");

  fireEvent.change(points, { target: { value: "2" } });
  expect((await screen.findByText(requestedTerm)).nextElementSibling).toHaveTextContent(/^1$/);
  expect(screen.queryByText(partitionTerm)).not.toBeInTheDocument();
  expect(screen.queryByText(rateTerm)).not.toBeInTheDocument();
});

it("groups shared outputs from the artifact and retains separate tone-slot events for each qudit", async () => {
  const exports = [2, 1].map(capacity => ({
    format: "cudaq-pulse.controller/1", controller: 1, clock_ghz: 1,
    lines: [
      { line: 0, role: "drive", qudit: 0, qudits: [0, 1], max_concurrent_tones: capacity },
      { line: 1, role: "drive", qudit: 1, qudits: [1, 0], max_concurrent_tones: capacity },
      { line: 2, role: "drive", qudit: 2, qudits: [2, 3], max_concurrent_tones: 2, broadcast: true },
    ],
    events: [
      { kind: "drive", line: 0, qudit: 0, tone_slot: 0, start_cycles: 0, duration_cycles: 8 },
      { kind: "drive", line: 1, qudit: 1, tone_slot: capacity - 1, start_cycles: capacity === 1 ? 8 : 0, duration_cycles: 6 },
      { kind: "drive", line: 2, qudit: 2, tone_slot: 0, start_cycles: 0, duration_cycles: 4 },
    ],
  }));
  const run: RecordedRun = {
    id: "shared-drive-run", action: "run", status: "succeeded", results: exports.map((_, index) => ({ index })),
  };
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    const index = Number(params?.index);
    if (method === "get_point") return { index, artifacts: ["controller"], schedule: { clock_ghz: 2, events: [
      { operation: "drive", line: 90, qudit: 0, start_cycles: 0, duration_cycles: 16 },
      { operation: "drive", line: 91, qudit: 1, start_cycles: index === 1 ? 16 : 0, duration_cycles: 12 },
    ] } } as never;
    if (method === "read_artifact") {
      const text = JSON.stringify(exports[index]);
      return { name: "controller", encoding: "utf-8", size: text.length, text } as never;
    }
    throw new Error(method);
  });
  render(<MemoryRouter initialEntries={["/run?run=shared-drive-run&point=0"]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
    <RecordedController run={run} runs={[run]} loading={false} selectRun={vi.fn()} refresh={vi.fn()} />
  </MemoryRouter>);

  const output = await screen.findByRole("region", { name: "Recorded shared drive outputs" });
  const table = within(output).getByRole("table", { name: "Tone slots for q0, q1" });
  expect(output).toHaveTextContent("Up to 2 tones at once");
  expect(within(output).getAllByRole("table")).toHaveLength(1);
  expect(within(output).queryByText("q2, q3")).not.toBeInTheDocument();
  const rows = (element: HTMLElement) => within(element).getAllByRole("row").slice(1).map(row =>
    within(row).getAllByRole("cell").map(cell => cell.textContent));
  expect(rows(table)).toEqual([["#0 drive", "q0", "0", "0", "0", "8"], ["#1 drive", "q1", "1", "1", "0", "6"]]);
  expect(screen.getAllByRole("button", { name: /^Inspect instruction \d drive$/ })).toHaveLength(2);
  expect(screen.queryByText(/Broadcast ·/)).not.toBeInTheDocument();

  fireEvent.change(screen.getByRole("combobox", { name: "Recorded point" }), { target: { value: "1" } });
  const updated = await screen.findByRole("table", { name: "Tone slots for q0, q1" });
  expect(rows(updated)).toEqual([["#0 drive", "q0", "0", "0", "0", "8"], ["#1 drive", "q1", "1", "0", "8", "6"]]);
  expect(screen.getByRole("region", { name: "Recorded shared drive outputs" })).toHaveTextContent("Up to 1 tone at once");
});
