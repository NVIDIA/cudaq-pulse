// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterAll, beforeAll, beforeEach, expect, it, vi } from "vitest";
import { rpc } from "../../pulse/rpc";
import RecordedController from "./ControllerTab";
import type { RecordedArtifact, RecordedPoint, RecordedRun } from "./recordedTypes";

vi.mock("../../pulse/rpc", () => ({ rpc: vi.fn(), scopedUrl: (url: string) => url }));
vi.mock("../../hooks/useCanvasResize", async () => {
  const { useRef } = await import("react");
  return { useCanvasResize: () => ({
    canvasRef: useRef<HTMLCanvasElement>(null),
    dimensions: { width: 600, height: 180 },
    prepareCanvas: () => null,
  }) };
});

beforeAll(() => {
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
});
afterAll(() => { vi.restoreAllMocks(); vi.unstubAllGlobals(); });
beforeEach(() => { vi.mocked(rpc).mockReset(); });

const points: RecordedPoint[] = [
  { index: 1, display_point: { duration_ns: 20 }, metrics: { population: 0.25 },
    artifacts: ["controller", "scheduled_mlir", "iq_samples", "density_matrix", "counts.csv", "diagnostics"] },
  { index: 2, display_point: { duration_ns: 40 }, metrics: { population: 0.75 }, artifacts: ["shot_records"] },
];

const run: RecordedRun = {
  id: "saved-results", action: "run", status: "succeeded", recipe: { name: "Sweep", routine: { source: "routines/drive.py" } },
  results: points.map(({ index, display_point }) => ({ index, display_point })), diagnostics: ["internal trace"],
  artifacts: ["telemetry.csv", "generic_mlir"],
};

function artifact(name: string, data: unknown): RecordedArtifact {
  const text = JSON.stringify(data);
  return { encoding: "utf-8", name, size: text.length, text };
}

function Location() {
  const { search, hash } = useLocation();
  return <output aria-label="Location">{search}{hash}</output>;
}

function open(path = "/run?run=saved-results&point=1#recorded-run") {
  render(<MemoryRouter initialEntries={[path]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
    <RecordedController run={run} runs={[run]} loading={false} selectRun={vi.fn()} refresh={vi.fn()} />
    <Location />
  </MemoryRouter>);
}

it("shows metrics and direct links to the recorded plots for the selected point", async () => {
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    if (method === "get_point") return points.find(({ index }) => index === params?.index) as never;
    switch (params?.name) {
      case "controller": return artifact("controller", {
        sample_rate_ghz: 2,
        events: [
          { kind: "drive", line: 0, waveform: { shape: "gaussian" }, samples: { re: [0.1, 0.2] } },
          { kind: "drive", line: 1, waveform: { shape: "drag" }, samples: { re: [0.3, 0.4] } },
        ],
      }) as never;
      case "iq_samples": return artifact("iq_samples", {
        format: "pulse-lab.readout-iq/1",
        measurements: [{ readout: 0, qudit: 0, iteration: [], start_ns: 1, end_ns: 2 }],
        shots: [[[0.2, -0.2, 0]]],
      }) as never;
      case "density_matrix": return artifact("density_matrix", {
        format: "cudaq-pulse.lab.density-matrix/1", source: "direct", dimension: 1,
        row_major: [[1, 0]], modes_fastest_first: [{ carrier: 0, levels: 1 }],
      }) as never;
      default: throw new Error(String(params?.name));
    }
  });
  open();

  const views = within(await screen.findByRole("navigation", { name: "Recorded output views" }));
  expect(views.getByRole("link", { name: "I/Q scatter" })).toHaveAttribute("href", "/run?run=saved-results&point=1#iq");
  expect(views.getByRole("link", { name: "Density matrix" })).toHaveAttribute("href", "/run?run=saved-results&point=1#density-matrix");
  expect(views.getByRole("link", { name: "Waveform envelopes" })).toHaveAttribute("href", "/run?run=saved-results&point=1#envelopes");
  expect(screen.getByText("population").nextElementSibling).toHaveTextContent("0.25");
  expect(await screen.findByRole("img", { name: "I and Q scatter for measurement 1" })).toBeInTheDocument();
  expect(await screen.findByRole("img", { name: "1 by 1 density matrix heatmap, magnitude" })).toBeInTheDocument();
  const envelopes = await screen.findByRole("combobox", { name: "Recorded waveform envelope" });
  expect(screen.getByText("gaussian")).toBeInTheDocument();
  fireEvent.change(envelopes, { target: { value: "1" } });
  expect(screen.getByText("drag")).toBeInTheDocument();
  expect(screen.queryByRole("option", { name: "Follow selected instruction" })).not.toBeInTheDocument();
  expect(screen.queryByText("Waveform definition")).not.toBeInTheDocument();

  expect(screen.getByRole("link", { name: "Download counts.csv" })).toHaveAttribute(
    "href", "/artifact?id=saved-results&name=counts.csv&index=1");
  expect(screen.getByRole("link", { name: "Download telemetry.csv (whole run)" })).toHaveAttribute(
    "href", "/artifact?id=saved-results&name=telemetry.csv");
  expect(screen.queryByText("Recorded pulse timeline")).not.toBeInTheDocument();
  expect(screen.queryByText("Recorded program overview")).not.toBeInTheDocument();
  expect(screen.queryByText("Run diagnostics")).not.toBeInTheDocument();
  expect(screen.queryByRole("link", { name: /scheduled mlir/i })).not.toBeInTheDocument();

  fireEvent.click(views.getByRole("link", { name: "I/Q scatter" }));
  fireEvent.change(screen.getByRole("combobox", { name: "Recorded point" }), { target: { value: "2" } });
  expect(await screen.findByRole("button", { name: "Show shot counts" })).toBeInTheDocument();
  expect(screen.getByLabelText("Location")).toHaveTextContent("?run=saved-results&point=2#iq");
  expect(screen.getByText("population").nextElementSibling).toHaveTextContent("0.75");
  expect(screen.queryByRole("link", { name: "I/Q scatter" })).not.toBeInTheDocument();
  expect(screen.queryByRole("link", { name: "Waveform envelopes" })).not.toBeInTheDocument();
  expect(rpc).not.toHaveBeenCalledWith("read_artifact", { id: run.id, name: "shot_records", index: 2 });
});

it("reports an unavailable historical point without loading another point's outputs", async () => {
  open("/run?run=saved-results&point=0#measurements");
  expect(screen.getByRole("combobox", { name: "Recorded point" })).toHaveDisplayValue("#1 unavailable");
  expect(within(screen.getByRole("region", { name: "Recorded outputs" })).getByRole("status"))
    .toHaveTextContent("This point has no recorded result");
  await waitFor(() => expect(rpc).not.toHaveBeenCalled());
  expect(screen.getByRole("link", { name: "Download telemetry.csv (whole run)" })).toBeInTheDocument();
});
