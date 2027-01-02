// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { act, fireEvent, render, screen } from "@testing-library/react";
import { cloneElement, useState, type ReactElement } from "react";
import { MemoryRouter } from "react-router-dom";
import { beforeAll, expect, it, vi } from "vitest";
import { history } from "../../design/history";
import { analyzePoints } from "../../pulse/browser/analysis";
import { COLORMAP_NAMES, colormapEntries, type Colormap } from "./colormaps";
import Heatmap from "./Heatmap";
import SweepBuilder from "./SweepBuilder";
import SweepResults from "./SweepResults";
import { metricValues, type RecipeFile, type SweepRun } from "./sweepData";
import type { SweepDraft } from "./sweepDrafts";

vi.mock("../../pulse/rpc", () => ({ rpc: vi.fn(() => new Promise(() => {})), scopedUrl: (url: string) => url }));
vi.mock("recharts", async original => {
  const actual = await original<typeof import("recharts")>();
  return { ...actual, ResponsiveContainer: ({ children }: { children: ReactElement }) => cloneElement(children, { width: 400, height: 240 }) };
});
vi.mock("../../stores/experimentStore", () => {
  const state = { setWorkspaceRecipe: vi.fn(), setLearnPanelTopic: vi.fn() };
  return { useExperimentStore: (select: (value: typeof state) => unknown) => select(state) };
});

beforeAll(() => {
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  HTMLCanvasElement.prototype.getContext = (() => null) as never;
});

const heatmap = {
  data: [[0, 1], [2, 3], [4, 5]],
  pointIndices: [[0, 1], [2, 3], [4, 5]],
  xName: "amplitude", yName: "detuning",
  xLabel: "Drive amplitude (V)", yLabel: "Detuning (Hz)", xValues: [0, 1], yValues: [10, 20, 30],
};
const projection = { transposed: false, onTranspose: vi.fn(), sliceKey: "{}" };

it("draws continuous colormaps with the origin at the bottom-left", () => {
  const select = vi.fn();
  const { container } = render(<Heatmap {...projection} heatmapData={heatmap} selectedIndex={null} onSelect={select} controls={null} valueLabel="population" />);
  const colormap = screen.getByRole("combobox", { name: "Colormap" });
  expect(colormap).toHaveValue("Viridis");
  expect([...colormap.querySelectorAll("option")].map(option => option.textContent)).toEqual(
    expect.arrayContaining(["Viridis", "Plasma", "Cividis", "Magma", "Diverging", "Blue", "Gray"]));
  expect(screen.getByText("population", { selector: "p" })).toBeInTheDocument();
  const canvas = screen.getByRole("img", { name: "2D sweep heatmap" });
  fireEvent.keyDown(canvas, { key: "ArrowUp" });
  expect(container.textContent).toContain("Y = 30");
  expect(select).toHaveBeenLastCalledWith(5);
  expect(screen.getByRole("status")).toHaveTextContent("Drive amplitude 1 V, Detuning 30 Hz. population 5.");
  fireEvent.keyDown(canvas, { key: "ArrowDown" });
  fireEvent.keyDown(canvas, { key: "ArrowDown" });
  expect(container.textContent).toContain("Y = 10");
  expect(select).toHaveBeenLastCalledWith(1);
  fireEvent.keyDown(canvas, { key: "ArrowLeft", shiftKey: true });
  expect(screen.getByRole("status")).toHaveTextContent("Selected region: 2 points. Mean 0.5, minimum 0, maximum 1.");
});

function mockHeatmapRaster() {
  const raster = { setTransform: vi.fn(), clearRect: vi.fn(), drawImage: vi.fn(), imageSmoothingEnabled: false, imageSmoothingQuality: "low" };
  const buffer = {
    createImageData: vi.fn((width: number, height: number) => ({ width, height, data: new Uint8ClampedArray(width * height * 4) })),
    putImageData: vi.fn(),
  };
  const overlay = { ...raster, fillRect: vi.fn(), strokeRect: vi.fn(), setLineDash: vi.fn(), beginPath: vi.fn(),
    moveTo: vi.fn(), lineTo: vi.fn(), stroke: vi.fn() };
  const context = vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockImplementation(function (this: HTMLCanvasElement) {
    if (this.getAttribute("aria-label") === "2D sweep heatmap") return raster as unknown as CanvasRenderingContext2D;
    if (this.getAttribute("aria-hidden") === "true") return overlay as unknown as CanvasRenderingContext2D;
    if (!this.getAttribute("aria-label")) return buffer as unknown as CanvasRenderingContext2D;
    return null;
  } as typeof HTMLCanvasElement.prototype.getContext);
  return { raster, buffer, overlay, restore: () => context.mockRestore() };
}

it("reuses the cell raster when changing selection or interpolation", () => {
  const { raster, buffer, overlay, restore } = mockHeatmapRaster();
  try {
    render(<Heatmap {...projection} heatmapData={heatmap} selectedIndex={null} onSelect={vi.fn()} controls={null} valueLabel="population" />);
    const canvas = screen.getByRole("img", { name: "2D sweep heatmap" });
    expect(buffer.putImageData).toHaveBeenCalledTimes(1);
    expect(raster.drawImage).toHaveBeenCalledTimes(1);
    fireEvent.keyDown(canvas, { key: "ArrowLeft", shiftKey: true });
    expect(overlay.strokeRect).toHaveBeenCalledTimes(1);
    expect(buffer.putImageData).toHaveBeenCalledTimes(1);
    expect(raster.drawImage).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole("button", { name: "Smooth" }));
    expect(buffer.putImageData).toHaveBeenCalledTimes(1);
    expect(raster.drawImage).toHaveBeenCalledTimes(2);
    expect(raster.imageSmoothingEnabled).toBe(true);
    fireEvent.change(screen.getByRole("combobox", { name: "Colormap" }), { target: { value: "Magma" } });
    expect(buffer.putImageData).toHaveBeenCalledTimes(2);
    expect(raster.drawImage).toHaveBeenCalledTimes(3);
  } finally {
    restore();
  }
});

it("reuses the raster for linked points in one slice and redraws for a new slice or result", () => {
  const { raster, buffer, restore } = mockHeatmapRaster();
  try {
    const axes = ["amplitude", "detuning", "phase"].map(name => ({ name, values: [0, 1] }));
    const results = Array.from({ length: 8 }, (_, index) => ({
      index, point: { amplitude: index % 2, detuning: Math.floor(index / 2) % 2, phase: Math.floor(index / 4) },
      metrics: { population: [0, 1, 0.4, 0.6][index % 4] },
    }));
    const partial: SweepRun = {
      id: "volume", status: "running", action: "run", recipe_path: "experiments/volume.lab.json", recipe_revision: "r1",
      recipe: { name: "Volume", target: "device", routine: { kind: "mlir", source: "volume.mlir", entry: "run" }, axes },
      point_count: 8, completed_points: 7, results: results.slice(0, 7),
    };
    const select = vi.fn();
    const view = (run: SweepRun, index: number) => <MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <SweepResults run={run} runs={[run]} experimentMode initialPoint={index} onPointSelect={select} />
    </MemoryRouter>;
    const { rerender } = render(view(partial, 0));
    expect(raster.drawImage).toHaveBeenCalledTimes(1);
    expect(buffer.putImageData).toHaveBeenCalledTimes(1);
    rerender(view(partial, 1));
    expect(screen.getByRole("combobox", { name: "Point" })).toHaveValue("1");
    expect(raster.drawImage).toHaveBeenCalledTimes(1);
    expect(buffer.putImageData).toHaveBeenCalledTimes(1);
    rerender(view(partial, 5));
    expect(screen.getByRole("combobox", { name: "phase" })).toHaveValue("1");
    expect(screen.getByRole("combobox", { name: "Point" })).toHaveValue("5");
    expect(raster.drawImage).toHaveBeenCalledTimes(2);
    expect(buffer.putImageData).toHaveBeenCalledTimes(2);
    rerender(view({ ...partial, status: "succeeded", completed_points: 8, results }, 7));
    expect(screen.getByRole("combobox", { name: "Point" })).toHaveValue("7");
    expect(raster.drawImage).toHaveBeenCalledTimes(3);
    expect(buffer.putImageData).toHaveBeenCalledTimes(3);
  } finally {
    restore();
  }
});

it("selects a heatmap region from two corner clicks without dragging", () => {
  const select = vi.fn();
  render(<Heatmap {...projection} heatmapData={heatmap} selectedIndex={null} onSelect={select} controls={null} />);
  const canvas = screen.getByRole("img", { name: "2D sweep heatmap" });
  vi.spyOn(canvas, "getBoundingClientRect").mockReturnValue({
    x: 0, y: 0, top: 0, left: 0, right: 100, bottom: 120, width: 100, height: 120, toJSON() {},
  });
  fireEvent.click(screen.getByRole("button", { name: "Inspect region" }));
  fireEvent.click(canvas, { clientX: 10, clientY: 10 });
  expect(screen.getByText("Select the opposite corner.")).toBeVisible();
  fireEvent.click(canvas, { clientX: 90, clientY: 110 });
  expect(screen.getByRole("status")).toHaveTextContent("Selected region: 6 points.");
  fireEvent.click(screen.getByRole("button", { name: "Open peak point" }));
  expect(select).toHaveBeenCalledWith(5);
});

it("cancels queued hover when switching from pointer to keyboard navigation", () => {
  const request = vi.spyOn(window, "requestAnimationFrame").mockReturnValue(123);
  const cancel = vi.spyOn(window, "cancelAnimationFrame").mockImplementation(() => {});
  try {
    render(<Heatmap {...projection} heatmapData={heatmap} selectedIndex={null} onSelect={vi.fn()} controls={null} />);
    const canvas = screen.getByRole("img", { name: "2D sweep heatmap" });
    vi.spyOn(canvas, "getBoundingClientRect").mockReturnValue(new DOMRect(0, 0, 100, 120));
    fireEvent(canvas, new MouseEvent("pointermove", { bubbles: true, clientX: 10, clientY: 10 }));
    expect(request).toHaveBeenCalledTimes(1);
    fireEvent.keyDown(canvas, { key: "ArrowDown" });
    expect(cancel).toHaveBeenCalledWith(123);
    expect(screen.getByRole("status")).toHaveTextContent("Detuning 10 Hz");
  } finally {
    request.mockRestore();
    cancel.mockRestore();
  }
});

function lightness([r, g, b]: readonly [number, number, number]) {
  const linear = (channel: number) => {
    const value = channel / 255;
    return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
  };
  const y = 0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b);
  return y > 216 / 24389 ? 116 * Math.cbrt(y) - 16 : y * 24389 / 27;
}

it("builds 256-entry perceptual LUTs that match published endpoints and rise in lightness", () => {
  const published = {
    Viridis: [[68, 1, 84], [253, 231, 37]],
    Plasma: [[13, 8, 135], [240, 249, 33]],
    Cividis: [[0, 32, 77], [255, 234, 70]],
    Magma: [[0, 0, 4], [252, 253, 191]],
  } as const;
  for (const name of COLORMAP_NAMES) expect(colormapEntries(name)).toHaveLength(256);
  for (const [name, [first, last]] of Object.entries(published)) {
    const lut = colormapEntries(name as Colormap);
    expect(lut[0]).toEqual(first);
    expect(lut[255]).toEqual(last);
    const levels = lut.map(lightness);
    levels.slice(1).forEach((level, index) => expect(level, `${name}[${index + 1}]`).toBeGreaterThanOrEqual(levels[index] - 0.05));
    expect(levels[255] - levels[0]).toBeGreaterThan(60);
  }
});

it("selects 1-D sweep points with chart dots and a single keyboard stop", async () => {
  await import("./SweepLineCharts");
  const axis = { name: "amplitude", label: "Drive amplitude", unit: "V", start: 0, stop: 1, count: 3 };
  const run: SweepRun = {
    id: "line-run", status: "running", action: "run", recipe_path: "experiments/rabi.lab.json", recipe_revision: "r1",
    recipe: { name: "Rabi", target: "device", routine: { kind: "python", source: "rabi.py", entry: "run" }, axes: [axis] },
    point_count: 3, completed_points: 3,
    results: [0, 0.5, 1].map((amplitude, index) => ({ index, point: { amplitude }, metrics: { population: amplitude * 0.8 } })),
  };
  render(<MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
    <SweepResults run={run} runs={[run]} experimentMode />
  </MemoryRouter>);
  const point = screen.getByRole("combobox", { name: "Point" });
  expect(point).toHaveValue("");
  const plot = await screen.findByRole("group", { name: "Sweep plot" });
  const dots = plot.querySelectorAll(".sweep-line-dot");
  expect(dots).toHaveLength(3);
  expect(plot).toHaveAttribute("tabindex", "0");
  expect(plot.querySelector(".sweep-line-dot[tabindex]")).toBeNull();
  fireEvent.click(dots[1]);
  expect(point).toHaveValue("1");
  expect(dots[1]).toHaveClass("is-selected");
  fireEvent.keyDown(plot, { key: "End" });
  expect(point).toHaveValue("2");
  expect(screen.getByRole("heading", { name: "Point 3" })).toBeInTheDocument();
});

it("picks the diverging map for comparisons", () => {
  render(<Heatmap {...projection} heatmapData={heatmap} selectedIndex={null} onSelect={vi.fn()} controls={null} valueLabel="Δ population" />);
  expect(screen.getByRole("combobox", { name: "Colormap" })).toHaveValue("Diverging");
});

it("matches comparison deltas when string coordinates contain separator characters", () => {
  const first = { x: "foo\u001fy\u001estring:bar", y: "baz" };
  const second = { x: "foo", y: "bar\u001fy\u001estring:baz" };
  const points = [first, second].map((point, index) => ({ index, point, metrics: { population: 0 } }));
  const comparison = {
    matched_points: 2,
    points: [
      { point: first, delta: { population: 0.25 } },
      { point: { y: second.y, x: second.x }, delta: { population: -0.5 } },
    ],
  };
  expect([...metricValues(points, "population", comparison)]).toEqual([[0, 0.25], [1, -0.5]]);
});

it("requires a drive amplitude axis for Rabi analysis in results and the browser runtime", () => {
  const axis = { name: "phase_rad", label: "Displacement phase", unit: "rad" };
  const run: SweepRun = {
    id: "phase-run", status: "succeeded", action: "run", recipe_path: "experiments/phase.lab.json", recipe_revision: "r1",
    recipe: { name: "Displacement cancellation", target: "cat", routine: { kind: "mlir", source: "cat.mlir", entry: "run" }, axes: [axis] },
    point_count: 7, completed_points: 7,
    results: Array.from({ length: 7 }, (_, index) => {
      const phase = index / 20;
      const point = { phase_rad: phase };
      return { index, point, display_point: point, metrics: { population: Math.sin(Math.PI * phase / 0.4) ** 2 } };
    }),
  };
  render(<MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
    <SweepResults run={run} runs={[run]} experimentMode={false} />
  </MemoryRouter>);
  expect(screen.getByRole("button", { name: "Fit Rabi" })).toBeDisabled();
  expect(screen.getByRole("button", { name: "Find peak" })).toBeEnabled();
  const points = run.results!.map(point => ({ ...point, display_point: point.point }));
  expect(() => analyzePoints(points, [axis], { method: "rabi" })).toThrow("drive amplitude");
  expect(analyzePoints(points, [axis], { method: "peak" }).value).toBe(0.2);
  const customAxis = { name: "control", analysis_role: "drive_amplitude" } as const;
  const amplitudePoints = points.map(point => ({ ...point, display_point: { control: point.display_point.phase_rad } }));
  expect(analyzePoints(amplitudePoints, [customAxis], { method: "rabi" }).value).toBeCloseTo(0.2, 4);
});

const record: RecipeFile = {
  path: "experiments/rabi.lab.json", revision: "r1",
  recipe: { name: "Rabi", target: "device", routine: { kind: "python", source: "rabi.py", entry: "run" },
    axes: [{ name: "amplitude", label: "Drive amplitude", unit: "V", start: 0, stop: 1, count: 5 }] },
};

function Builder({ recipe = record.recipe }: { recipe?: RecipeFile["recipe"] }) {
  const [draft, setDraft] = useState<SweepDraft>();
  return <MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
    <SweepBuilder record={{ ...record, recipe }} historyScope="/test" experimentPicker={null} run={null} busy={false} draft={draft} hardwareReview={null}
      onChange={axes => setDraft({ revision: record.revision, axes })} onRebase={vi.fn()} onDiscard={vi.fn()} onAction={vi.fn()}
      onCancel={vi.fn()} onConfirmHardware={vi.fn()} onDismissHardware={vi.fn()} message={null} error={null} />
  </MemoryRouter>;
}

it("shows nested shots only for Python simulations", () => {
  const options = { language: "python", simulation: { shots_count: 7 } };
  const routine = { ...record.recipe.routine, kind: "visual", options };
  const { rerender } = render(<Builder recipe={{ ...record.recipe, routine }} />);
  expect(screen.getByText("Shots per point").nextElementSibling).toHaveTextContent("7");
  rerender(<Builder recipe={{ ...record.recipe, routine, backend: "hardware:example" }} />);
  expect(screen.getByText("Shots per point").nextElementSibling).toHaveTextContent("1");
});

it("edits axes with ruler handles and undoes them", () => {
  history.clear();
  render(<Builder />);
  const stop = screen.getByRole("slider", { name: "Drive amplitude stop handle" });
  expect(stop).toHaveAttribute("aria-valuenow", "1");
  expect(screen.getByRole("slider", { name: "Drive amplitude start handle" })).toBeInTheDocument();
  fireEvent.keyDown(stop, { key: "ArrowRight" });
  expect(screen.getByLabelText("Stop")).toHaveValue("1.01");
  expect(history.snapshot().undoLabel).toBe("edit Drive amplitude stop");
  act(() => { history.undo(); });
  expect(screen.getByLabelText("Stop")).toHaveValue("1");
  expect(screen.getByRole("button", { name: "Run sweep" })).toHaveAttribute("data-command", "run");
  expect(screen.getByRole("button", { name: "Compile" })).toHaveAttribute("data-command-label", "Compile recipe");
});
