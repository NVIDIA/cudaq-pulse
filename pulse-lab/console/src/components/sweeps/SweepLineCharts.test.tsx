// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen } from "@testing-library/react";
import { cloneElement, useState, type ComponentProps, type ReactElement } from "react";
import { afterEach, expect, it, vi } from "vitest";
import { LineResults } from "./SweepLineCharts";
import type { SweepRun } from "./sweepData";
import { sampleLine, type LineSample } from "./sweepLineData";

let rendered: LineSample[];

vi.mock("recharts", async original => {
  const actual = await original<typeof import("recharts")>();
  return {
    ...actual,
    ResponsiveContainer: ({ children }: { children: ReactElement }) =>
      cloneElement(children, { width: window.innerWidth, height: 240 }),
    LineChart(props: ComponentProps<typeof actual.LineChart>) {
      rendered = props.data!;
      return <actual.LineChart {...props} />;
    },
  };
});

afterEach(() => { vi.unstubAllGlobals(); });

const run: SweepRun = {
  id: "line", status: "succeeded", action: "run", recipe_path: "sweep.lab.json", recipe_revision: "r1",
  recipe: { name: "Sweep", target: "device", routine: { kind: "python", source: "sweep.py", entry: "run" }, axes: [{ name: "x" }] },
  point_count: 10000, completed_points: 10000,
};

it.each([390, 1440])("bounds the rendered line at %i px while selecting from all 10,000 points", width => {
  vi.stubGlobal("innerWidth", width);
  const values = new Map<number, number>();
  const points = Array.from({ length: 10000 }, (_, index) => {
    const x = (37 * index) % 10000;
    if (x < 6000 || x > 6050) values.set(index, x === 5342 ? 100 : 0);
    return { index, point: { x }, metrics: {} };
  });
  const onSelect = vi.fn();
  function Chart() {
    const [selected, setSelected] = useState<number | null>(null);
    return <LineResults run={run} points={points} values={values} metric="y" selectedIndex={selected}
      onSelect={id => { setSelected(id); onSelect(id); }} />;
  }
  render(<Chart />);
  const plot = screen.getByRole("group", { name: "Sweep plot" });
  const bounds = plot.querySelector("clipPath rect")!;
  const left = Number(bounds.getAttribute("x"));
  const plotWidth = Number(bounds.getAttribute("width"));
  const budget = 4 * plotWidth + 4;
  expect(rendered.length + plot.querySelectorAll("circle").length).toBeLessThanOrEqual(budget);
  expect(rendered[0].x).toBe(0);
  expect(rendered[rendered.length - 1].x).toBe(9999);
  expect(rendered).toContainEqual(expect.objectContaining({ x: 5342, value: 100 }));
  expect(plot.querySelector(".recharts-line-curve")?.getAttribute("d")?.match(/M/g)).toHaveLength(2);
  const gap = rendered.findIndex(sample => sample.value === null);
  expect(rendered[gap - 1].x).toBe(5999);
  expect(rendered[gap + 1].x).toBe(6051);

  function key(key: string, id: number) {
    fireEvent.keyDown(plot, { key });
    expect(onSelect).toHaveBeenLastCalledWith(id);
  }
  key("Home", 0);
  key("ArrowRight", 2973);
  expect(screen.getByRole("status")).toHaveTextContent("Point 2974x 1y 0");
  key("End", 7027);

  // Choose a pixel whose nearest original point was omitted from the line.
  const drawn = new Set(rendered.map(sample => sample.x));
  const pixel = Array.from({ length: plotWidth }, (_, i) => i)
    .find(i => i > 0 && i < plotWidth / 2 && !drawn.has(Math.round(i * 9999 / plotWidth)))!;
  expect(pixel).toBeDefined();
  const x = Math.round(pixel * 9999 / plotWidth);
  const id = points.find(point => point.point.x === x)!.index;
  fireEvent.click(plot.querySelector(".recharts-wrapper")!, { clientX: left + pixel, clientY: 100 });
  expect(onSelect).toHaveBeenLastCalledWith(id);
  expect(screen.getByRole("status")).toHaveTextContent(`Point ${id + 1}x ${x}y 0`);
  key("ArrowLeft", points.find(point => point.point.x === x - 1)!.index);
  key("ArrowRight", id);
  expect(rendered.length + plot.querySelectorAll("circle").length).toBeLessThanOrEqual(budget);

  // A missing measurement is still a selectable sweep point.
  const gapPixel = Math.round(6025 * plotWidth / 9999);
  fireEvent.click(plot.querySelector(".recharts-wrapper")!, { clientX: left + gapPixel, clientY: 100 });
  expect(screen.getByRole("status")).toHaveTextContent(`x ${Math.round(gapPixel * 9999 / plotWidth)}y —`);
  expect(plot.querySelector(".recharts-reference-dot")).toBeNull();
});

it("keeps extrema in x order and preserves the domain across missing endpoints", () => {
  const points = [null, null, 0, 2, 10, 3, -7, 1, null, null].map((value, index) =>
    ({ index, x: index === 9 ? 1000 : index, value }));
  expect(sampleLine(points, 2).map(point => point.x)).toEqual([0, 2, 4, 6, 7, 1000]);
});

it("keeps isolated readings visible without connecting across alternating gaps", () => {
  vi.stubGlobal("innerWidth", 390);
  const points = Array.from({ length: 10000 }, (_, index) => ({ index, point: { x: index }, metrics: {} }));
  const values = new Map(points.filter(p => p.index % 2 === 0).map(p => [p.index, p.index]));
  const { container } = render(<LineResults run={run} points={points} values={values} metric="y"
    selectedIndex={null} onSelect={vi.fn()} />);
  const plotWidth = Number(container.querySelector("clipPath rect")!.getAttribute("width"));
  expect(rendered.length).toBeLessThanOrEqual(4 * plotWidth);
  expect(rendered.every((sample, i) => i % 2 ? sample.value === null : sample.value !== null)).toBe(true);
  expect(container.querySelector(".recharts-line-curve")).toHaveAttribute("stroke-linecap", "round");
});

it("keeps categorical markers and navigation in input order", () => {
  const points = ["z", "a", "m"].map((x, i) => ({ index: 10 + i, point: { x }, metrics: {} }));
  const onSelect = vi.fn();
  render(<LineResults run={run} points={points} values={new Map([[10, 1], [12, 3]])} metric="y"
    selectedIndex={11} onSelect={onSelect} />);
  const plot = screen.getByRole("group", { name: "Sweep plot" });
  const dots = plot.querySelectorAll(".sweep-line-dot");
  expect(dots).toHaveLength(2);
  fireEvent.click(dots[1]);
  expect(onSelect).toHaveBeenLastCalledWith(12);
  fireEvent.keyDown(plot, { key: "ArrowLeft" });
  expect(onSelect).toHaveBeenLastCalledWith(10);
  fireEvent.click(screen.getByRole("button", { name: "Next sweep point" }));
  expect(onSelect).toHaveBeenLastCalledWith(12);
});
