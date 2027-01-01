// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { RecipeFile, SweepRun } from "../components/sweeps/sweepData";
import CalibrationWorkspace from "./CalibrationWorkspace";
import { rpc } from "./rpc";

vi.mock("./rpc", () => ({ rpc: vi.fn() }));
beforeEach(() => { vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} }); });
afterEach(() => { vi.unstubAllGlobals(); });

const record: RecipeFile = {
  path: "experiments/isolated-rabi.lab.json",
  revision: "rabi-revision",
  recipe: {
    name: "Isolated Rabi calibration",
    target: "device",
    routine: { kind: "python", source: "rabi.py", entry: "rabi" },
    axes: [{ name: "amplitude", start: 0.1, stop: 0.1, count: 1 }],
  },
};
const run: SweepRun = {
  id: "rabi-run",
  action: "run",
  status: "succeeded",
  recipe_path: record.path,
  recipe_revision: record.revision,
  recipe: record.recipe,
  point_count: 1,
  completed_points: 1,
  results: [{
    index: 0, point: { amplitude: 0.1 }, metrics: { population: 0.6 },
    artifacts: { measurement_branches: { size: 8 }, scheduled_mlir: { size: 10 } },
  }],
};
const workspace = { root: "/lab", name: "Lab", default_recipe: record.path, environment: {} };

it("runs the starter calibration and inspects its attached profile through one recipe selection", async () => {
  const working = { ...record, path: "experiments/main-workflow.lab.json",
    recipe: { ...record.recipe, name: "Main workflow" } };
  const profile = "devices/calibration-system.json";
  const starter = { ...record, recipe: { ...record.recipe, routine: { ...record.recipe.routine, options: { system_file: profile } } } };
  const lab = { ...workspace, default_recipe: working.path, default_calibration_recipe: starter.path };
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    switch (method) {
      case "workspace": return lab as never;
      case "list_recipes": return [working, starter].map(({ path, recipe }) => ({ path, name: recipe.name })) as never;
      case "list_files": return [{ path: profile }, { path: "devices/starter.electronics.json" }] as never;
      case "list_calibrations":
      case "list_runs": return [] as never;
      case "read_recipe": return (params?.path === starter.path ? starter : working) as never;
      case "read_file": return { path: profile, text: "{}", revision: "profile" } as never;
      case "toolchain_readiness": return { status: "ready", adapter: "python", checks: [] } as never;
      default: throw new Error(method);
    }
  });
  function SectionAnchor() {
    return <output aria-label="Section anchor">{useLocation().hash}</output>;
  }
  const query = new URLSearchParams({ recipe: working.path, setup: "starter" });
  render(<MemoryRouter initialEntries={[`/calibration?${query}`]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
    <CalibrationWorkspace workspace={lab} toolchain={{ version: 0, openSettings: vi.fn() }} onRecipeSaved={vi.fn()} />
    <SectionAnchor />
  </MemoryRouter>);

  expect(screen.getByRole("link", { name: "Set up a calibration" })).toHaveAttribute("href", `/calibration?${query}#builder`);
  const picker = await screen.findByRole("combobox", { name: "Calibration recipe" });
  await waitFor(() => expect(picker).toHaveValue(starter.path));
  expect(screen.getByRole("combobox", { name: "Calibration source" })).toHaveDisplayValue(`Experiment profile · ${profile}`);
  expect(screen.queryByRole("option", { name: "devices/starter.electronics.json" })).not.toBeInTheDocument();
  expect(rpc).not.toHaveBeenCalledWith("read_recipe", { path: working.path });
  fireEvent.change(picker, { target: { value: working.path } });
  expect(screen.getByRole("status", { name: "Section anchor" })).toHaveTextContent("#builder");
  await waitFor(() => expect(rpc).toHaveBeenCalledWith("read_recipe", { path: working.path }));
});

it("starts a targeted calibration and links its result back to the full experiment tools", async () => {
  let submitted = false;
  vi.mocked(rpc).mockImplementation(async method => {
    switch (method) {
    case "workspace": return workspace as never;
    case "list_recipes": return [{ path: record.path, name: record.recipe.name }] as never;
    case "list_files":
    case "list_calibrations": return [] as never;
    case "list_runs": return (submitted ? [run] : []) as never;
    case "read_recipe": return record as never;
    case "toolchain_readiness": return { status: "ready", adapter: "python", checks: [] } as never;
    case "submit": submitted = true; return run as never;
    case "get_run": return run as never;
    default: throw new Error(method);
    }
  });
  const query = new URLSearchParams({ recipe: record.path });
  render(<MemoryRouter initialEntries={[`/calibration?${query}`]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
    <CalibrationWorkspace workspace={workspace} toolchain={{ version: 0, openSettings: vi.fn() }} onRecipeSaved={vi.fn()} />
  </MemoryRouter>);

  expect(screen.getByRole("heading", { name: "MLIR calibration database" })).toBeInTheDocument();
  const start = await screen.findByRole("button", { name: "Run calibration" });
  expect(screen.getByRole("combobox", { name: "Calibration recipe" })).toHaveValue(record.path);
  expect(screen.getByRole("link", { name: "Open in Compiler" })).toHaveAttribute("href", `/?${query}`);
  expect(screen.queryByRole("button", { name: "Run sweep" })).not.toBeInTheDocument();
  expect(screen.queryByRole("heading", { name: "What this experiment executes" })).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Edit axes" }));
  expect(screen.getByLabelText("Parameter name")).toHaveValue("amplitude");
  fireEvent.click(start);

  const results = await screen.findByRole("link", { name: "View calibration results" });
  await waitFor(() => expect(results).toHaveAttribute("href",
    `/calibration?${new URLSearchParams({ recipe: record.path, run: run.id })}#heatmap`));
  expect(rpc).toHaveBeenCalledWith("submit", { path: record.path, revision: record.revision, action: "run", approval: undefined });
  expect(await screen.findByRole("link", { name: "Inspect in Run" })).toHaveAttribute("href", "/run?run=rabi-run&point=0");
  expect(screen.queryByText("Readout and feedback")).not.toBeInTheDocument();
  expect(rpc).not.toHaveBeenCalledWith("get_point", expect.anything());
});
