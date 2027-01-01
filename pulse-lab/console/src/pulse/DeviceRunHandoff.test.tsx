// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { ReactNode } from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { beforeEach, expect, it, vi } from "vitest";
import type { RecipeFile, SweepRun } from "../components/sweeps/sweepData";
import DeviceWorkspace from "./DeviceWorkspace";
import RunWorkspace from "./RunWorkspace";
import { rpc } from "./rpc";

vi.mock("./rpc", () => ({ rpc: vi.fn() }));
const runtime = vi.hoisted(() => ({ browser: false }));
vi.mock("./runtimeMode", () => ({ get browserRuntime() { return runtime.browser; } }));
vi.mock("../components/controller/ControllerTab", () => ({
  default: ({ actions, run }: { actions: ReactNode; run: SweepRun | null }) => <section>
    {actions}<div>Inspected run {run?.id}</div>
  </section>,
}));
vi.mock("../components/topology/WorkspaceHardwareTab", () => ({
  default: ({ experiment, run, rackNotice }: { experiment: RecipeFile | null; run: SweepRun | null; rackNotice?: ReactNode }) => <section>
    <p>Device source {experiment?.recipe.routine.source}</p><p>Recorded device {run?.id}</p>
    {rackNotice}
  </section>,
}));
beforeEach(() => {
  runtime.browser = false;
  vi.mocked(rpc).mockReset();
});

it("returns from a recorded device to its measurement point and the separate working recipe", async () => {
  const working: RecipeFile = { path: "experiments/new.lab.json", revision: "working",
    recipe: { name: "New MLIR routine", target: "mlir-device", axes: [],
      routine: { kind: "mlir", source: "scripts/new.mlir", entry: "run" } } };
  const previous: RecipeFile = { path: "experiments/previous.lab.json", revision: "previous",
    recipe: { name: "Recorded Python routine", target: "python-device", axes: [{ name: "gain" }],
      routine: { kind: "python", source: "scripts/previous.py", entry: "run" } } };
  const run: SweepRun = { id: "recorded", status: "succeeded", action: "run", recipe_path: previous.path,
    recipe_revision: previous.revision, recipe: previous.recipe, point_count: 2, completed_points: 2,
    results: [{ index: 0, point: { gain: 0 }, metrics: {} }, { index: 1, point: { gain: 1 }, metrics: {} }] };
  const workspace = { root: "/scratch/partner", name: "Partner", default_recipe: working.path, environment: {} };
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    if (method === "workspace") return workspace as never;
    if (method === "list_recipes") return [working, previous].map(({ path, recipe }) => ({ path, name: recipe.name })) as never;
    if (method === "list_runs") return [run] as never;
    if (method === "read_recipe") return (params?.path === working.path ? working : previous) as never;
    if (method === "get_run") return run as never;
    if (method === "toolchain_readiness") return { status: "ready", adapter: "mlir", checks: [] } as never;
    throw new Error(method);
  });

  const request = new URLSearchParams({ recipe: working.path, run: run.id, point: "1", view: "measurements" });
  render(<MemoryRouter initialEntries={[`/run?${request}#measurements`]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
    <Routes>
      <Route path="/run" element={<RunWorkspace toolchain={{ version: 0, openSettings: vi.fn() }} />} />
      <Route path="/device" element={<DeviceWorkspace workspace={workspace} refreshWorkspace={vi.fn()} />} />
    </Routes>
  </MemoryRouter>);

  expect(await screen.findByRole("link", { name: "Working experiment device" })).toHaveAttribute("href",
    `/device?${new URLSearchParams({ recipe: working.path })}`);
  fireEvent.click(screen.getByRole("link", { name: "View recorded device" }));
  expect(await screen.findByText("Device source scripts/previous.py")).toBeInTheDocument();
  expect(screen.getByText(`Recorded device ${run.id}`)).toBeInTheDocument();
  expect(screen.getByText(previous.recipe.name)).toBeInTheDocument();
  expect(screen.getByText(/Point 2/)).toBeInTheDocument();
  expect(screen.queryByRole("combobox", { name: "Experiment" })).not.toBeInTheDocument();
  expect(screen.queryByRole("alert")).not.toBeInTheDocument();

  const back = screen.getByRole("link", { name: "Back to recorded run" });
  expect(back).toHaveAttribute("href", `/run?${request}#measurements`);
  fireEvent.click(back);
  await waitFor(() => expect(screen.getByRole("link", { name: "Open in Compiler" })).toHaveAttribute("href",
    `/?${new URLSearchParams({ recipe: working.path })}`));
  expect(screen.queryByRole("combobox", { name: "Experiment" })).not.toBeInTheDocument();
  expect(await screen.findByText(`Inspected run ${run.id}`)).toBeInTheDocument();
  expect(rpc).not.toHaveBeenCalledWith("submit", expect.anything());
  expect(rpc).not.toHaveBeenCalledWith("hardware_preflight", expect.anything());
});

it("offers the related schedulable Device recipe from a concrete browser starter", async () => {
  runtime.browser = true;
  const concrete = { path: "experiments/browser-rabi.lab.json", revision: "recorded-file",
    recipe: { name: "Rabi pulse · Pulse MLIR", target: "device", axes: [],
      routine: { kind: "mlir", source: "routines/rabi.mlir", entry: "main", options: { concrete: true } } } };
  const chevron = { path: "experiments/browser-visual-chevron.lab.json", revision: "chevron",
    recipe: { ...concrete.recipe, name: "Rabi chevron · Pulse Builder", routine: {
      kind: "visual", source: "routines/visual_chevron.pulse.json", entry: "chevron", options: { language: "mlir" },
    } } };
  const companion = { path: "experiments/browser-visual-rabi.lab.json", revision: "companion",
    recipe: { ...chevron.recipe, name: "Rabi pulse · Pulse Builder",
      routine: { ...chevron.recipe.routine, source: "routines/visual_rabi.pulse.json", entry: "visual_rabi" } } };
  const experiments = [concrete, chevron, companion];
  const workspace = { root: "browser/transmons", name: "Transmons", default_recipe: concrete.path, environment: {} };
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    if (method === "list_recipes") return experiments.map(({ path, recipe }) => ({ path, name: recipe.name, ...recipe.routine })) as never;
    if (method === "list_runs") return [] as never;
    if (method === "read_recipe") return experiments.find(item => item.path === params?.path) as never;
    throw new Error(method);
  });
  render(<MemoryRouter initialEntries={["/device#control-composition"]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
    <DeviceWorkspace workspace={workspace} refreshWorkspace={vi.fn()} />
  </MemoryRouter>);

  expect(await screen.findByText("Device source routines/rabi.mlir")).toBeInTheDocument();
  expect(screen.getByText(concrete.recipe.name)).toBeInTheDocument();
  expect(screen.queryByRole("combobox", { name: "Experiment" })).not.toBeInTheDocument();
  const open = screen.getByRole("link", { name: "Open Rabi pulse · Pulse Builder" });
  expect(open).toHaveAttribute("href", `/device?${new URLSearchParams({ recipe: companion.path })}#control-actions`);
  fireEvent.click(open);
  expect(await screen.findByText("Device source routines/visual_rabi.pulse.json")).toBeInTheDocument();
  expect(screen.getByText(companion.recipe.name)).toBeInTheDocument();
  expect(screen.queryByRole("combobox", { name: "Experiment" })).not.toBeInTheDocument();
  expect(screen.queryByRole("link", { name: "Open Rabi pulse · Pulse Builder" })).not.toBeInTheDocument();
});

it.each([
  ["/device?recipe=experiments%2Fremoved.lab.json", "Experiment unavailable: experiments/removed.lab.json."],
  ["/device?run=missing-run", "This recorded run is unavailable for the selected experiment and workspace."],
])("recovers from %s without an experiment picker", async (route, message) => {
  const fixture: RecipeFile = { path: "experiments/default.lab.json", revision: "current",
    recipe: { name: "Workspace experiment", target: "workspace-device", axes: [],
      routine: { kind: "python", source: "routines/default.py", entry: "run" } } };
  const workspace = { root: "/scratch/recovery", name: "Recovery", default_recipe: fixture.path, environment: {} };
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    if (method === "list_recipes") return [{ path: fixture.path, name: fixture.recipe.name }] as never;
    if (method === "list_runs") return [] as never;
    if (method === "read_recipe" && params?.path === fixture.path) return fixture as never;
    throw new Error(method);
  });
  render(<MemoryRouter initialEntries={[route]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
    <DeviceWorkspace workspace={workspace} refreshWorkspace={vi.fn()} />
  </MemoryRouter>);

  expect(await screen.findByRole("alert")).toHaveTextContent(message);
  expect(screen.getByRole("link", { name: "Choose an experiment in Run" })).toHaveAttribute("href", "/run#run");
  expect(rpc).not.toHaveBeenCalledWith("read_recipe", expect.anything());
  fireEvent.click(screen.getByRole("link", { name: "Open workspace device" }));

  expect(await screen.findByText("Device source routines/default.py")).toBeInTheDocument();
  expect(screen.getByText(fixture.recipe.name)).toBeInTheDocument();
  expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  expect(screen.queryByRole("combobox", { name: "Experiment" })).not.toBeInTheDocument();
});
