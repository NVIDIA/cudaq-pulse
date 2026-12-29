// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { useState } from "react";
import { Link, MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, expect, it, vi } from "vitest";
import { history } from "../../design/history";
import { PulseRpcError, rpc } from "../../pulse/rpc";
import { deleteSweepDraft, readSweepDraft } from "./sweepDrafts";
import SweepsTab from "./SweepsTab";
import type { Recipe, RecipeFile } from "./sweepData";

vi.mock("../../pulse/rpc", async importOriginal => ({ ...await importOriginal<typeof import("../../pulse/rpc")>(), rpc: vi.fn() }));
vi.mock("../../stores/experimentStore", () => {
  const state = { setWorkspaceRecipe: vi.fn(), setLearnPanelTopic: vi.fn() };
  return { useExperimentStore: (select: (value: typeof state) => unknown) => select(state) };
});

const primary = "experiments/primary.lab.json";
const secondary = "experiments/secondary.lab.json";
const testRoots = new Set<string>();

function fixtures(root: string) {
  testRoots.add(root);
  const recipe: Recipe = {
    name: "Primary", target: "device", backend: "simulator", routine: { kind: "python", source: "routine.py", entry: "pulse" },
    axes: [{ name: "amplitude", start: 0, stop: 1, count: 2 }, { name: "shots_axis", spacing: "values", values: [1, 2] }],
  };
  const records: Record<string, RecipeFile> = {
    [primary]: { path: primary, revision: "saved-1", recipe },
    [secondary]: { path: secondary, revision: "saved-1", recipe: { ...recipe, name: "Secondary" } },
  };
  const calls = vi.mocked(rpc);
  calls.mockReset();
  calls.mockImplementation(async (method, params = {}) => {
    if (method === "workspace") return { root, default_recipe: primary } as never;
    if (method === "list_recipes") return Object.values(records).map(record => ({ path: record.path, name: record.recipe.name })) as never;
    if (method === "list_runs") return [] as never;
    if (method === "read_recipe") return records[String(params.path)] as never;
    if (method === "write_recipe") {
      const path = String(params.path);
      if (params.revision !== records[path].revision) throw new PulseRpcError("The recipe changed on disk.", "conflict");
      records[path] = { path, recipe: params.recipe as Recipe, revision: "saved-after-draft" };
      return records[path] as never;
    }
    if (method === "submit") return {
      id: "simulator-run", action: "run", status: "succeeded", recipe_path: primary,
      recipe_revision: records[primary].revision, recipe: records[primary].recipe, point_count: 4, completed_points: 4,
    } as never;
    throw new Error(method);
  });
  return records;
}

function AppFixture({ externalSave }: { externalSave?: () => void }) {
  const [recipeRevision, setRecipeRevision] = useState(0);
  return <>
    <Link to={`/calibration?recipe=${primary}`}>Go to Calibration</Link>
    <Link to={`/run?recipe=${primary}`}>Go to Run</Link>
    {externalSave && <button type="button" onClick={() => {
      externalSave();
      setRecipeRevision(value => value + 1);
    }}>Apply assistant change</button>}
    <Routes>
      <Route path="/calibration" element={<SweepsTab embedded recipeRevision={recipeRevision} />} />
      <Route path="/run" element={<SweepsTab mode="experiment" embedded recipeRevision={recipeRevision} renderInspection={() => null} />} />
    </Routes>
  </>;
}

function open(externalSave?: () => void) {
  render(<MemoryRouter initialEntries={[`/calibration?recipe=${primary}`]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
    <AppFixture externalSave={externalSave} />
  </MemoryRouter>);
}

function canLeave() {
  const event = new Event("beforeunload", { cancelable: true });
  window.dispatchEvent(event);
  return !event.defaultPrevented;
}

afterEach(() => {
  history.clear();
  for (const root of testRoots) {
    for (const path of [primary, secondary]) {
      const draft = readSweepDraft(root, path);
      if (draft) deleteSweepDraft(root, path, draft);
    }
  }
  vi.restoreAllMocks();
});

it("preserves incomplete axis text per recipe through navigation and runs only the saved revision", async () => {
  const root = "/workspace/draft-navigation";
  fixtures(root);
  open();
  const start = await screen.findByLabelText("Start");
  fireEvent.change(start, { target: { value: "1e-" } });
  fireEvent.change(screen.getByLabelText("Points (JSON array)"), { target: { value: "[1," } });
  expect(canLeave()).toBe(false);
  expect(readSweepDraft("/workspace/another", primary)).toBeUndefined();

  fireEvent.change(screen.getByRole("combobox", { name: "Experiment" }), { target: { value: secondary } });
  await waitFor(() => expect(screen.getByRole("combobox", { name: "Experiment" })).toHaveValue(secondary));
  expect(screen.getByLabelText("Start")).toHaveValue("0");
  fireEvent.change(screen.getByRole("combobox", { name: "Experiment" }), { target: { value: primary } });
  await waitFor(() => expect(screen.getByLabelText("Start")).toHaveValue("1e-"));
  expect(screen.getByLabelText("Points (JSON array)")).toHaveValue("[1,");

  fireEvent.click(screen.getByRole("link", { name: "Go to Run" }));
  expect(await screen.findByRole("link", { name: "Review unsaved axes in Calibration" })).toHaveAttribute(
    "href", `/calibration?${new URLSearchParams({ recipe: primary })}#builder`,
  );
  expect(screen.queryByLabelText("Start")).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Run experiment" }));
  await waitFor(() => expect(rpc).toHaveBeenCalledWith("submit", { path: primary, revision: "saved-1", action: "run", approval: undefined }));
  expect(rpc).not.toHaveBeenCalledWith("write_recipe", expect.anything());
  expect(canLeave()).toBe(false);

  fireEvent.click(screen.getByRole("link", { name: "Go to Calibration" }));
  expect(await screen.findByLabelText("Start")).toHaveValue("1e-");
  vi.spyOn(window, "confirm").mockReturnValue(true);
  fireEvent.click(screen.getByRole("button", { name: "Discard draft" }));
  expect(screen.getByLabelText("Start")).toHaveValue("0");
  expect(readSweepDraft(root, primary)).toBeUndefined();
  expect(canLeave()).toBe(true);
});

it("keeps the draft read-only until the user explicitly keeps its axes on a newer saved revision", async () => {
  const root = "/workspace/draft-conflict";
  const records = fixtures(root);
  open(() => {
    records[primary] = { ...records[primary], revision: "saved-2", recipe: { ...records[primary].recipe, target: "new-device" } };
  });
  fireEvent.change(await screen.findByLabelText("Start"), { target: { value: "0.125" } });
  fireEvent.click(screen.getByRole("button", { name: "Apply assistant change" }));
  expect(await screen.findByText(/The saved recipe changed/)).toBeInTheDocument();
  expect(screen.getByLabelText("Start")).toHaveValue("0.125");
  expect(screen.getByLabelText("Start")).toBeDisabled();
  expect(screen.getByRole("button", { name: "Save recipe" })).toBeDisabled();
  expect(readSweepDraft(root, primary)?.revision).toBe("saved-1");

  fireEvent.click(screen.getByRole("button", { name: "Keep draft axes" }));
  expect(readSweepDraft(root, primary)?.revision).toBe("saved-2");
  fireEvent.click(screen.getByRole("button", { name: "Save recipe" }));
  expect(await screen.findByText("Recipe saved.")).toBeInTheDocument();
  expect(records[primary].recipe.target).toBe("new-device");
  expect(records[primary].recipe.axes[0].start).toBe(0.125);
  expect(rpc).toHaveBeenCalledWith("write_recipe", expect.objectContaining({ path: primary, revision: "saved-2" }));
  expect(canLeave()).toBe(true);
});

it("reopens conflict review when a newer recipe is first discovered during saving", async () => {
  const root = "/workspace/draft-write-race";
  const records = fixtures(root);
  open();
  fireEvent.change(await screen.findByLabelText("Start"), { target: { value: "0.25" } });
  records[primary] = { ...records[primary], revision: "external-save" };
  fireEvent.click(screen.getByRole("button", { name: "Save recipe" }));
  expect(await screen.findByText(/The saved recipe changed/)).toBeInTheDocument();
  expect(screen.getByLabelText("Start")).toHaveValue("0.25");
  expect(screen.getByRole("button", { name: "Save recipe" })).toBeDisabled();
  expect(readSweepDraft(root, primary)?.revision).toBe("saved-1");
  expect(rpc).toHaveBeenCalledWith("write_recipe", expect.objectContaining({ revision: "saved-1" }));
  expect(rpc).not.toHaveBeenCalledWith("write_recipe", expect.objectContaining({ revision: "external-save" }));
});

it("undoes a saved axis edit against the locally written revision", async () => {
  const root = "/workspace/draft-undo-save";
  const records = fixtures(root);
  open();
  fireEvent.change(await screen.findByLabelText("Start"), { target: { value: "0.25" } });
  fireEvent.click(screen.getByRole("button", { name: "Save recipe" }));
  expect(await screen.findByText("Recipe saved.")).toBeInTheDocument();
  act(() => { expect(history.undo()).toBe(true); });
  expect(screen.getByLabelText("Start")).toHaveValue("0");
  expect(readSweepDraft(root, primary)?.revision).toBe("saved-after-draft");
  expect(screen.queryByText(/The saved recipe changed/)).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Save recipe" }));
  await waitFor(() => expect(records[primary].recipe.axes[0].start).toBe(0));
  expect(rpc).toHaveBeenCalledWith("write_recipe", expect.objectContaining({ revision: "saved-after-draft" }));
});

it("keeps a history edit in conflict with a separately changed recipe", async () => {
  const root = "/workspace/draft-undo-external";
  const records = fixtures(root);
  open(() => {
    records[primary] = { ...records[primary], revision: "external-overwrite", recipe: { ...records[primary].recipe, target: "other" } };
  });
  fireEvent.change(await screen.findByLabelText("Start"), { target: { value: "0.25" } });
  fireEvent.click(screen.getByRole("button", { name: "Save recipe" }));
  await screen.findByText("Recipe saved.");
  fireEvent.click(screen.getByRole("button", { name: "Apply assistant change" }));
  act(() => { expect(history.undo()).toBe(true); });
  expect(await screen.findByText(/The saved recipe changed/)).toBeInTheDocument();
  expect(readSweepDraft(root, primary)?.revision).toBe("saved-after-draft");
  expect(screen.getByRole("button", { name: "Save recipe" })).toBeDisabled();
});

it("opens a recorded-only sweep when its recipe is gone without reading the default experiment", async () => {
  const root = "/workspace/recorded-only";
  const records = fixtures(root);
  const run = {
    id: "archived-sweep", action: "run", status: "succeeded", recipe_path: "experiments/deleted.lab.json",
    execution: { mode: "recorded" }, recipe: { ...records[primary].recipe, name: "Archived sweep" },
    point_count: 1, completed_points: 1, results: [],
  };
  const fallback = vi.mocked(rpc).getMockImplementation()!;
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    if (method === "list_runs") return [run] as never;
    if (method === "get_run") return run as never;
    return fallback(method, params);
  });
  render(<MemoryRouter initialEntries={["/calibration?run=archived-sweep"]}
    future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
    <SweepsTab embedded />
  </MemoryRouter>);
  expect(await screen.findByText("The recorded experiment is no longer in this workspace.")).toBeInTheDocument();
  expect(rpc).toHaveBeenCalledWith("get_run", { id: run.id });
  expect(rpc).not.toHaveBeenCalledWith("read_recipe", expect.anything());
});

it("saves the drive amplitude analysis role on a custom parameter", async () => {
  const root = "/workspace/draft-analysis-role";
  const records = fixtures(root);
  open();
  fireEvent.click(await screen.findByRole("button", { name: "Edit axes" }));
  const axis = screen.getByRole("group", { name: "amplitude" });
  fireEvent.change(within(axis).getByLabelText("Parameter name"), { target: { value: "tone_scale" } });
  fireEvent.change(within(axis).getByLabelText("Analysis role"), { target: { value: "drive_amplitude" } });
  fireEvent.click(screen.getByRole("button", { name: "Save recipe" }));
  await screen.findByText("Recipe saved.");
  expect(records[primary].recipe.axes[0]).toMatchObject({ name: "tone_scale", analysis_role: "drive_amplitude" });
});
