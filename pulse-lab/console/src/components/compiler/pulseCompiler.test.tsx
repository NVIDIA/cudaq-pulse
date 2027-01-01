// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { act, renderHook, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { MemoryRouter, useNavigate } from "react-router-dom";
import { beforeEach, expect, it, vi } from "vitest";
import { rpc } from "../../pulse/rpc";
import { type ProjectFile, usePulseCompiler } from "./pulseCompiler";

vi.mock("../../pulse/rpc", () => ({ rpc: vi.fn() }));
const runtime = vi.hoisted(() => ({ browser: false }));
vi.mock("../../pulse/runtimeMode", () => ({ get browserRuntime() { return runtime.browser; } }));

const source = "routines/pulse.py";
const other = "routines/other.py";
const recipePath = "experiments/pulse.lab.json";
const graph = "programs/pulse.pulse.json";
const graphRecipe = { path: "experiments/visual.lab.json", revision: "recipe2",
  recipe: { name: "Visual sweep", axes: [], routine: { source: graph, kind: "visual" } } };
const original = "original pulse";
const changed = "changed pulse";
const recipe = {
  path: recipePath,
  revision: "recipe1",
  recipe: { name: "Pulse", axes: [], routine: { source, kind: "python" } },
};

function start(search = `?recipe=${recipePath}`) {
  const wrapper = ({ children }: { children: ReactNode }) =>
    <MemoryRouter initialEntries={[`/${search}`]}>{children}</MemoryRouter>;
  return renderHook(usePulseCompiler, { wrapper });
}

let savedFile: ProjectFile;
let finishSave: (file: ProjectFile) => void;
let rejectSave: (error: Error) => void;
let externalRecipe: typeof recipe | undefined;
let workspaceDefault: string;
let workspaceFiles: string[];
let workspaceRecipes: typeof recipe[];

beforeEach(() => {
  runtime.browser = false;
  vi.mocked(rpc).mockClear();
  savedFile = { path: source, text: original, revision: "source1" };
  externalRecipe = undefined;
  workspaceDefault = recipePath;
  workspaceFiles = [source, other];
  workspaceRecipes = [recipe];
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    switch (method) {
      case "workspace": return { root: "project", default_recipe: workspaceDefault };
      case "list_recipes": return [...workspaceRecipes, ...(externalRecipe ? [externalRecipe] : [])].map(current => ({
        path: current.path, name: current.recipe.name, ...current.recipe.routine,
      }));
      case "list_files": return workspaceFiles.map(path => ({ path }));
      case "read_recipe": return [...workspaceRecipes, externalRecipe].find(entry => entry?.path === params?.path);
      case "read_file": return params?.path === source ? savedFile : { path: params?.path, text: "file contents", revision: "other1" };
      case "list_runs": return [];
      case "write_file": return new Promise((resolve, reject) => { finishSave = resolve; rejectSave = reject; });
      default: throw new Error(`Unexpected RPC ${method}`);
    }
  });
});

it("opens the configured Python source in a fresh native workspace", async () => {
  const { result } = start("");
  await waitFor(() => expect(result.current.path).toBe(source));
  expect(result.current.recipe?.path).toBe(recipePath);
  expect(result.current.explicitRecipe).toBeUndefined();
  expect(result.current.canCompile).toBe(true);
});

it("compiles captured Python into Output while leaving the working draft selected", async () => {
  const reply = vi.mocked(rpc).getMockImplementation()!;
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    if (method === "compile_python_capture") return {
      id: "python-preview", action: "compile", status: "succeeded", recipe_path: "experiments/preview.lab.json",
      schedule: { events: [] }, artifacts: { scheduled_mlir: { path: "scheduled.mlir" } },
    };
    return reply(method, params);
  });
  const { result } = start();
  await waitFor(() => expect(result.current.path).toBe(source));
  act(() => result.current.edit(changed));
  const capture = vi.fn(async () => ({
    payload: "captured experiment", captured_sources: [{ path: source, text: changed }], point_index: 3,
  }));
  await act(() => result.current.compile({ path: source, key: "", automatic: true, runningScript: false, capture }));
  expect(capture).toHaveBeenCalledWith(changed, expect.any(AbortSignal));
  expect(rpc).toHaveBeenCalledWith("compile_python_capture", {
    payload: "captured experiment", captured_sources: [{ path: source, text: changed }], point_index: 3,
    python_script: { path: source, text: changed },
  });
  expect(result.current.path).toBe(source);
  expect(result.current.text).toBe(changed);
  expect(result.current.result?.draftSource).toBe(source);
  expect(result.current.result?.run.artifacts?.scheduled_mlir?.path).toBe("scheduled.mlir");
  expect(rpc).not.toHaveBeenCalledWith("write_file", expect.anything());
  act(() => result.current.edit(original));
});

it("restores the matching browser Python output when reopening a saved source", async () => {
  runtime.browser = true;
  const launch = {
    id: "previous-python-preview", action: "compile", status: "succeeded", recipe_path: "experiments/preview.lab.json",
    files: { [source]: { revision: savedFile.revision } },
    schedule: { events: [] }, artifacts: { scheduled_mlir: { path: "scheduled.mlir" } },
  };
  const reply = vi.mocked(rpc).getMockImplementation()!;
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    if (method === "list_runs") return [launch];
    if (method === "get_run" && params?.id === launch.id) return launch;
    return reply(method, params);
  });
  const { result } = start(`?source=${source}`);
  await waitFor(() => expect(result.current.result?.run.id).toBe(launch.id));
  expect(result.current.result?.draftSource).toBe(source);
  expect(result.current.result?.draftText).toBe(savedFile.text);
  expect(rpc).not.toHaveBeenCalledWith("compile_python_capture", expect.anything());
});

it("opens a registered source for an archived workspace with a visual default", async () => {
  workspaceDefault = graphRecipe.path;
  workspaceRecipes = [graphRecipe, recipe];
  workspaceFiles = [graph, "pulse-lab.json", source, other];
  const { result } = start("");
  await waitFor(() => expect(result.current.path).toBe(source));
  expect(result.current.recipe?.path).toBe(recipePath);
});

it.each(["routines/chevron.mlir", "routines/pulse.mlir"])("opens a runnable MLIR starter %s in browser workspaces", async (path) => {
  const mlir = { ...recipe, recipe: { ...recipe.recipe, routine: { source: path, kind: "mlir" } } };
  workspaceDefault = graphRecipe.path;
  workspaceRecipes = [graphRecipe, mlir];
  workspaceFiles = ["devices/profile.json", graph, source, other, path];
  const { result } = start("");
  await waitFor(() => expect(result.current.path).toBe(path));
  expect(result.current.canCompile).toBe(true);
});

it("opens editable code when a captured workspace has no code experiment", async () => {
  workspaceDefault = graphRecipe.path;
  workspaceRecipes = [graphRecipe];
  workspaceFiles = [graph, "devices/profile.json", other];
  const { result } = start("");
  await waitFor(() => expect(result.current.path).toBe(other));
  expect(result.current.recipe).toBeNull();
});

it.each([`?recipe=${graphRecipe.path}`, "?share=example"])("retains explicitly opened visual experiments for %s", async (search) => {
  workspaceDefault = graphRecipe.path;
  workspaceRecipes = [graphRecipe, recipe];
  workspaceFiles = [graph, source, other];
  const { result } = start(search);
  await waitFor(() => expect(result.current.path).toBe(graph));
  expect(result.current.recipe?.path).toBe(graphRecipe.path);
  expect(result.current.explicitRecipe).toBe(graphRecipe.path);
});

it("keeps deliberately opened JSON on a return to Compiler", async () => {
  const config = "pulse-lab.json";
  workspaceFiles = [source, other, config];
  const wrapper = ({ children }: { children: ReactNode }) =>
    <MemoryRouter initialEntries={[`/?source=${config}`]}>{children}</MemoryRouter>;
  const { result } = renderHook(() => ({ compiler: usePulseCompiler(), navigate: useNavigate() }), { wrapper });
  await waitFor(() => expect(result.current.compiler.path).toBe(config));
  act(() => result.current.navigate("/run"));
  act(() => result.current.navigate("/"));
  await waitFor(() => expect(result.current.compiler.loading).toBe(false));
  expect(result.current.compiler.path).toBe(config);
  expect(result.current.compiler.recipe).toBeNull();
});

it("opens recorded sources at their snapshot instead of starting from working source", async () => {
  const reply = vi.mocked(rpc).getMockImplementation()!;
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    if (method === "get_run") return { id: "recorded", status: "running", recipe: graphRecipe.recipe };
    if (method === "read_snapshot_file") return { path: graph, text: "captured graph", revision: "recorded1" };
    return reply(method, params);
  });
  const { result } = start("?run=recorded&source_input=1");
  await waitFor(() => expect(result.current.path).toBe(graph));
  expect(result.current.snapshot).toBe("recorded");
  expect(result.current.canCompile).toBe(false);
  expect(result.current.explicitRecipe).toBeUndefined();
  expect(rpc).toHaveBeenCalledWith("read_snapshot_file", { id: "recorded", path: graph, source_input: true });
});

it("keeps the recorded sweep point when Output opens a source location", async () => {
  const reply = vi.mocked(rpc).getMockImplementation()!;
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    if (method === "get_run") return { id: "recorded", status: "succeeded", recipe: graphRecipe.recipe };
    if (method === "read_snapshot_file") return { path: graph, text: "captured graph", revision: "recorded1" };
    if (method === "get_point") return { schedule: { events: [] } };
    return reply(method, params);
  });
  const { result } = start("");
  await waitFor(() => expect(result.current.path).toBe(source));
  act(() => result.current.showSource(graph, 7, "recorded", 3));
  await waitFor(() => expect(result.current.result?.pointIndex).toBe(3));
  expect(result.current.externalLine).toBe(7);
  expect(rpc).toHaveBeenCalledWith("get_point", { id: "recorded", index: 3 });
});

it("reloads the catalog when a different shared experiment is opened in the same tab", async () => {
  workspaceDefault = graphRecipe.path;
  workspaceRecipes = [graphRecipe, recipe];
  workspaceFiles = [graph, source];
  const wrapper = ({ children }: { children: ReactNode }) =>
    <MemoryRouter initialEntries={["/?share=first"]}>{children}</MemoryRouter>;
  const { result } = renderHook(() => ({ compiler: usePulseCompiler(), navigate: useNavigate() }), { wrapper });
  await waitFor(() => expect(result.current.compiler.explicitRecipe).toBe(graphRecipe.path));
  workspaceDefault = recipePath;
  act(() => result.current.navigate("/?share=second"));
  await waitFor(() => expect(result.current.compiler.explicitRecipe).toBe(recipePath));
  expect(result.current.compiler.path).toBe(source);
});

it("keeps the editor empty after closing the last file and returning to Compiler", async () => {
  const wrapper = ({ children }: { children: ReactNode }) =>
    <MemoryRouter initialEntries={[`/?source=${source}`]}>{children}</MemoryRouter>;
  const { result } = renderHook(() => ({ compiler: usePulseCompiler(), navigate: useNavigate() }), { wrapper });
  await waitFor(() => expect(result.current.compiler.path).toBe(source));
  act(() => result.current.compiler.selectPath(""));
  await waitFor(() => expect(result.current.compiler.loading).toBe(false));
  act(() => result.current.navigate("/run"));
  act(() => result.current.navigate("/"));
  await waitFor(() => expect(result.current.compiler.loading).toBe(false));
  expect(result.current.compiler.path).toBe("");
});

it("reloads workspace recipes when Compiler reopens a routine added by another client", async () => {
  const wrapper = ({ children }: { children: ReactNode }) =>
    <MemoryRouter initialEntries={[`/?recipe=${recipePath}`]}>{children}</MemoryRouter>;
  const { result } = renderHook(() => ({ compiler: usePulseCompiler(), navigate: useNavigate() }), { wrapper });
  await waitFor(() => expect(result.current.compiler.canCompile).toBe(true));
  act(() => result.current.navigate("/run"));
  const imported = { path: "experiments/external.lab.json", revision: "external1",
    recipe: { name: "External routine", axes: [], routine: { source: other, kind: "python" } } };
  externalRecipe = imported;
  act(() => result.current.navigate(`/?${new URLSearchParams({ recipe: imported.path, source: other })}`));
  await waitFor(() => expect(result.current.compiler.path).toBe(other));
  expect(result.current.compiler.error).toBe("");
  expect(result.current.compiler.canCompile).toBe(true);
});

it("clears stale source and compilation when an explicit recipe cannot be opened", async () => {
  const { result } = start();
  await waitFor(() => expect(result.current.canCompile).toBe(true));
  act(() => result.current.selectRecipe("experiments/missing.lab.json"));
  await waitFor(() => expect(result.current.error).toContain("Experiment not found"));
  expect(result.current.canCompile).toBe(false);
  expect(result.current.path).toBe("");
  await act(() => result.current.compile());
  expect(rpc).not.toHaveBeenCalledWith("compile_source", expect.anything());
});

it("keeps the user's restored text when an earlier save completes after a file switch", async () => {
  const { result } = start();
  await waitFor(() => expect(result.current.canCompile).toBe(true));
  act(() => result.current.edit(changed));
  let save: Promise<void>;
  act(() => { save = result.current.save(); });
  act(() => result.current.edit(original));
  act(() => result.current.selectPath(other));
  await waitFor(() => expect(result.current.path).toBe(other));

  await act(async () => {
    savedFile = { path: source, text: changed, revision: "source2" };
    finishSave(savedFile);
    await save;
  });
  act(() => result.current.selectPath(source));
  await waitFor(() => expect(result.current.path).toBe(source));
  expect(result.current.text).toBe(original);
  expect(result.current.revision).toBe("source2");
  expect(result.current.dirty).toBe(true);
  act(() => result.current.edit(changed));
});

it("refreshes a clean source editor when Builder saves the same file", async () => {
  const { result } = start();
  await waitFor(() => expect(result.current.canCompile).toBe(true));
  savedFile = { path: source, text: changed, revision: "source2" };
  act(() => result.current.refreshSavedGraph(savedFile));
  await waitFor(() => expect(result.current.revision).toBe("source2"));
  expect(result.current.text).toBe(changed);
  expect(result.current.dirty).toBe(false);
});

it("keeps a draft and the conflict from a competing editor save when Builder writes first", async () => {
  const { result } = start();
  await waitFor(() => expect(result.current.canCompile).toBe(true));
  act(() => result.current.edit("editor draft"));
  let save: Promise<void>;
  act(() => { save = result.current.save(); });
  savedFile = { path: source, text: changed, revision: "source2" };
  act(() => result.current.refreshSavedGraph(savedFile));
  expect(result.current.notice).toContain("The working file changed");
  await act(async () => {
    rejectSave(new Error("Source revision conflict"));
    await save;
  });
  expect(result.current.error).toBe("Source revision conflict");
  expect(result.current.text).toBe("editor draft");
  expect(result.current.revision).toBe("source1");
  expect(result.current.dirty).toBe(true);
  act(() => result.current.edit(original));
});
