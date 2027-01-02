// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { act, renderHook, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { MemoryRouter, useNavigate } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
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

describe("unsaved edits across a page reload", () => {
  const notes = "routines/notes.py";
  const stored = "print('saved')";
  const draft = "print('draft')";
  const external = "print('external')";
  const prefix = "pulse-console.compiler-draft.v1:";
  const entry = (workspace: string) => prefix + JSON.stringify([workspace, notes]);
  const kept = (workspace = "alpha") => JSON.parse(sessionStorage.getItem(entry(workspace)) ?? "null");
  const saved = (text: string, revision: string) => ({ path: notes, text, revision });
  let workspace: string;
  let disk: Record<string, ProjectFile>;
  let page: { unmount: () => void } | undefined;

  beforeEach(() => {
    sessionStorage.clear();
    workspace = "alpha";
    disk = {
      alpha: { path: notes, text: stored, revision: "r1" },
      beta: { path: notes, text: "print('beta')", revision: "r1" },
    };
    vi.mocked(rpc).mockImplementation(async (method, params) => {
      switch (method) {
        case "workspace": return { root: workspace };
        case "list_recipes": case "list_runs": return [];
        case "list_files": return [{ path: notes }];
        case "read_file": return disk[workspace];
        case "write_file":
          if (params?.revision !== disk[workspace].revision) throw new Error("Source revision conflict");
          return disk[workspace] = { path: notes, text: String(params.text), revision: `${disk[workspace].revision}+` };
        default: throw new Error(`Unexpected RPC ${method}`);
      }
    });
  });

  afterEach(() => {
    page?.unmount();
    vi.restoreAllMocks();
  });

  // A reload drops every module and keeps only session storage.
  async function openPage(search = `?source=${notes}`) {
    page?.unmount();
    vi.resetModules();
    const fresh = await import("./pulseCompiler");
    const wrapper = ({ children }: { children: ReactNode }) =>
      <MemoryRouter initialEntries={[`/${search}`]}>{children}</MemoryRouter>;
    const view = renderHook(fresh.usePulseCompiler, { wrapper });
    page = view;
    return view.result;
  }

  async function reloadPage(search?: string) {
    const result = await openPage(search);
    await waitFor(() => expect(result.current.loading).toBe(false));
    return result;
  }

  function override(method: string, answer: () => unknown) {
    const reply = vi.mocked(rpc).getMockImplementation()!;
    vi.mocked(rpc).mockImplementation(async (name, params) => name === method ? answer() : reply(name, params));
  }

  it("brings back each workspace's own draft without writing the file", async () => {
    let result = await reloadPage();
    act(() => result.current.edit(draft));
    expect(result.current.recovered).toBe(false);
    expect(kept()).toEqual({ file: saved(stored, "r1"), text: draft });

    result = await openPage();
    expect(result.current.loading).toBe(true);
    act(() => { void result.current.save(); });
    await waitFor(() => expect(result.current.loading).toBe(false));
    expect(result.current.text).toBe(draft);
    expect(result.current.revision).toBe("r1");
    expect(result.current.dirty).toBe(true);
    expect(result.current.recovered).toBe(true);
    expect(result.current.draftPaths).toEqual([notes]);
    const leave = new Event("beforeunload", { cancelable: true });
    window.dispatchEvent(leave);
    expect(leave.defaultPrevented).toBe(true);

    workspace = "beta";
    result = await reloadPage();
    expect(result.current.text).toBe("print('beta')");
    expect(result.current.recovered).toBe(false);
    expect(result.current.draftPaths).toEqual([]);
    act(() => result.current.edit("print('beta draft')"));
    expect(kept("beta")).toEqual({ file: saved("print('beta')", "r1"), text: "print('beta draft')" });
    expect(kept()).toEqual({ file: saved(stored, "r1"), text: draft });

    workspace = "alpha";
    result = await reloadPage();
    expect(result.current.text).toBe(draft);
    expect(rpc).not.toHaveBeenCalledWith("write_file", expect.anything());
  });

  it("keeps the original revision, so a newer file conflicts until the discard is confirmed", async () => {
    let result = await reloadPage();
    act(() => result.current.edit(draft));
    disk.alpha = { path: notes, text: external, revision: "r2" };

    result = await reloadPage();
    expect(result.current.text).toBe(draft);
    expect(result.current.revision).toBe("r1");
    expect(result.current.notice).toContain("The working file changed");
    await act(() => result.current.save());
    expect(rpc).toHaveBeenLastCalledWith("write_file", { path: notes, text: draft, revision: "r1" });
    expect(result.current.error).toBe("Source revision conflict");
    expect(disk.alpha).toEqual(saved(external, "r2"));
    expect(kept()).toEqual({ file: saved(stored, "r1"), text: draft });

    result = await reloadPage();
    expect(result.current.text).toBe(draft);
    vi.spyOn(window, "confirm").mockReturnValueOnce(false).mockReturnValueOnce(true);
    act(() => result.current.reload());
    expect(result.current.text).toBe(draft);
    act(() => result.current.reload());
    await waitFor(() => expect(result.current.text).toBe(external));
    expect(kept()).toBeNull();
    expect(result.current.recovered).toBe(false);

    result = await reloadPage();
    expect(result.current.text).toBe(external);
    expect(result.current.dirty).toBe(false);
  });

  it("forgets a draft once it is saved or typed back", async () => {
    let result = await reloadPage();
    act(() => result.current.edit(draft));
    act(() => result.current.edit(stored));
    expect(sessionStorage.length).toBe(0);
    act(() => result.current.edit(draft));

    result = await reloadPage();
    await act(() => result.current.save());
    expect(result.current.recovered).toBe(false);
    expect(sessionStorage.length).toBe(0);
    result = await reloadPage();
    expect(result.current.text).toBe(draft);
    expect(result.current.dirty).toBe(false);
  });

  it("shows the file's text when a reload finds a draft typed back during a save that reached disk", async () => {
    override("write_file", () => {
      disk.alpha = saved(draft, "r2");
      return new Promise(() => {});
    });
    let result = await reloadPage();
    act(() => result.current.edit(draft));
    act(() => { void result.current.save(); });
    act(() => result.current.edit(stored));
    expect(kept()).toEqual({ file: saved(stored, "r1"), text: stored });

    result = await reloadPage();
    expect(result.current.text).toBe(draft);
    expect(disk.alpha).toEqual(saved(draft, "r2"));
    expect(result.current.dirty).toBe(false);
    expect(kept()).toBeNull();
  });

  it("keeps text typed back during a save when the editor mounts again on the same page", async () => {
    let finish!: () => void;
    const reply = vi.mocked(rpc).getMockImplementation()!;
    vi.mocked(rpc).mockImplementation(async (method, params) => {
      if (method === "write_file") await new Promise<void>(resolve => { finish = resolve; });
      return reply(method, params);
    });
    // No module reset: the draft is this page's own, not one read back from storage.
    async function mount() {
      page?.unmount();
      const view = start(`?source=${notes}`);
      page = view;
      await waitFor(() => expect(view.result.current.loading).toBe(false));
      return view.result;
    }
    let result = await mount();
    act(() => result.current.edit(draft));
    let save!: Promise<void>;
    act(() => { save = result.current.save(); });
    act(() => result.current.edit(stored));

    await mount();
    await act(async () => { finish(); await save; });
    result = await mount();
    expect(result.current.text).toBe(stored);
    expect(disk.alpha).toEqual(saved(draft, "r1+"));
    expect(result.current.dirty).toBe(true);
    act(() => result.current.edit(draft));
    expect(kept()).toBeNull();
  });

  it("keeps text typed while a save is pending", async () => {
    let finish!: () => void;
    const reply = vi.mocked(rpc).getMockImplementation()!;
    vi.mocked(rpc).mockImplementation(async (method, params) => {
      if (method === "write_file") await new Promise<void>(resolve => { finish = resolve; });
      return reply(method, params);
    });
    let result = await reloadPage();
    act(() => result.current.edit(draft));
    result = await reloadPage();
    let save!: Promise<void>;
    act(() => { save = result.current.save(); });
    act(() => result.current.edit("print('newer')"));
    await act(async () => { finish(); await save; });
    expect(disk.alpha).toEqual(saved(draft, "r1+"));
    expect(kept()).toEqual({ file: saved(draft, "r1+"), text: "print('newer')" });
    expect(result.current.dirty).toBe(true);
    expect(result.current.recovered).toBe(false);

    result = await reloadPage();
    expect(result.current.text).toBe("print('newer')");
    expect(result.current.revision).toBe("r1+");
    expect(result.current.recovered).toBe(true);
    expect(result.current.notice).toBe("");
  });

  it("does not recover a draft the file already holds", async () => {
    let result = await reloadPage();
    act(() => result.current.edit(draft));
    disk.alpha = { path: notes, text: draft, revision: "r2" };

    result = await reloadPage();
    expect(result.current.revision).toBe("r2");
    expect(result.current.dirty).toBe(false);
    expect(result.current.notice).toBe("");
    expect(sessionStorage.length).toBe(0);
  });

  it("keeps text typed back while a recovered draft is being saved", async () => {
    let finish!: () => void;
    const reply = vi.mocked(rpc).getMockImplementation()!;
    vi.mocked(rpc).mockImplementation(async (method, params) => {
      if (method === "write_file") await new Promise<void>(resolve => { finish = resolve; });
      return reply(method, params);
    });
    let result = await reloadPage();
    act(() => result.current.edit(draft));
    result = await reloadPage();
    let save!: Promise<void>;
    act(() => { save = result.current.save(); });
    act(() => result.current.edit(stored));
    // The window regains focus before the write has reached the file.
    const reads = () => vi.mocked(rpc).mock.calls.filter(([method]) => method === "read_file").length;
    const before = reads();
    act(() => { window.dispatchEvent(new Event("focus")); });
    await waitFor(() => expect(reads()).toBeGreaterThan(before));
    await act(async () => { finish(); await save; });
    expect(disk.alpha).toEqual(saved(draft, "r1+"));
    expect(kept()).toEqual({ file: saved(draft, "r1+"), text: stored });

    result = await reloadPage();
    expect(result.current.text).toBe(stored);
    expect(result.current.dirty).toBe(true);
  });

  it("asks before Builder replaces a recovered draft", async () => {
    let result = await reloadPage();
    act(() => result.current.edit(draft));
    result = await reloadPage();
    const confirm = vi.spyOn(window, "confirm").mockReturnValueOnce(false).mockReturnValueOnce(true);
    await act(() => result.current.editGenerated({ path: notes, text: "print('built')" }));
    expect(result.current.text).toBe(draft);
    await act(() => result.current.editGenerated({ path: notes, text: "print('built')" }));
    expect(confirm.mock.calls).toEqual([["Replace the current editor draft?"], ["Replace the current editor draft?"]]);
    expect(kept()).toEqual({ file: saved(stored, "r1"), text: "print('built')" });
    expect(result.current.text).toBe("print('built')");
    expect(result.current.recovered).toBe(false);
    result = await reloadPage();
    expect(result.current.text).toBe("print('built')");
  });

  it("keeps the draft out of a recorded source", async () => {
    let result = await reloadPage();
    act(() => result.current.edit(draft));
    override("get_run", () => ({ id: "recorded", status: "running" }));
    override("read_snapshot_file", () => ({ path: notes, text: "print('recorded')", revision: "old" }));

    result = await reloadPage(`?run=recorded&source=${notes}`);
    expect(result.current.text).toBe("print('recorded')");
    expect(result.current.recovered).toBe(false);
    result = await reloadPage();
    expect(result.current.text).toBe(draft);
  });

  it("keeps the draft of a file that is missing at reload", async () => {
    let result = await reloadPage();
    act(() => result.current.edit(draft));
    const reply = vi.mocked(rpc).getMockImplementation()!;
    override("read_file", () => { throw new Error("File not found"); });

    result = await reloadPage();
    expect(result.current.error).toBe("File not found");
    expect(result.current.path).toBe("");
    vi.mocked(rpc).mockImplementation(reply);
    result = await reloadPage();
    expect(result.current.text).toBe(draft);
    expect(result.current.recovered).toBe(true);
  });

  it.each(["missing", "full"])("edits and saves when session storage is %s", async (state) => {
    const refuse = () => { throw new DOMException("refused", state === "full" ? "QuotaExceededError" : "SecurityError"); };
    if (state === "missing") vi.spyOn(window, "sessionStorage", "get").mockImplementation(refuse);
    else vi.spyOn(Storage.prototype, "setItem").mockImplementation(refuse);

    const result = await reloadPage();
    act(() => result.current.edit(draft));
    expect(result.current.text).toBe(draft);
    expect(result.current.dirty).toBe(true);
    await act(() => result.current.save());
    expect(result.current.dirty).toBe(false);
    expect(result.current.error).toBe("");
    expect(disk.alpha).toEqual(saved(draft, "r1+"));
  });

  it("recovers nothing rather than older text once storage fills up", async () => {
    let result = await reloadPage();
    act(() => result.current.edit(draft));
    expect(kept()?.text).toBe(draft);
    const full = vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("refused", "QuotaExceededError");
    });
    act(() => result.current.edit("print('a much longer draft')"));
    expect(result.current.text).toBe("print('a much longer draft')");
    full.mockRestore();
    expect(kept()).toBeNull();

    result = await reloadPage();
    expect(result.current.text).toBe(stored);
    expect(result.current.recovered).toBe(false);
  });

  it.each([
    "{",
    "null",
    JSON.stringify({ text: "x" }),
    JSON.stringify({ file: { path: "routines/else.py", revision: "r1", text: "" }, text: "x" }),
    JSON.stringify({ file: { path: notes, revision: "r1", text: "" }, text: 7 }),
  ])("skips the damaged entry %s and recovers the others", async (value) => {
    sessionStorage.setItem(`${prefix}{`, value);
    sessionStorage.setItem(entry("beta"), value);
    sessionStorage.setItem(entry("alpha"), JSON.stringify({ file: disk.alpha, text: draft }));

    let result = await reloadPage();
    expect(result.current.text).toBe(draft);
    workspace = "beta";
    result = await reloadPage();
    expect(result.current.text).toBe("print('beta')");
    expect(result.current.recovered).toBe(false);
    expect(result.current.error).toBe("");
  });
});
