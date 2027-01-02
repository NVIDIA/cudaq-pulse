// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { afterEach, beforeEach, expect, it, vi } from "vitest";
import recipe from "../../../../browser-starter/experiments/surface17-chevron.lab.json?raw";
import source from "../../../../browser-starter/routines/chevron.mlir?raw";
import target from "../../../../browser-starter/devices/chevron-target.json?raw";
import device from "../../../../examples/starters/transmons/devices/surface17-system.json?raw";
import { runEngine } from "./engine";
import { captureBrowserPython } from "./pythonCapture";
import type { PortableExperiment, SharedExperiment } from "./portable";
import { browserRpc } from "./workspace";
import { readWorkspaceBundle } from "../workspaceTransfer";

interface SavedFile { path: string; text: string; revision: string }
interface ExpectedFile { path: string; revision: string | null; conflict: () => never }

const mock = vi.hoisted(() => ({
  stored: new Map<string, unknown>(),
  beforeRunSave: vi.fn(),
  batchRead: vi.fn(),
}));

vi.mock("./storage", () => ({
  BrowserStore: class {
    async get(key: string) { return mock.stored.get(key); }
    async getMany(keys: string[]) {
      mock.batchRead(keys);
      return keys.map(key => mock.stored.get(key));
    }
    async keys(directory: string) {
      return [...mock.stored.keys()].filter(key => key.startsWith(directory)).map(key => key.slice(directory.length));
    }
    async list(directory: string) {
      return [...mock.stored].filter(([key]) => key.startsWith(directory)).map(([, value]) => value);
    }
    async update(key: string, change: (value: unknown) => unknown) {
      const next = change(mock.stored.get(key));
      mock.stored.set(key, next);
      return next;
    }
    async updateWithFiles(key: string, change: (value: unknown) => unknown, expected: ExpectedFile[]) {
      mock.beforeRunSave();
      expected.forEach(({ path, revision, conflict }) => {
        const current = mock.stored.get("file/" + path) as SavedFile | undefined;
        if ((current?.revision ?? null) !== revision) conflict();
      });
      return this.update(key, change);
    }
    async seedFiles(files: SavedFile[], options?: { capture?: { key: string; value: unknown } }) {
      files.forEach(file => mock.stored.set("file/" + file.path, file));
      if (options?.capture && !mock.stored.has(options.capture.key)) mock.stored.set(options.capture.key, options.capture.value);
      return true;
    }
    async runSummaries() { return this.list("job-summary/1/"); }
    async cacheRunSummaries(summaries: Array<{ id: string }>) {
      summaries.forEach(summary => mock.stored.set("job-summary/1/" + summary.id, summary));
    }
  },
}));
vi.mock("./engine", () => ({ runEngine: vi.fn() }));
vi.mock("./pythonCapture", () => ({ captureBrowserPython: vi.fn() }));

const starterFiles = new Map([
  ["experiments/surface17-chevron.lab.json", recipe],
  ["routines/chevron.mlir", source],
  ["devices/chevron-target.json", target],
  ["sdk-devices/transmons/surface17-system.json", device],
]);

const sourceKey = "file/routines/chevron.mlir";
const profileKey = "file/devices/chevron-target.json";
const digests = new Map<string, number>();

function edit(path: string) {
  const file = mock.stored.get(path) as SavedFile;
  mock.stored.set(path, { ...file, revision: "edited", text: file.text + "\n" });
}

async function initialRun() {
  return await browserRpc("run_starter_showcase", {}) as { id: string; status: string };
}

beforeEach(async () => {
  const nativeCrypto = crypto;
  vi.stubGlobal("crypto", {
    randomUUID: nativeCrypto.randomUUID.bind(nativeCrypto),
    getRandomValues: nativeCrypto.getRandomValues.bind(nativeCrypto),
    subtle: {
      async digest(_algorithm: string, buffer: Uint8Array) {
        const text = new TextDecoder().decode(buffer);
        const digest = digests.get(text) ?? digests.size;
        digests.set(text, digest);
        return Uint32Array.of(digest, 0, 0, 0, 0, 0, 0, 0).buffer;
      },
    },
  });
  vi.stubGlobal("fetch", vi.fn(async (url: URL) => {
    const text = starterFiles.get(url.pathname.split("/starter/")[1]);
    return { ok: text !== undefined, text: async () => text };
  }));
  const locks = new Map<string, Promise<unknown>>();
  vi.stubGlobal("navigator", {
    locks: {
      request<T>(name: string, options: { ifAvailable: true } | ((lock: object | null) => T),
        callback?: (lock: object | null) => T) {
        const acquire = typeof options === "function" ? options : callback!;
        const previous = locks.get(name);
        if (typeof options !== "function" && previous) return Promise.resolve(acquire(null));
        const running = (previous ?? Promise.resolve()).then(() => acquire({}));
        const released = running.catch(() => undefined).finally(() => {
          if (locks.get(name) === released) locks.delete(name);
        });
        locks.set(name, released);
        return running;
      },
    },
  });
  vi.mocked(runEngine).mockReset().mockImplementation(async ({ points }) => points.map(() => ({})));
  mock.beforeRunSave.mockReset();
  mock.batchRead.mockReset();
  await browserRpc("list_files", {});
  for (const key of mock.stored.keys()) if (key.startsWith("job/") || key.startsWith("job-summary/")) mock.stored.delete(key);
});

afterEach(() => { vi.unstubAllGlobals(); });

it("starts the bundled run once when two tabs open and reuses it on return", async () => {
  const [first, second] = await Promise.all([initialRun(), initialRun()]);
  expect(first.id).toEqual(expect.any(String));
  expect(second.id).toBe(first.id);
  await vi.waitFor(async () => {
    await expect(initialRun()).resolves.toEqual({ id: first.id, status: "succeeded" });
  });
  expect(runEngine).toHaveBeenCalledTimes(1);
  expect(runEngine).toHaveBeenCalledWith(expect.objectContaining({
    action: "run", source, entry: "chevron", points: expect.arrayContaining([{ amplitude: 0, detuning_hz: -20e6 }]),
  }), expect.any(AbortSignal), expect.any(Function));
});

it("offers the short starter link only when the saved program and its profiles match the package", async () => {
  const path = "experiments/surface17-chevron.lab.json";
  const saved = mock.stored.get(profileKey);
  try {
    await expect(browserRpc("export_browser_experiment", { path, include_starter: true }))
      .resolves.toMatchObject({ starter_workspace: "transmon-rabi" });
    edit(profileKey);
    await expect(browserRpc("export_browser_experiment", { path, include_starter: true }))
      .resolves.not.toHaveProperty("starter_workspace");
  } finally {
    mock.stored.set(profileKey, saved);
  }
});

it("rechecks stock inputs when the short link is reopened in the same tab", async () => {
  const path = "experiments/surface17-chevron.lab.json";
  const originalHash = location.hash;
  const stockHash = "/run?share=starter-example";
  const saved = mock.stored.get(profileKey);
  try {
    location.hash = stockHash;
    await expect(browserRpc("workspace", {})).resolves.toMatchObject({ default_recipe: path });

    location.hash = "/";
    await browserRpc("workspace", {});
    edit(profileKey);
    const edited = mock.stored.get(profileKey);

    location.hash = stockHash;
    await expect(browserRpc("workspace", {})).resolves.toMatchObject({
      default_recipe: expect.stringMatching(/^experiments\/shared-/),
    });
    expect(mock.stored.get(profileKey)).toEqual(edited);
  } finally {
    mock.stored.set(profileKey, saved);
    location.hash = originalHash;
    await browserRpc("workspace", {});
  }
});

it("exports one immutable recording with the selected point and excludes unrelated workspace files", async () => {
  const { id } = await initialRun();
  await vi.waitFor(async () => {
    await expect(browserRpc("get_run", { id })).resolves.toMatchObject({ status: "succeeded" });
  });
  const unrelated = "file/other/private.py";
  mock.stored.set(unrelated, { path: "other/private.py", text: "# private experiment", revision: "unrelated" });
  try {
    const text = await browserRpc("export_browser_recording", { id, index: 94 });
    const bundle = readWorkspaceBundle(JSON.parse(String(text)));
    expect(bundle.opening_run).toEqual({ id, point: 94 });
    expect(bundle.history?.map(item => item.key)).toEqual([`job/${id}`]);
    expect(bundle.files.map(item => item.path)).toEqual([
      "experiments/surface17-chevron.lab.json", "routines/chevron.mlir",
      "devices/chevron-target.json", "devices/surface17-system.json",
    ]);
    await expect(browserRpc("export_browser_recording", { id, index: 999 })).rejects.toThrow("Choose a recorded result point.");
  } finally {
    mock.stored.delete(unrelated);
  }
});

it("binds prototype-named axes and preserves Cartesian point order and display units", async () => {
  const path = "experiments/point-bindings.lab.json";
  const experiment = {
    ...JSON.parse(recipe), parameters: { fixed: 5 },
    axes: [
      { name: "__proto__", unit: "MHz", spacing: "values", values: [1, 2] },
      { name: "detuning_hz", unit: "kHz", spacing: "values", values: [-3, 4] },
    ],
  };
  mock.stored.set("file/" + path, { path, revision: "test", text: JSON.stringify(experiment) });
  try {
    const { id } = await browserRpc("submit", { path }) as { id: string };
    await vi.waitFor(async () => {
      await expect(browserRpc("get_run", { id })).resolves.toMatchObject({ status: "succeeded", results: [
        { display_point: { ["__proto__"]: 1, detuning_hz: -3 } },
        { display_point: { ["__proto__"]: 1, detuning_hz: 4 } },
        { display_point: { ["__proto__"]: 2, detuning_hz: -3 } },
        { display_point: { ["__proto__"]: 2, detuning_hz: 4 } },
      ] });
    });
    expect(vi.mocked(runEngine).mock.calls[0][0].points).toEqual([
      { fixed: 5, ["__proto__"]: 1e6, detuning_hz: -3000 },
      { fixed: 5, ["__proto__"]: 1e6, detuning_hz: 4000 },
      { fixed: 5, ["__proto__"]: 2e6, detuning_hz: -3000 },
      { fixed: 5, ["__proto__"]: 2e6, detuning_hz: 4000 },
    ]);
  } finally {
    mock.stored.delete("file/" + path);
  }
});

it("suppresses population deltas for different recorded levels and keeps other comparable metrics", async () => {
  const path = "experiments/population-comparison.lab.json";
  const key = "file/" + path;
  const experiment = { ...JSON.parse(recipe), axes: [] };
  const run = async (level: number, population: number, expectation: number) => {
    experiment.routine.options.population_level = level;
    mock.stored.set(key, { path, text: JSON.stringify(experiment), revision: String(level) });
    vi.mocked(runEngine).mockResolvedValueOnce([{ metrics: { population, expectation } }]);
    const { id } = await browserRpc("submit", { path, action: "run" }) as { id: string };
    await vi.waitFor(async () => {
      await expect(browserRpc("get_run", { id })).resolves.toMatchObject({ status: "succeeded" });
    });
    return id;
  };
  try {
    const first = await run(0, 0.875, 0.5);
    const differentLevel = await run(1, 0.125, 0.25);
    const sameLevel = await run(0, 0.75, 0.25);
    await expect(browserRpc("compare_runs", { first, second: differentLevel })).resolves.toEqual({
      matched_points: 1,
      points: [{ index: 0, point: {}, delta: { expectation: 0.25 } }],
      population_warning: expect.stringContaining("same recorded qudit level or basis state"),
    });
    await expect(browserRpc("compare_runs", { first, second: sameLevel })).resolves.toEqual({
      matched_points: 1,
      points: [{ index: 0, point: {}, delta: { population: 0.125, expectation: 0.25 } }],
    });
  } finally {
    mock.stored.delete(key);
  }
});

it("checks the compiled physical qudits when validating and running an edited CPU scope", async () => {
  const path = "experiments/surface17-chevron.lab.json";
  const saved = mock.stored.get("file/" + path) as SavedFile;
  const experiment = JSON.parse(recipe);
  experiment.routine.options.modes = [1];
  experiment.routine.options.level_counts = [3, 3];
  mock.stored.set("file/" + path, { ...saved, text: JSON.stringify(experiment), revision: "edited-scope" });
  vi.mocked(runEngine).mockResolvedValue([{ schedule: { layout: "flat", events: [{ operation: "drive", qudit: 0 }] } }]);
  const scopeError = {
    code: "simulation_scope",
    message: expect.stringMatching(/D1 \(physical ID 0\).*D2 \(physical ID 1\).*CPU simulation scope/),
  };
  try {
    await expect(browserRpc("validate", { recipe: experiment })).rejects.toMatchObject(scopeError);
    await expect(browserRpc("submit", { path, action: "run" })).rejects.toMatchObject(scopeError);
    expect(runEngine).toHaveBeenCalledTimes(2);
    expect(runEngine).toHaveBeenCalledWith(expect.objectContaining({
      action: "compile", source, entry: "chevron", points: [{ amplitude: 0, detuning_hz: -20e6 }],
      options: expect.objectContaining({ modes: [1], carriers: [0], controller_export: false }),
    }), expect.any(AbortSignal));
    await expect(browserRpc("list_runs", {})).resolves.toEqual([]);
  } finally {
    mock.stored.set("file/" + path, saved);
  }
});

it("accepts all broadcast members inside the scope and ignores idle or zero-trip events", async () => {
  const experiment = JSON.parse(recipe);
  experiment.routine.options.modes = [0, 1];
  experiment.routine.options.level_counts = [3, 3];
  const schedule = {
    layout: "loops",
    events: [
      { operation: "wait", qudit: 2 },
      { operation: "probe", qudit: 3 },
      { node: "loop", trips: 0, subtree_end: 4 },
      { operation: "drive", qudit: 4 },
      { operation: "drive", qudits: [0, 1] },
    ],
  };
  vi.mocked(runEngine).mockResolvedValue([{ schedule }]);
  await expect(browserRpc("validate", { recipe: experiment })).resolves.toMatchObject({ point_count: 153 });
  expect(runEngine).toHaveBeenCalledTimes(1);

  schedule.events[4].qudits = [0, 2];
  await expect(browserRpc("validate", { recipe: experiment })).rejects.toMatchObject({
    code: "simulation_scope", message: expect.stringMatching(/D3 \(physical ID 2\)/),
  });
});

it("keeps the simulation scope guard out of compile-only validation", async () => {
  const experiment = JSON.parse(recipe);
  experiment.routine.entry = "main";
  experiment.routine.options = { compile_only: true, concrete: true, place_qudits: false, clock_ghz: 2, bindings: {} };
  experiment.axes = [];
  await expect(browserRpc("validate", { recipe: experiment })).resolves.toMatchObject({ point_count: 1 });
  expect(runEngine).not.toHaveBeenCalled();
});

it("does not retry a failed run automatically", async () => {
  vi.mocked(runEngine).mockRejectedValueOnce(new Error("Engine unavailable"));
  const { id } = await initialRun();
  expect(id).toEqual(expect.any(String));
  await vi.waitFor(async () => {
    await expect(initialRun()).resolves.toEqual({ id, status: "failed" });
  });
  expect(runEngine).toHaveBeenCalledTimes(1);
});

it("indexes completed run summaries without reloading their recorded results for history", async () => {
  const { id } = await initialRun();
  await vi.waitFor(async () => {
    await expect(browserRpc("get_run", { id })).resolves.toMatchObject({ status: "succeeded" });
  });
  const history = await browserRpc("list_runs", {});
  expect(history).toEqual([expect.objectContaining({ id, status: "succeeded" })]);
  expect((history as Array<Record<string, unknown>>)[0]).not.toHaveProperty("results");
  expect(mock.batchRead).toHaveBeenCalledWith(["job/" + id]);
  expect(await browserRpc("list_runs", {})).toEqual(history);
  expect(mock.batchRead).toHaveBeenCalledTimes(1);
  await expect(browserRpc("get_run", { id })).resolves.toHaveProperty("results");
});

it.each([sourceKey, profileKey])("skips when %s was edited", async path => {
  const saved = mock.stored.get(path);
  try {
    edit(path);
    await expect(initialRun()).resolves.toEqual({ skipped: "modified" });
    expect(runEngine).not.toHaveBeenCalled();
  } finally {
    mock.stored.set(path, saved);
  }
});

it("checks again when creating the run if a file changed after planning", async () => {
  const saved = mock.stored.get(sourceKey);
  mock.beforeRunSave.mockImplementationOnce(() => edit(sourceKey));
  try {
    await expect(initialRun()).resolves.toEqual({ skipped: "modified" });
    expect(mock.beforeRunSave).toHaveBeenCalledTimes(1);
    expect(runEngine).not.toHaveBeenCalled();
    expect(await browserRpc("list_runs", {})).toEqual([]);
  } finally {
    mock.stored.set(sourceKey, saved);
  }
});

it.each([
  ["text/html; charset=utf-8", "<!-- app shell --><html>App shell</html>"],
  ["text/plain", "  \n<!doctype html><html>App shell</html>"],
])("does not seed the workspace with a fallback page served as %s", async (type, text) => {
  const original = mock.stored.get(sourceKey);
  mock.stored.delete(sourceKey);
  vi.stubGlobal("fetch", vi.fn(async () => new Response(text, { headers: { "Content-Type": type } })));
  try {
    await expect(browserRpc("read_file", { path: "routines/chevron.mlir" }))
      .rejects.toMatchObject({ code: "starter_unavailable" });
    expect(mock.stored.has(sourceKey)).toBe(false);
  } finally {
    mock.stored.set(sourceKey, original);
  }
});

it("retries a failed starter pack when a loose asset was unavailable", async () => {
  const original = mock.stored.get(sourceKey);
  mock.stored.delete(sourceKey);
  const packs = vi.fn()
    .mockResolvedValueOnce({ ok: false })
    .mockResolvedValue({ ok: true, json: async () => ({ "routines/chevron.mlir": source }) });
  vi.stubGlobal("fetch", vi.fn((url: URL) => url.pathname.endsWith("/packs/transmons.json")
    ? packs() : Promise.resolve({ ok: false })));
  try {
    await expect(browserRpc("read_file", { path: "routines/chevron.mlir" }))
      .rejects.toMatchObject({ code: "starter_unavailable" });
    await expect(browserRpc("read_file", { path: "routines/chevron.mlir" }))
      .resolves.toMatchObject({ text: source });
    expect(packs).toHaveBeenCalledTimes(2);
  } finally {
    mock.stored.set(sourceKey, original);
  }
});

it("lists paths without including the retired bundled Python example or changing the size API", async () => {
  const path = "routines/browser-python-mlir.py";
  const key = "file/" + path;
  const stock = { path, text: "import pulse_lab\n", revision: "921d3bbdda5eb735d67eae358cc2e9bdc0438c00fe07062ba67044683845cdf4" };
  mock.stored.set(key, stock);
  try {
    expect(await browserRpc("list_files", { paths_only: true })).not.toContainEqual({ path });
    mock.stored.set(key, { ...stock, revision: "edited", text: "# μ" });
    expect(await browserRpc("list_files", { paths_only: true })).toContainEqual({ path });
    expect(await browserRpc("list_files", {})).toContainEqual({ path, size: 4 });
  } finally {
    mock.stored.delete(key);
  }
});

async function hex(text: string) {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return Array.from(new Uint8Array(digest), value => value.toString(16).padStart(2, "0")).join("");
}

type Shared = { document: SharedExperiment; starter_workspace?: string };

it("shares the failure of the latest run and shows it to whoever opens the share", async () => {
  const path = "experiments/surface17-chevron.lab.json";
  vi.mocked(runEngine).mockRejectedValueOnce(new Error("Engine unavailable"));
  const { id } = await initialRun();
  await vi.waitFor(async () => {
    await expect(initialRun()).resolves.toEqual({ id, status: "failed" });
  });
  const { document, starter_workspace } = await browserRpc("share_browser_experiment", { path }) as Shared;
  expect(starter_workspace).toBeUndefined();
  expect(document).toMatchObject({ format: "cudaq-pulse.lab.share/2", experiment: { source },
    failure: { stage: "run", message: expect.stringContaining("Engine unavailable") } });
  expect(document.python).toBeUndefined();

  const opened = await browserRpc("import_browser_experiment", { payload: JSON.stringify(document) }) as
    { path: string; failure?: SharedExperiment["failure"] };
  expect(opened).toEqual({ path: expect.stringMatching(/^experiments\/shared-/), failure: document.failure });
  const { recipe: imported } = await browserRpc("read_recipe", { path: opened.path }) as { recipe: PortableExperiment["recipe"] };
  expect((await browserRpc("read_file", { path: imported.routine.source }) as SavedFile).text).toBe(source);
});

it("shares a Python capture as its source and captures it again when the share is opened", async () => {
  const kernel = { path: "routines/shared-rabi.py", text: "from calibration import amplitude\n\ndef rabi():\n    ...\n" };
  const module = { path: "routines/calibration.py", text: "amplitude = 0.5\n" };
  const settings = { path: kernel.path, bindings: { amplitude: 0.25 } };
  const mlir = "module {\n  func.func @rabi() {\n    return\n  }\n}\n";
  const { recipe } = JSON.parse(JSON.stringify(await browserRpc("read_recipe", { path: "experiments/surface17-chevron.lab.json" })));
  const experiment = { format: "cudaq-pulse.lab.experiment/1" as const,
    recipe: { ...recipe, name: "Shared Python Rabi", routine: { ...recipe.routine, entry: "rabi" } },
    python_capture: { source_revision: await hex(kernel.text) } };
  let capturedText = kernel.text;
  vi.mocked(captureBrowserPython).mockReset().mockImplementation(async () => ({
    experiment: { ...experiment, source: mlir, python_capture: { source_revision: await hex(capturedText) } },
    sources: [], locations: [],
  }) as unknown as Awaited<ReturnType<typeof captureBrowserPython>>);
  const shared: SharedExperiment = { format: "cudaq-pulse.lab.share/2", experiment,
    python: { settings, files: [kernel, module] } };

  const opened = await browserRpc("import_browser_experiment", { payload: JSON.stringify(shared) }) as { path: string };
  expect(captureBrowserPython).toHaveBeenCalledWith(expect.objectContaining({ source: kernel.text, path: kernel.path,
    bindings: settings.bindings }), expect.any(AbortSignal), new Map([[kernel.path, kernel.text], [module.path, module.text]]));
  const saved = (await browserRpc("read_recipe", { path: opened.path }) as { recipe: PortableExperiment["recipe"] & {
    python_capture: { settings: unknown } } }).recipe;
  expect((await browserRpc("read_file", { path: saved.routine.source }) as SavedFile).text).toBe(mlir);
  expect(saved.python_capture.settings).toEqual(settings);

  const { document } = await browserRpc("share_browser_experiment", { path: opened.path }) as Shared;
  expect(document.experiment.source).toBeUndefined();
  expect(document.python).toEqual({ settings, files: [kernel, module] });
  expect(document.failure).toBeUndefined();

  capturedText = kernel.text + "# edited\n";
  await expect(browserRpc("import_browser_experiment", { payload: JSON.stringify(shared) }))
    .rejects.toThrow(/does not match the capture/);
});
