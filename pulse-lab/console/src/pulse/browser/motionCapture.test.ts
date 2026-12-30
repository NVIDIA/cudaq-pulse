// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { afterAll, beforeAll, expect, it, vi } from "vitest";
import { runEngine } from "./engine";
import type { PortableExperiment } from "./portable";
import { browserRpc } from "./workspace";

const stored = vi.hoisted(() => new Map<string, unknown>());
vi.mock("./storage", () => ({
  BrowserStore: class {
    async get(key: string) { return stored.get(key); }
    async keys(directory: string) {
      return [...stored.keys()].filter(key => key.startsWith(directory)).map(key => key.slice(directory.length));
    }
    async list() { return []; }
    async update(key: string, change: (value: unknown) => unknown) {
      const next = change(stored.get(key));
      stored.set(key, next);
      return next;
    }
    async seedFiles(files: Array<{ path: string }>) {
      files.forEach(file => stored.set("file/" + file.path, file));
      return true;
    }
  },
}));
vi.mock("./engine", () => ({ runEngine: vi.fn() }));

const bundle: PortableExperiment = {
  format: "cudaq-pulse.lab.experiment/1",
  source: "module { func.func @main() { return } }",
  recipe: { name: "Recorded motion", target: "Neutral atoms", axes: [], parameters: {}, shots: 0, routine: {
    kind: "mlir", source: "recorded-motion.mlir", entry: "main",
    options: { compile_only: true, concrete: true, place_qudits: false, bindings: {}, clock_ghz: 1 },
  } },
};

beforeAll(() => {
  vi.stubGlobal("crypto", {
    randomUUID: () => "recorded-motion-test",
    subtle: { digest: async () => new Uint8Array(32).buffer },
  });
  vi.stubGlobal("fetch", vi.fn(async () => ({ ok: true, text: async () => "" })));
});

afterAll(() => { vi.unstubAllGlobals(); });

it("imports a concrete motion compile, blocks Run before invoking the engine, and preserves its schedule", async () => {
  const { path } = await browserRpc("import_browser_experiment", { payload: JSON.stringify(bundle) }) as { path: string };
  await expect(browserRpc("submit", { path, action: "run" })).rejects.toMatchObject({
    code: "unsupported_action", message: expect.stringContaining("compile-only"),
  });
  expect(runEngine).not.toHaveBeenCalled();

  const schedule = { clock_ghz: 1, motion_events: [{ line: 0, start_cycles: 0, duration_cycles: 40_000 }] };
  vi.mocked(runEngine).mockResolvedValue([{ schedule }]);
  const { id } = await browserRpc("submit", { path, action: "compile" }) as { id: string };
  expect(runEngine).toHaveBeenCalledWith(expect.objectContaining({
    action: "compile", source: bundle.source, entry: "main", points: [{}],
    options: expect.objectContaining(bundle.recipe.routine.options),
  }), expect.any(AbortSignal), expect.any(Function));
  await vi.waitFor(async () => {
    await expect(browserRpc("get_run", { id })).resolves.toMatchObject({ status: "succeeded", schedule });
  });
});

it.each([{ bindings: { duration: 40_000 } }, { place_qudits: true }, { concrete: false }, { clock_ghz: 0 }])(
  "rejects an inconsistent motion capture (%j)", async options => {
    const invalid = { ...bundle, recipe: { ...bundle.recipe, routine: {
      ...bundle.recipe.routine, options: { ...bundle.recipe.routine.options, ...options },
    } } };
    await expect(browserRpc("import_browser_experiment", { payload: JSON.stringify(invalid) })).rejects.toThrow(/concrete Pulse MLIR/);
  },
);
