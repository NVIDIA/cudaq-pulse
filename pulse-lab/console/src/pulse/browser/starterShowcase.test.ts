// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { afterEach, beforeEach, expect, it, vi } from "vitest";
import recipe from "../../../../browser-starter/experiments/surface17-chevron.lab.json?raw";
import source from "../../../../browser-starter/routines/chevron.mlir?raw";
import target from "../../../../browser-starter/devices/chevron-target.json?raw";
import device from "../../../../examples/starters/transmons/devices/surface17-system.json?raw";
import { runEngine } from "./engine";
import { browserRpc } from "./workspace";

interface SavedFile { path: string; text: string; revision: string }
interface ExpectedFile { path: string; revision: string | null; conflict: () => never }

const mock = vi.hoisted(() => ({
  stored: new Map<string, unknown>(),
  beforeRunSave: vi.fn(),
}));

vi.mock("./storage", () => ({
  BrowserStore: class {
    async get(key: string) { return mock.stored.get(key); }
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
    async seedFiles(files: SavedFile[]) {
      files.forEach(file => mock.stored.set("file/" + file.path, file));
      return true;
    }
  },
}));
vi.mock("./engine", () => ({ runEngine: vi.fn() }));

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
        return Uint32Array.of(digest).buffer;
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
  await browserRpc("workspace", {});
  for (const key of mock.stored.keys()) if (key.startsWith("job/")) mock.stored.delete(key);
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

it("does not retry a failed run automatically", async () => {
  vi.mocked(runEngine).mockRejectedValueOnce(new Error("Engine unavailable"));
  const { id } = await initialRun();
  expect(id).toEqual(expect.any(String));
  await vi.waitFor(async () => {
    await expect(initialRun()).resolves.toEqual({ id, status: "failed" });
  });
  expect(runEngine).toHaveBeenCalledTimes(1);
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
