// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { afterEach, expect, it, vi } from "vitest";

async function openConsole() {
  vi.resetModules();
  return (await import("../stores/experimentStore")).useExperimentStore;
}

afterEach(() => {
  vi.restoreAllMocks();
  localStorage.removeItem("nvqconsole.theme");
  localStorage.removeItem("pulse-lab-theme");
});

it.each([
  ["dark", "nvidia"],
  ["light", "nvidia-light"],
])("migrates the workbench's saved %s preference when opening the console", async (saved, expected) => {
  localStorage.setItem("pulse-lab-theme", saved);
  const store = await openConsole();
  expect(store.getState().theme).toBe(expected);
  expect(localStorage.getItem("nvqconsole.theme")).toBe(expected);
  expect(localStorage.getItem("pulse-lab-theme")).toBeNull();
});

it("prefers an explicit console choice when both preferences exist", async () => {
  localStorage.setItem("nvqconsole.theme", "nvidia-retro");
  localStorage.setItem("pulse-lab-theme", "dark");
  const store = await openConsole();
  expect(store.getState().theme).toBe("nvidia-retro");
  store.getState().setTheme("nvidia-light");
  expect(localStorage.getItem("nvqconsole.theme")).toBe("nvidia-light");
  expect(localStorage.getItem("pulse-lab-theme")).toBeNull();
});

it("keeps the old preference if the browser blocks migration", async () => {
  localStorage.setItem("pulse-lab-theme", "light");
  vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => { throw new Error("Storage disabled"); });
  const store = await openConsole();
  expect(store.getState().theme).toBe("nvidia-light");
  expect(localStorage.getItem("pulse-lab-theme")).toBe("light");
  store.getState().setTheme("nvidia");
  expect(store.getState().theme).toBe("nvidia");
});
