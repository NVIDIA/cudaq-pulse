// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { afterEach, expect, it, vi } from "vitest";
import { readWorkbenchTheme, saveWorkbenchTheme } from "../../../web/theme.js";

async function openConsole() {
  vi.resetModules();
  return (await import("../stores/experimentStore")).useExperimentStore;
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  localStorage.removeItem("nvqconsole.theme");
  localStorage.removeItem("pulse-lab-theme");
});

it.each([
  ["dark", "nvidia"],
  ["light", "nvidia-light"],
] as const)("shares %s in both directions", async (appearance, expected) => {
  saveWorkbenchTheme(appearance);
  const store = await openConsole();
  expect(store.getState().theme).toBe(expected);
  store.getState().setTheme(appearance === "dark" ? "nvidia-light" : "nvidia");
  expect(readWorkbenchTheme()).toBe(appearance === "dark" ? "light" : "dark");
});

it("displays Retro as light in the workbench without replacing it", async () => {
  const store = await openConsole();
  store.getState().setTheme("nvidia-retro");
  expect(readWorkbenchTheme()).toBe("light");
  expect((await openConsole()).getState().theme).toBe("nvidia-retro");
});

it("does not save the workbench's system fallback as an explicit choice", () => {
  vi.stubGlobal("matchMedia", () => ({ matches: true }));
  expect(readWorkbenchTheme()).toBe("light");
  expect(localStorage.getItem("nvqconsole.theme")).toBeNull();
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
