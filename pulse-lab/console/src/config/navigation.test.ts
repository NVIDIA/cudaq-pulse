// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, it } from "vitest";
import { DEVICE_CATEGORIES, deviceCategorySearch, legacyQecLocation, NAV_TABS, resolveDeviceCategory, SECTION_NAV, workspaceRecipeSearch } from "./navigation";

it("orders Device, Calibration, Compiler and Run and excludes QEC from section search", () => {
  expect(NAV_TABS.map(tab => tab.to)).toEqual(["/device", "/calibration", "/", "/run"]);
  expect(SECTION_NAV).not.toHaveProperty("/qec");
});

it("opens Calibration through the database or isolated calibration setup", () => {
  expect(SECTION_NAV["/calibration"].slice(0, 2)).toEqual([
    expect.objectContaining({ id: "calibration-database", label: "Calibration database" }),
    expect.objectContaining({ id: "builder", label: "Run calibration" }),
  ]);
});

it("links Run to the open Compiler configuration without reusing a separate calibration setup", () => {
  const calibration = "experiments/calibration.lab.json";
  const compiler = "experiments/experiment.lab.json";
  expect(new URLSearchParams(workspaceRecipeSearch("/run", calibration, compiler)).get("recipe")).toBe(compiler);
  expect(workspaceRecipeSearch("/run", calibration, "")).toBe("");
  expect(new URLSearchParams(workspaceRecipeSearch("/calibration", calibration, compiler)).get("recipe")).toBe(calibration);
});

it("keeps the loaded working Device recipe when opening Run", () => {
  const compiler = "experiments/browser-rabi.lab.json";
  const working = "experiments/browser-visual-rabi.lab.json";
  const search = new URLSearchParams({ recipe: working }).toString();
  const from = { pathname: "/device", search };
  expect(workspaceRecipeSearch("/run", working, compiler, from)).toBe(search);
  expect(workspaceRecipeSearch("/run", "", compiler, from)).toBe(new URLSearchParams({ recipe: compiler }).toString());
  expect(workspaceRecipeSearch("/run", working, compiler, { ...from, search: search + "&run=recorded" }))
    .toBe(new URLSearchParams({ recipe: compiler }).toString());
  expect(workspaceRecipeSearch("/run", working, "", from)).toBe("");
});

it("opens recorded readout from a legacy QEC bookmark", () => {
  expect(legacyQecLocation("?run=partner-run&point=7&working_recipe=experiments%2Fworking.lab.json&overview=1"))
    .toEqual({
      pathname: "/run",
      search: "recipe=experiments%2Fworking.lab.json&run=partner-run&point=7&view=measurements",
      hash: "measurements",
    });
  expect(legacyQecLocation("?overview=1")).toEqual({ pathname: "/run", search: "", hash: "run" });
});

it("resolves Device category links and legacy anchors without dropping run context", () => {
  expect(DEVICE_CATEGORIES.map(category => category.label)).toEqual(["Quantum", "Control System"]);
  const search = "recipe=experiments%2Fpulse.lab.json&run=recorded&point=4&view=measurements";
  expect(resolveDeviceCategory(search, "")).toBe("all");
  expect(resolveDeviceCategory(search, "#control-composition")).toBe("all");
  expect(resolveDeviceCategory(search, "#adapters")).toBe("all");
  const controls = deviceCategorySearch(search, "control-system");
  expect(controls).toBe(search + "&category=control-system");
  expect(resolveDeviceCategory(controls, "")).toBe("control-system");
  expect(resolveDeviceCategory(controls, "#topology")).toBe("quantum");
  expect(deviceCategorySearch(controls, "all")).toBe(search);
  expect(resolveDeviceCategory(deviceCategorySearch(search, "quantum"), "")).toBe("quantum");
});
