// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import golden from "./__fixtures__/shared-experiment.json";
import { decodeShare, sharedExperiment, validCaptureSettings, type SharedExperiment } from "./portable";

const recipe = golden.document.experiment.recipe;
const kernel = { path: "routines/rabi.py", text: "def rabi(amplitude: float):\n    ...\n" };
const python: SharedExperiment = {
  format: "cudaq-pulse.lab.share/2",
  experiment: { format: "cudaq-pulse.lab.experiment/1", recipe: recipe as SharedExperiment["experiment"]["recipe"] },
  python: { settings: { path: kernel.path, bindings: { amplitude: 0.5 } }, files: [kernel] },
};

describe("shared experiments", () => {
  it("opens the golden share link", () => {
    const document = sharedExperiment(JSON.parse(decodeShare(golden.link.split("share=")[1])));
    expect(document).toEqual(golden.document);
    expect(document.failure).toEqual({ stage: "run", message: expect.stringContaining("exceeds") });
  });

  it("accepts a Python share without its Pulse MLIR", () => {
    expect(sharedExperiment(python)).toBe(python);
  });

  it.each([
    ["no program", { ...python, python: undefined }],
    ["settings naming a file it does not carry", { ...python, python: { ...python.python!, settings: { path: "routines/other.py" } } }],
    ["a device it does not carry", { ...python, python: { ...python.python!, settings: { path: kernel.path, device: "devices/x.json" } } }],
    ["duplicate files", { ...python, python: { ...python.python!, files: [kernel, kernel] } }],
    ["too many files", { ...python, python: { ...python.python!,
      files: Array.from({ length: 37 }, (_, index) => ({ path: index ? `lib${index}.py` : kernel.path, text: "" })) } }],
    ["a failure from another stage", { ...python, failure: { stage: "capture", message: "x" } }],
    ["an oversized failure", { ...python, failure: { stage: "run", message: "x".repeat(8 * 1024 + 1) } }],
    ["a bad recipe", { ...python, experiment: { ...python.experiment, recipe: {} } }],
    ["another format", { ...python, format: "cudaq-pulse.lab.share/3" }],
  ])("rejects %s", (_, document) => {
    expect(() => sharedExperiment(document)).toThrow(/Choose a Pulse Lab/);
  });

  it("checks capture settings", () => {
    const files = new Set([kernel.path, "devices/pair.json"]);
    expect(validCaptureSettings({ path: kernel.path, device: "devices/pair.json" }, files)).toBe(true);
    expect(validCaptureSettings({ path: kernel.path, bindings: { amplitude: Number.NaN } }, files)).toBe(false);
    expect(validCaptureSettings({ path: kernel.path, bindings: [1] }, files)).toBe(false);
    expect(validCaptureSettings({ path: kernel.path, recipe: { target: "t", axes: [], metricLevel: 1, dt: 0.1,
      projection: "trapped_ion" } }, files)).toBe(false);
    expect(validCaptureSettings(null, files)).toBe(false);
  });
});
