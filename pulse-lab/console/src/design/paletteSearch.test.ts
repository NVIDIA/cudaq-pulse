// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, it } from "vitest";
import { searchPalette } from "./paletteSearch";

const items = [
  { label: "Rabi", group: "Experiments", hint: "experiments/surface17-rabi.lab.json", keywords: "visual transmon" },
  { label: "rabi.py", group: "Files", hint: "routines/transmon/rabi.py" },
  { label: "rabi.py", group: "Files", hint: "routines/storage/rabi.py" },
  { label: "Device", group: "Go to", keywords: "hardware qubits topology" },
  { label: "Device › Control electronics", group: "Sections", keywords: "routing wiring DAC readout" },
  { label: "Open Neutral Atoms", group: "Workspaces", keywords: "rydberg simulated" },
];

it("prioritizes the experiment title and handles multiword input in any order", () => {
  expect(searchPalette(items, "Rabi")[0]).toBe(items[0]);
  expect(searchPalette(items, "visual Rabi transmon")).toEqual([items[0]]);
  expect(searchPalette(items, "17 rabi")).toEqual([items[0]]);
  expect(searchPalette(items, "atoms neutral")[0]).toBe(items[5]);
});

it("uses full project paths and disambiguates files with the same name", () => {
  expect(searchPalette(items, "routines/storage/rabi.py")[0]).toBe(items[2]);
  expect(searchPalette(items, "transmon rabi py")[0]).toBe(items[1]);
});

it("finds controls by related terms and tolerates a common typo", () => {
  expect(searchPalette(items, "Dac wiring")[0]).toBe(items[4]);
  expect(searchPalette(items, "electornics")[0]).toBe(items[4]);
  expect(searchPalette(items, "control oscillator unrelated")).toEqual([]);
});
