// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, it } from "vitest";
import { SECTION_NAV } from "../config/navigation";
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

it("matches common first-use questions and prioritizes a specific I/Q example", () => {
  const tour = { label: "Start guided tour", group: "Help", keywords: "onboarding getting started" };
  const results = { label: "Run › Results", group: "Sections", keywords: "recorded outputs IQ plot" };
  const recording = { label: "Simulated I/Q recording", group: "Examples", keywords: "iq scatter plot readout samples" };
  expect(searchPalette([tour, ...items], "How do I start?")[0]).toBe(tour);
  expect(searchPalette(items, "Where can I find the control wiring?")[0]).toBe(items[4]);
  expect(searchPalette([results, recording], "I/Q plot")[0]).toBe(recording);
});

it("finds experiment actions and plots from common descriptions", () => {
  const sections = [
    ...SECTION_NAV["/run"].map(section => ({ ...section, label: `Run › ${section.label}`, group: "Sections" })),
    ...SECTION_NAV["/calibration"].map(section => ({ ...section, label: `Calibration › ${section.label}`, group: "Sections" })),
  ];
  expect(searchPalette(sections, "run current code")[0]?.id).toBe("run");
  expect(searchPalette(sections, "run a pulse experiment")[0]?.id).toBe("run");
  expect(searchPalette(sections, "change pulse duration")[0]?.id).toBe("builder");
  expect(searchPalette(sections, "find a colleague’s result")[0]?.id).toBe("recorded-run");
  expect(searchPalette(sections, "recorded inputs")[0]?.id).toBe("recorded-run");
  const guide = { label: "Learn: Read a heatmap slice", group: "Learn" };
  expect(searchPalette(sections, "show heatmap").map(section => section.id)).toEqual(expect.arrayContaining(["results", "heatmap"]));
  expect(searchPalette([...sections, guide], "show heatmap")[0]).toMatchObject({ id: "results" });
  expect(searchPalette([...sections, guide], "read heatmap slice")[0]).toBe(guide);
});
