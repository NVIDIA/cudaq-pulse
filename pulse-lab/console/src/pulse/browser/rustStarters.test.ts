// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, test } from "vitest";
import { adaptRustStarter, rustStarterRecipe, rustStarters } from "./rustStarters";

test("stock Rust kernels retain their source and the configured one-carrier sweep", () => {
  expect(rustStarters.size).toBe(6);
  for (const starter of rustStarters.values()) {
    const source = "#![allow(dead_code)]\nmod calibration;\n// saved source\n";
    const generated = adaptRustStarter(source, starter);
    expect(generated.startsWith(source)).toBe(true);
    expect(generated).toContain("super::lab_kernel(&target)");
    expect(generated).toContain("kernel.qudit_count() != 1");
    const bindings = Object.fromEntries(starter.axes.map(axis => [axis.name, 0]));
    const recipe = rustStarterRecipe(starter, {
      source, target: "Rust recorder", parameters: { ...bindings, added: 0 },
      options: { modes: [0], level_counts: starter.routine.options.level_counts, place_qudits: false },
    });
    expect(recipe.axes).toEqual(starter.axes);
    expect(recipe.parameters).toEqual({ added: 0 });
    expect(recipe.target).toBe(starter.target);
    expect(recipe.routine.options).toMatchObject({ modes: [0], t1_ns: starter.routine.options.t1_ns });
  }
});

test("removing or renaming a stock parameter drops the stale sweep axis", () => {
  const starter = rustStarters.get("routines/rydberg-rabi.rs")!;
  const recipe = rustStarterRecipe(starter, {
    source: "", target: "Rust recorder", parameters: { detuning_hz: 0, renamed_amplitude: 0 }, options: {},
  });
  expect(recipe.axes).toEqual([expect.objectContaining({ name: "detuning_hz", unit: "MHz" })]);
  expect(recipe.parameters).toEqual({ renamed_amplitude: 0 });
});
