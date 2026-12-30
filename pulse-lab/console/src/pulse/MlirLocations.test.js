// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, waitFor, within } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { installCompilerOutput } from "../../../web/compiler-output.js";
import { hideMlirLocations } from "../../../web/mlir-locations.js";

it("hides nested MLIR locations while retaining the operation, arguments and comments", () => {
  const filename = JSON.stringify('routines/control("real").py');
  const location = `loc(fused<affine_map<(d0) -> (d0)>>[callsite(${filename}:19:3 at #outer), unknown])`;
  const input = `  func.func @entry(%pulse: f64 ${location}) ${location} { // real loc(unknown)`;
  expect(hideMlirLocations(input)).toBe("  func.func @entry(%pulse: f64) { // real loc(unknown)");
  expect(hideMlirLocations(`  #loc10 = ${location}`)).toBeNull();
  expect(hideMlirLocations(`  #loc10 = ${location} // physical source`)).toBe("  // physical source");
});

it("leaves location-like text in strings, symbols, real comments and incomplete input", () => {
  const untouched = [
    '  %str = custom.text "show loc(unknown) and \\"quotes\\""',
    "  // This comment refers to loc(unknown)",
    "  call @loc(%arg) : (i64) -> ()",
    "  %loc = dialect.loc(%arg) : (i64) -> i64",
    "  %0 = pulse.wait %arg loc(fused[#unclosed",
  ];
  for (const line of untouched) expect(hideMlirLocations(line)).toBe(line);
});

it("cleans native MLIR display without changing source actions, Copy or Download", async () => {
  const raw = [
    '#loc = loc("entry.py":19:7)',
    "  pulse.sync %drive loc(#loc)",
  ].join("\n");
  const llvm = "define void @loc() ; loc(unknown)";
  const root = document.createElement("div");
  document.body.append(root);
  const copy = vi.fn().mockResolvedValue(undefined);
  const clipboard = Object.getOwnPropertyDescriptor(navigator, "clipboard");
  Object.defineProperty(navigator, "clipboard", { value: { writeText: copy }, configurable: true });
  try {
    const readArtifact = vi.fn(async name => ({
      text: name === "llvm" ? llvm : raw, encoding: "utf-8", downloadUrl: "/artifact?name=" + name,
    }));
    const openSourceLine = vi.fn();
    const output = installCompilerOutput(root, { readArtifact, openSourceLine });
    output.update({
      run: { id: "run-1", action: "compile", status: "succeeded", recipe: { routine: { source: "entry.py" } } },
      artifacts: [{ name: "scheduled_mlir", path: "scheduled.mlir" }, { name: "llvm", path: "result.ll" }],
    });
    const view = within(root);
    const source = await view.findByRole("button", { name: "Open recorded source entry.py:19" });
    expect(source).toHaveTextContent("2");
    expect(root.querySelector(".compiler-output-code").textContent).not.toContain("loc(");
    fireEvent.click(source);
    expect(openSourceLine).toHaveBeenCalledWith({ path: "entry.py", line: 19, runId: "run-1" });
    fireEvent.click(view.getByRole("button", { name: "Copy", exact: true }));
    expect(copy).toHaveBeenCalledWith(raw);
    expect(view.getByRole("link", { name: "Download" }).href).toContain("/artifact?name=scheduled_mlir");
    fireEvent.change(view.getByRole("combobox"), { target: { value: "llvm" } });
    await waitFor(() => expect(root.querySelector(".compiler-output-code").textContent).toContain(llvm));
  } finally {
    root.remove();
    if (clipboard) Object.defineProperty(navigator, "clipboard", clipboard);
    else delete navigator.clipboard;
  }
});
