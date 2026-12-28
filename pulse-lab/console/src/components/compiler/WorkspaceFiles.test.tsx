// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { browserPythonExampleAssets } from "../../pulse/browser/pythonExamples";
import { rustRecorderExample } from "../../pulse/browser/rustStarters";
import WorkspaceFiles from "./WorkspaceFiles";

it("groups old and new starter sources in Examples while preserving their exact paths", () => {
  const onOpen = vi.fn();
  render(<WorkspaceFiles starter="transmons" paths={[
    "routines/transmon-drive.rs", "examples/transmon-hahn-echo.py", "devices/target.json",
  ]} activePath="examples/transmon-hahn-echo.py" drafts={[]} onOpen={onOpen} onNew={vi.fn()} onClose={vi.fn()} />);
  expect(screen.getAllByRole("button", { name: "Examples" })).toHaveLength(1);
  expect(screen.queryByRole("heading", { name: "Experiments" })).not.toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "routines" })).not.toBeInTheDocument();
  const python = screen.getByRole("button", { name: /Transmon Hahn echo.*\.py/ });
  const rust = screen.getByRole("button", { name: /Transmon Rabi amplitude sweep.*\.rs/ });
  expect(python.compareDocumentPosition(rust) & Node.DOCUMENT_POSITION_FOLLOWING).not.toBe(0);
  fireEvent.click(rust);
  expect(onOpen).toHaveBeenCalledWith("routines/transmon-drive.rs");
  fireEvent.change(screen.getByRole("searchbox", { name: "Filter workspace files" }), { target: { value: "hahn py" } });
  expect(python).toHaveAttribute("title", "examples/transmon-hahn-echo.py");
  expect(screen.queryByRole("button", { name: /Transmon Rabi amplitude sweep/ })).not.toBeInTheDocument();
});

it("opens the browser tutorials by name from the Examples folder", () => {
  const onOpen = vi.fn();
  render(<WorkspaceFiles starter="transmons"
    paths={[...browserPythonExampleAssets.map(({ path }) => path), rustRecorderExample.source.path, rustRecorderExample.target.path]}
    activePath="" drafts={[]} onOpen={onOpen} onNew={vi.fn()} onClose={vi.fn()} />);
  const examples = screen.getByRole("button", { name: "Examples" });
  expect(examples).toHaveAttribute("aria-expanded", "true");
  const tutorials = [
    ["Repeated transmon drive .py", "routines/browser-python-drive.py"],
    ["Independent drive on two transmons .py", "routines/browser-python-independent-pair.py"],
    ["Waveform envelopes .py", "routines/browser-python-waveform-suite.py"],
    ["Flux tuning on a transmon pair .py", "routines/browser-python-flux-pair.py"],
    ["Terminal readout .py", "routines/browser-python-readout.py"],
    ["Run Pulse MLIR from Python .py", "routines/browser-python-mlir.py"],
    ["Two-carrier Rust recorder .rs", rustRecorderExample.source.path],
  ];
  for (const [name, path] of tutorials) {
    const entry = screen.getByRole("button", { name });
    expect(examples.parentElement).toContainElement(entry);
    fireEvent.click(entry);
    expect(onOpen).toHaveBeenLastCalledWith(path);
  }
  fireEvent.click(examples);
  expect(screen.queryByRole("button", { name: "Two-carrier Rust recorder .rs" })).not.toBeInTheDocument();
});
