// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen } from "@testing-library/react";
import { createRef } from "react";
import { MemoryRouter } from "react-router-dom";
import { expect, it, vi } from "vitest";
import { runPythonScript } from "../../pulse/browser/pythonRun";
import BrowserPythonCompile from "./BrowserPythonCompile";
import BrowserPythonRun from "./BrowserPythonRun";
import type { PythonCompiler } from "./pulseCompiler";

vi.mock("../../pulse/rpc", () => ({ rpc: vi.fn().mockResolvedValue([]) }));
vi.mock("../../pulse/browser/pythonRun", () => ({ runPythonScript: vi.fn() }));

it.each([
  { path: "routines/browser-python-drive.py", profiles: [], automatic: true },
  { path: "routines/browser-python-independent-pair.py", profiles: ["devices/browser-python-independent-pair.json"], automatic: true },
  { path: "routines/browser-python-independent-pair.py", profiles: [], automatic: false },
  { path: "routines/my-script.py", profiles: [], automatic: false },
])("selects automatic compilation for $path when its inputs support it ($automatic)", ({ path, profiles, automatic }) => {
  const ref = createRef<PythonCompiler>();
  render(<MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
    <BrowserPythonCompile ref={ref} path={path} paths={[path, ...profiles]} source="import cudaq_pulse"
      loading={false} compiling={false} visible={false} toolsHost={null} reportHost={null} />
  </MemoryRouter>);
  expect(ref.current?.automatic).toBe(automatic);
});

it("leads Python script errors with the first current-file frame and retains the full traceback", async () => {
  const path = "routines/example.py";
  const error = `Traceback (most recent call last):\n  File "/lib/python312.zip/_pyodide/_base.py", line 597, in eval_code_async\n  File "${path}", line 2, in <module>\n  File "${path}", line 1, in helper\nValueError: bad parameter`;
  vi.mocked(runPythonScript).mockResolvedValueOnce({ output: "Before error\n", runs: [], error });
  const onJump = vi.fn();
  const onRunning = vi.fn();
  const pane = (source: string) => <MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
    <BrowserPythonRun path={path} source={source} loading={false} onRunning={onRunning} onJump={onJump}
      reportHost={document.body} />
  </MemoryRouter>;
  const { rerender } = render(pane("def helper(): raise ValueError('bad parameter')\nhelper()"));
  fireEvent.click(screen.getByRole("button", { name: "Run Python script" }));
  const alert = await screen.findByRole("alert");
  expect(alert).toHaveTextContent("ValueError: bad parameter");
  expect(alert).toHaveTextContent("routines/example.py:2");
  expect(alert).not.toHaveTextContent("_pyodide");
  expect(screen.getByText("Before error")).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "Jump to line 2" }));
  expect(onJump).toHaveBeenCalledWith(2);
  const details = screen.getByText("Full traceback").closest("details");
  expect(details).not.toHaveAttribute("open");
  expect(details).toHaveTextContent("_pyodide/_base.py");
  rerender(pane("# Edited afterward\npass"));
  expect(screen.getByText("From an earlier draft.")).toBeVisible();
  expect(screen.queryByRole("button", { name: "Jump to line 2" })).not.toBeInTheDocument();
});
