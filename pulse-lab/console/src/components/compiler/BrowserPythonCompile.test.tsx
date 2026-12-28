// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { render } from "@testing-library/react";
import { createRef } from "react";
import { MemoryRouter } from "react-router-dom";
import { expect, it, vi } from "vitest";
import BrowserPythonCompile from "./BrowserPythonCompile";
import type { PythonCompiler } from "./pulseCompiler";

vi.mock("../../pulse/rpc", () => ({ rpc: vi.fn().mockResolvedValue([]) }));

it.each([
  { path: "routines/browser-python-drive.py", profiles: [], automatic: true },
  { path: "routines/browser-python-independent-pair.py", profiles: ["devices/browser-python-independent-pair.json"], automatic: true },
  { path: "routines/browser-python-independent-pair.py", profiles: [], automatic: false },
  { path: "routines/browser-python-mlir.py", profiles: [], automatic: false },
  { path: "routines/my-script.py", profiles: [], automatic: false },
])("selects automatic compilation for $path when its inputs support it ($automatic)", ({ path, profiles, automatic }) => {
  const ref = createRef<PythonCompiler>();
  render(<MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
    <BrowserPythonCompile ref={ref} path={path} paths={[path, ...profiles]} source="import cudaq_pulse"
      loading={false} compiling={false} visible={false} toolsHost={null} reportHost={null} />
  </MemoryRouter>);
  expect(ref.current?.automatic).toBe(automatic);
});
