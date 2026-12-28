// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import OutputPanel from "./OutputPanel";
import type { Run } from "./pulseCompiler";

vi.mock("@monaco-editor/react", () => ({ default: () => null }));

it("labels earlier output and opens its actual recorded point", () => {
  const run: Run = {
    id: "compiled", action: "compile", status: "succeeded", recipe_path: "experiments/drive.lab.json",
    point_index: 0, schedule: { events: [] },
  };
  const onController = vi.fn();
  const props = {
    result: { run }, busy: false, error: "", source: "drive.py", saved: true, sourceText: "", fontSize: 12,
    snapshot: "", onJump: vi.fn(), onMappedLines: vi.fn(), onController, onSaveMlir: vi.fn(),
  };
  const { rerender } = render(<OutputPanel {...props} selectedPoint={0} />);
  expect(screen.getByRole("status")).toHaveTextContent("Compiled");
  rerender(<OutputPanel {...props} selectedPoint={4} />);
  expect(screen.getByRole("status")).toHaveTextContent("Earlier output · Point 1");
  expect(screen.getByText("Point 5 is selected. Compile it to update this output.")).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "Inspect recorded point 1" }));
  expect(onController).toHaveBeenCalledWith(run, 0);
});
