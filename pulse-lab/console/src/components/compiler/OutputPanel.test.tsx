// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { rpc } from "../../pulse/rpc";
import OutputPanel from "./OutputPanel";
import type { Run } from "./pulseCompiler";

vi.mock("@monaco-editor/react", () => ({ default: ({ value }: { value?: string }) => <pre data-testid="output-code">{value}</pre> }));
vi.mock("../../pulse/rpc", () => ({ rpc: vi.fn(), scopedUrl: (path: string) => path }));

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

it("opens the exact trace row when schedule metadata cannot distinguish two timed operations", async () => {
  const run: Run = {
    id: "ambiguous", action: "compile", status: "succeeded", recipe_path: "experiments/drive.lab.json",
    schedule: { events: ["a", "b"].map(channel => ({
      operation: "drive", channel, start_ns: 0, duration_ns: 48, start_cycles: 0, duration_cycles: 48,
    })) },
    artifacts: { scheduled_mlir: {} },
  };
  const onLineFocus = vi.fn();
  vi.mocked(rpc).mockResolvedValueOnce({
    text: "pulse.drive %0 <{start_cycles = 0 : i64, duration_cycles = 48 : i64}>",
    encoding: "utf-8", downloadUrl: "",
  });
  render(<OutputPanel result={{ run }} busy={false} error="" source="drive.mlir" sourceText="" saved
    fontSize={12} snapshot="" onJump={vi.fn()} onMappedLines={vi.fn()} onLineFocus={onLineFocus}
    onController={vi.fn()} onSaveMlir={vi.fn()} />);
  await waitFor(() => expect(screen.getByTestId("output-code")).toHaveTextContent("pulse.drive"));
  fireEvent.click(screen.getByRole("button", { name: /Instruction 1 drive on b/ }));
  await waitFor(() => expect(screen.getByRole("combobox", { name: "Compiler output" })).toHaveValue("@trace"));
  expect(screen.getByTestId("output-code")).toHaveTextContent(/0 ns \+48 ns\s+b\s+drive/);
  expect(onLineFocus).toHaveBeenLastCalledWith(undefined, true);
});
