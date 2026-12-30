// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { MemoryRouter } from "react-router-dom";
import { beforeAll, beforeEach, expect, it, vi } from "vitest";
import CalibrationDatabase from "../CalibrationDatabase";
import PulseCalibration from "../PulseCalibration";
import { rpc } from "../rpc";
import systemFile from "../test-fixtures/surface17-system.json";

vi.mock("../rpc", () => ({ rpc: vi.fn() }));
vi.mock("reactflow", () => ({
  default: ({ nodes }: { nodes: { id: string; data: { label: ReactNode } }[] }) =>
    <>{nodes.map(node => <div key={node.id}>{node.data.label}</div>)}</>,
  Background: () => null,
}));

const router = { v7_startTransition: true, v7_relativeSplatPath: true };

beforeAll(() => { Element.prototype.scrollIntoView = vi.fn(); });
beforeEach(() => { vi.clearAllMocks(); });

it("opens a revision record from its chart point", async () => {
  vi.mocked(rpc).mockResolvedValue([
    { id: "a", parameter: "pi_amplitude", status: "promoted", run_id: "r1", backend: "sim", target: "device", analysis: { value: 0.5, unit: "V" } },
    { id: "b", parameter: "pi_amplitude", status: "proposed", run_id: "r2", backend: "sim", target: "device", analysis: { value: 0.52, unit: "V" } },
  ] as never);
  render(<MemoryRouter future={router}><PulseCalibration /></MemoryRouter>);
  fireEvent.click(await screen.findByRole("button", { name: "pi_amplitude = 0.52 V, proposed, open record" }));
  const entry = document.getElementById("calibration-record-b")!;
  expect(entry).toHaveClass("is-highlighted");
  expect(entry).toHaveFocus();
});

it("shows truncated revision and run hashes that copy the full value", async () => {
  const revision = "0123456789abcdef0123456789abcdef01234567";
  vi.mocked(rpc).mockResolvedValue([
    { id: revision, parameter: "pi_amplitude", status: "promoted", run_id: "fedcba9876543210", backend: "sim", target: "device", analysis: { value: 0.5, unit: "V" } },
  ] as never);
  const writeText = vi.fn().mockResolvedValue(undefined);
  Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
  render(<MemoryRouter future={router}><PulseCalibration /></MemoryRouter>);
  const copy = await screen.findByRole("button", { name: "Copy revision 01234567" });
  expect(screen.getByTitle(revision)).toHaveTextContent(/^01234567$/);
  expect(screen.getByRole("link", { name: "Source run" })).toHaveAttribute("href", "/run?run=fedcba9876543210#recorded-run");
  fireEvent.click(copy);
  await waitFor(() => expect(copy).toHaveTextContent("Copied"));
  expect(writeText).toHaveBeenCalledWith(revision);

  writeText.mockRejectedValueOnce(new Error("denied"));
  const run = screen.getByRole("button", { name: "Copy run fedcba98" });
  fireEvent.click(run);
  const fallback = await screen.findByRole("textbox", { name: "Text to copy" }) as HTMLTextAreaElement;
  expect(writeText).toHaveBeenLastCalledWith("fedcba9876543210");
  expect(fallback).toHaveFocus();
  expect(fallback.value.slice(fallback.selectionStart, fallback.selectionEnd)).toBe("fedcba9876543210");
  expect(screen.getByText(/Couldn't copy\. Press/)).toHaveAttribute("role", "status");
  Reflect.deleteProperty(navigator, "clipboard");
});

it("keeps the empty revisions message", async () => {
  vi.mocked(rpc).mockResolvedValue([] as never);
  render(<MemoryRouter future={router}><PulseCalibration /></MemoryRouter>);
  expect(await screen.findByText("No calibration revisions are recorded in this project.")).toBeInTheDocument();
});

it("selects a qudit from the per-qudit value chart", async () => {
  const path = "devices/surface17-system.json";
  const recipePath = "experiments/gate.lab.json";
  const saved = {
    list_recipes: [{ name: "Square calibration", path: recipePath }], list_files: [{ path, size: 5427 }],
    read_recipe: { path: recipePath, revision: "recipe", recipe: {
      name: "Square calibration", target: "surface17", axes: [],
      routine: { kind: "python", source: "routine.py", entry: "gate", options: { system_file: path } },
    } },
    read_file: { path, text: JSON.stringify(systemFile), revision: "rev" },
  };
  vi.mocked(rpc).mockImplementation(async method => saved[method as keyof typeof saved] as never);
  render(<MemoryRouter future={router}>
    <CalibrationDatabase workspace={{ name: "Device lab", root: "/lab", default_recipe: recipePath, environment: {} }} />
  </MemoryRouter>);
  const field = await screen.findByRole("combobox", { name: "Chart field" });
  expect(field).toHaveValue("frequency_hz");
  expect(screen.getByRole("button", { name: "Copy revision rev" })).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Select Z1 (q13), frequency 6.328 GHz" }));
  expect(screen.getByRole("button", { name: "Z1, Qudit 13" })).toHaveAttribute("aria-pressed", "true");
  fireEvent.change(field, { target: { value: "t1_us" } });
  expect(screen.getByRole("button", { name: "Select D1 (q0), t1 29.1 µs" })).toHaveAttribute("aria-pressed", "false");
});
