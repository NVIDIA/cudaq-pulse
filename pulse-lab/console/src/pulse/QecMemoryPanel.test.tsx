// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, within } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import QecMemoryPanel from "./QecMemoryPanel";
import { rpc } from "./rpc";

vi.mock("./rpc", () => ({
  rpc: vi.fn().mockRejectedValue({ code: "not_found" }),
}));

it("offers the native stock decoder check only for the rotated cat code's X basis", async () => {
  render(<QecMemoryPanel starter="cat-qubits" />);
  const basis = await screen.findByRole("combobox", { name: "Logical basis" });
  expect(basis).toHaveValue("X");
  expect(screen.getByText("CUDA-Q QEC SDK check")).toBeInTheDocument();
  fireEvent.change(basis, { target: { value: "Z" } });
  expect(screen.getByText("This code has no Z-basis checks for the SDK comparison.")).toBeInTheDocument();
  expect(screen.queryByText("CUDA-Q QEC SDK check")).not.toBeInTheDocument();
  fireEvent.change(basis, { target: { value: "X" } });
  expect(screen.getByText("CUDA-Q QEC SDK check")).toBeInTheDocument();
});

it("shows the exact parity evidence for a selected stock decoder fault", async () => {
  vi.mocked(rpc).mockImplementation(async method => {
    if (method !== "check_qec_decoder") throw { code: "not_found" };
    return {
      code: "repetition", decoder: "single_error_lut", checks: [[0, 1], [1, 2]],
      cases: [
        { qubit: 0, syndrome: [1, 0], correction: [1, 2], matched: true, time_ns: 100 },
        { qubit: 1, syndrome: [1, 1], correction: [0], matched: false, time_ns: 200 },
        { qubit: 2, syndrome: [0, 1], correction: [2], matched: true, time_ns: 300 },
      ],
    } as never;
  });
  const onInterpreterSettings = vi.fn();
  render(<QecMemoryPanel starter="cat-qubits" onInterpreterSettings={onInterpreterSettings} />);
  fireEvent.click(screen.getByText("CUDA-Q QEC SDK check"));
  fireEvent.click(screen.getByRole("button", { name: "QEC Python settings" }));
  expect(onInterpreterSettings).toHaveBeenCalledOnce();
  fireEvent.click(screen.getByRole("button", { name: "Check stock decoder" }));

  expect(await screen.findByText(/2 \/ 3 syndromes matched/)).toBeInTheDocument();
  expect(rpc).toHaveBeenCalledWith("check_qec_decoder", { code: "cat-qubits", basis: "X" });
  expect(screen.getByRole("button", { name: "Inspect fault q1" })).toHaveAttribute("aria-pressed", "true");
  const table = screen.getByRole("table", { name: "Stock decoder parity comparison" });
  const values = () => within(table).getAllByRole("row").slice(1).map(row =>
    within(row).getAllByRole("cell").map(cell => cell.textContent));
  expect(values()).toEqual([["q0, q1", "1", "1"], ["q1, q2", "1", "0"]]);

  fireEvent.click(screen.getByRole("button", { name: "Inspect fault q2" }));
  expect(screen.getByRole("region", { name: "Fault q2 parity checks" })).toBeInTheDocument();
  expect(values()).toEqual([["q0, q1", "0", "0"], ["q1, q2", "1", "1"]]);
});

it("checks the saved custom code revision and distinguishes logical flips from syndrome matches", async () => {
  vi.mocked(rpc).mockImplementation(async method => {
    if (method === "read_file") return { revision: "saved-memory", text: JSON.stringify({
      version: 1, name: "Custom phase detector", qubits: 2, memory_basis: "X",
      checks: [{ id: "X01", basis: "X", support: [1, 0] }], logical: { X: [0], Z: [0, 1] },
    }) } as never;
    if (method !== "check_qec_decoder") throw { code: "not_found" };
    return {
      code: "Custom phase detector", decoder: "single_error_lut", checks: [[0, 1]], check_ids: ["X01"],
      cases: [
        { qubit: 0, syndrome: [1], correction: [0], matched: true, logical_flip: false, time_ns: 100 },
        { qubit: 1, syndrome: [1], correction: [0], matched: true, logical_flip: true, time_ns: 200 },
      ],
    } as never;
  });
  render(<QecMemoryPanel />);
  await screen.findByRole("option", { name: "Custom phase detector · Workspace" });
  fireEvent.click(screen.getByText("CUDA-Q QEC SDK check"));
  fireEvent.click(screen.getByRole("button", { name: "Check stock decoder" }));
  expect(await screen.findByText(/2 \/ 2 syndromes matched · 1 residual logical flip/)).toBeInTheDocument();
  expect(rpc).toHaveBeenCalledWith("check_qec_decoder", { code: "workspace", basis: "X", revision: "saved-memory" });
  expect(screen.getByRole("button", { name: "Inspect fault q1" })).toHaveAttribute("aria-pressed", "true");
  const table = screen.getByRole("table", { name: "Stock decoder parity comparison" });
  expect(within(table).getByRole("rowheader", { name: "X01" })).toBeInTheDocument();
});
