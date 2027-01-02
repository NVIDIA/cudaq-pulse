// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { rpc } from "../rpc";
import { useCompilerStore } from "../../stores/compilerStore";
import ShareExperiment from "./ShareExperiment";

vi.mock("../rpc", () => ({ rpc: vi.fn() }));

const dialog = HTMLDialogElement.prototype;
const originalShow = dialog.showModal;

beforeEach(() => {
  dialog.showModal = function () { this.open = true; };
  vi.stubGlobal("URL", Object.assign(class extends URL {}, { createObjectURL: () => "blob:bundle", revokeObjectURL: vi.fn() }));
  vi.mocked(rpc).mockResolvedValue({ format: "cudaq-pulse.lab.experiment/1", source: "module {}", recipe: { name: "Rabi" } });
  useCompilerStore.getState().setOutputView({ artifact: "scheduled_mlir", event: 3 });
});

afterEach(() => {
  dialog.showModal = originalShow;
  vi.unstubAllGlobals();
  useCompilerStore.getState().setOutputView({});
});

async function shareFrom(route: string) {
  render(<MemoryRouter initialEntries={[route]}><ShareExperiment path="experiments/rabi.lab.json" /></MemoryRouter>);
  fireEvent.click(screen.getByRole("button", { name: "Share" }));
  const link = await screen.findByRole("textbox", { name: "Link" });
  return new URL((link as HTMLInputElement).value).hash;
}

it("links from the Compiler to the Compiler with the same output and selected instruction", async () => {
  const hash = await shareFrom("/");
  expect(hash).toMatch(/^#\/\?share=[A-Za-z0-9_-]+&artifact=scheduled_mlir&event=3$/);
  expect(screen.getByText(/opens in the Compiler, compiles, and shows the same output with instruction 4 selected/)).toBeVisible();
});

it("keeps links made in Run opening in Run", async () => {
  expect(await shareFrom("/run")).toMatch(/^#\/run\?share=[A-Za-z0-9_-]+$/);
});
