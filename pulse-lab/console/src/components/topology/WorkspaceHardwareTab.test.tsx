// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, it, vi } from "vitest";
import type { DeviceView } from "../../config/navigation";
import { rpc } from "../../pulse/rpc";
import { exampleComposition, starterCompositionPath } from "./controlComposition";
import WorkspaceHardwareTab from "./WorkspaceHardwareTab";

vi.mock("../../pulse/rpc", () => ({ rpc: vi.fn() }));
const workspace = { name: "Lab", root: "/scratch/lab", environment: {} };
const renderView = (view: DeviceView) =>
  <MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
    <WorkspaceHardwareTab view={view} workspace={workspace} starter="transmons" experiment={null} run={null} recorded={false} />
  </MemoryRouter>;

afterEach(() => {
  vi.unstubAllGlobals();
});

it("shows Quantum before Control System in the overview and preserves a wiring draft when focusing a category", async () => {
  vi.mocked(rpc).mockImplementation(async method => {
    if (method === "list_files") return [{ path: starterCompositionPath }] as never;
    if (method === "read_file") return {
      path: starterCompositionPath, revision: "starter", text: JSON.stringify(exampleComposition()),
    } as never;
    throw new Error(method);
  });
  vi.stubGlobal("ResizeObserver", class {
    observe() {}
    unobserve() {}
    disconnect() {}
  });
  const { rerender } = render(renderView("quantum"));
  expect(screen.getByRole("heading", { name: "Current target profile" })).toBeVisible();
  expect(screen.getByRole("heading", { name: "Device topology" })).toBeVisible();
  expect(screen.queryByRole("heading", { name: "Control electronics" })).not.toBeInTheDocument();
  expect(rpc).not.toHaveBeenCalledWith("list_files");

  rerender(renderView("all"));
  const quantum = screen.getByRole("region", { name: "Quantum" });
  const controls = screen.getByRole("region", { name: "Control System" });
  expect(quantum.compareDocumentPosition(controls) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(within(quantum).getByRole("heading", { name: "Quantum" })).toBeVisible();
  expect(within(controls).getByRole("heading", { name: "Control System" })).toBeVisible();
  const system = within(controls);
  expect(system.getByRole("heading", { name: "Control resources" })).toBeVisible();
  expect(system.getByRole("heading", { name: "Control electronics" })).toBeVisible();
  expect(system.getByRole("heading", { name: "Hardware adapters" })).toBeVisible();
  expect(within(quantum).getByRole("heading", { name: "Device topology" })).toBeVisible();
  const editor = system.getByRole("heading", { name: "Control electronics" });
  const inventory = system.getByRole("heading", { name: "Control resources" });
  expect(editor.compareDocumentPosition(inventory) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(await system.findByRole("button", { name: "Analog lines (3)" })).toBeVisible();
  fireEvent.change(system.getByRole("textbox", { name: "Composition path" }), {
    target: { value: "devices/partner.electronics.json" },
  });
  await waitFor(() => expect(rpc).toHaveBeenCalledWith("list_files"));

  rerender(renderView("quantum"));
  expect(screen.getByRole("region", { name: "Quantum" })).toBeVisible();
  expect(screen.queryByRole("textbox", { name: "Composition path" })).not.toBeInTheDocument();
  rerender(renderView("control-system"));
  expect(screen.queryByRole("heading", { name: "Device topology" })).not.toBeInTheDocument();
  expect(screen.queryByRole("heading", { name: "Control System" })).not.toBeInTheDocument();
  expect(screen.getByRole("textbox", { name: "Composition path" })).toHaveValue("devices/partner.electronics.json");
  expect(vi.mocked(rpc).mock.calls.filter(([method]) => method === "read_file")).toHaveLength(1);
});
