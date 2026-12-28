// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, it, vi } from "vitest";
import type { DeviceCategory } from "../../config/navigation";
import { rpc } from "../../pulse/rpc";
import WorkspaceHardwareTab from "./WorkspaceHardwareTab";

vi.mock("../../pulse/rpc", () => ({ rpc: vi.fn() }));
const workspace = { name: "Lab", root: "/scratch/lab", environment: {} };
const view = (category: DeviceCategory) =>
  <MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
    <WorkspaceHardwareTab category={category} workspace={workspace} experiment={null} run={null} recorded={false} />
  </MemoryRouter>;

afterEach(() => {
  vi.unstubAllGlobals();
});

it("splits device data from controls and preserves an unsaved wiring draft when switching categories", async () => {
  vi.mocked(rpc).mockResolvedValue([]);
  vi.stubGlobal("ResizeObserver", class {
    observe() {}
    unobserve() {}
    disconnect() {}
  });
  const { rerender } = render(view("quantum"));
  const quantum = within(screen.getByRole("region", { name: "Quantum" }));
  expect(quantum.getByRole("heading", { name: "Current target profile" })).toBeVisible();
  expect(quantum.getByRole("heading", { name: "Device topology" })).toBeVisible();
  expect(screen.queryByRole("heading", { name: "Control electronics" })).not.toBeInTheDocument();
  expect(rpc).not.toHaveBeenCalledWith("list_files");

  rerender(view("control-system"));
  const system = within(screen.getByRole("region", { name: "Control System" }));
  expect(system.getByRole("heading", { name: "Control resources" })).toBeVisible();
  expect(system.getByRole("heading", { name: "Control electronics" })).toBeVisible();
  expect(system.getByRole("heading", { name: "Hardware adapters" })).toBeVisible();
  expect(screen.queryByRole("heading", { name: "Device topology" })).not.toBeInTheDocument();
  fireEvent.change(system.getByRole("textbox", { name: "Composition path" }), {
    target: { value: "devices/partner.electronics.json" },
  });
  await waitFor(() => expect(rpc).toHaveBeenCalledWith("list_files"));

  rerender(view("quantum"));
  expect(screen.getByRole("region", { name: "Quantum" })).toBeVisible();
  expect(screen.queryByRole("textbox", { name: "Composition path" })).not.toBeInTheDocument();
  rerender(view("control-system"));
  expect(screen.getByRole("textbox", { name: "Composition path" })).toHaveValue("devices/partner.electronics.json");
  expect(rpc).toHaveBeenCalledTimes(1);
});
