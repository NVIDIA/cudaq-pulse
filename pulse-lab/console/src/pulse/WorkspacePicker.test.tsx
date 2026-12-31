// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, it, vi } from "vitest";
import { rpc } from "./rpc";
import WorkspacePicker from "./WorkspacePicker";

vi.mock("./rpc", () => ({ rpc: vi.fn() }));
vi.mock("./runtimeMode", () => ({ browserRuntime: false, labRoot: () => "/" }));
vi.mock("./Workspace", () => ({ workspaceUrl: vi.fn() }));
vi.mock("../components/common/LearnButton", () => ({ default: () => null }));
vi.mock("./browser/BrowserWorkspaceManager", () => ({ default: () => null }));
vi.mock("./LocalWorkspaceImport", () => ({ default: () => null }));
vi.mock("./WorkspaceDownload", () => ({ default: () => null }));
vi.mock("./StarterArt", () => ({ default: () => null }));

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

it("shows a shared launcher error once and retries both requests", async () => {
  const message = "Cannot reach the Pulse Lab service.";
  const refresh = vi.fn();
  vi.mocked(rpc).mockRejectedValueOnce(new Error(message)).mockResolvedValueOnce([]);
  render(<MemoryRouter>
    <p role="alert">{message}</p>
    <WorkspacePicker entries={[]} launcherError={message} onChanged={refresh} />
  </MemoryRouter>);
  const retry = await screen.findByRole("button", { name: "Retry starter catalog" });
  expect(screen.getAllByRole("alert")).toHaveLength(1);
  fireEvent.click(retry);
  expect(refresh).toHaveBeenCalledOnce();
  expect(await screen.findByText("No starter workspaces are available on this host.")).toBeVisible();
  expect(rpc).toHaveBeenCalledTimes(2);
});

it("keeps a distinct starter catalog error visible", async () => {
  vi.mocked(rpc).mockRejectedValueOnce(new Error("Catalog unavailable"));
  render(<MemoryRouter>
    <p role="alert">Workspace registry unavailable</p>
    <WorkspacePicker entries={[]} launcherError="Workspace registry unavailable" />
  </MemoryRouter>);
  expect(await screen.findByText("Catalog unavailable")).toBeVisible();
  expect(screen.getAllByRole("alert")).toHaveLength(2);
});

it("retries only the catalog for a distinct error", async () => {
  const refresh = vi.fn();
  vi.mocked(rpc).mockRejectedValueOnce(new Error("Catalog unavailable")).mockResolvedValueOnce([]);
  render(<MemoryRouter>
    <WorkspacePicker entries={[]} launcherError="Registry unavailable" onChanged={refresh} />
  </MemoryRouter>);
  fireEvent.click(await screen.findByRole("button", { name: "Retry starter catalog" }));
  expect(await screen.findByText("No starter workspaces are available on this host.")).toBeVisible();
  expect(refresh).not.toHaveBeenCalled();
});

it("reveals the catalog error if the launcher error clears", async () => {
  const message = "Cannot reach the Pulse Lab service.";
  vi.mocked(rpc).mockRejectedValueOnce(new Error(message));
  const { rerender } = render(<MemoryRouter>
    <WorkspacePicker entries={[]} launcherError={message} />
  </MemoryRouter>);
  await screen.findByRole("button", { name: "Retry starter catalog" });
  expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  rerender(<MemoryRouter><WorkspacePicker entries={[]} /></MemoryRouter>);
  expect(screen.getByRole("alert")).toHaveTextContent(message);
});
