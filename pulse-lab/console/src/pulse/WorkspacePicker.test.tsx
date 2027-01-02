// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { rpc } from "./rpc";
import WorkspacePicker from "./WorkspacePicker";
import type { WorkspaceEntry } from "./Workspace";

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

const routerFuture = { v7_startTransition: true, v7_relativeSplatPath: true };

const starters = [
  {
    id: "transmons",
    name: "Transmons",
    description: "Superconducting transmon sample.",
    experiment: "Rabi oscillation",
    simulated: true,
    opened: false,
  },
  {
    id: "neutral-atoms",
    name: "Neutral Atoms",
    description: "Neutral atom array sample.",
    experiment: "Rydberg block",
    simulated: true,
    opened: true,
  },
];

function renderPicker() {
  return render(
    <MemoryRouter future={routerFuture}>
      <WorkspacePicker entries={[]} />
    </MemoryRouter>
  );
}

describe("WorkspacePicker starter card accessible names", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("includes visible action text and sample name for Open and Resume buttons", async () => {
    vi.mocked(rpc).mockImplementation(async (method) => {
      if (method === "list_starters") return starters as never;
      return [] as never;
    });

    renderPicker();

    const section = screen.getByRole("region", { name: "Simulated workspaces" });
    await within(section).findByRole("heading", { name: "Transmons" });

    const openButton = within(section).getByRole("button", { name: /Open workspace/ });
    expect(openButton).toHaveTextContent("Open workspace");
    expect(openButton).toHaveAccessibleName("Open workspace: Transmons");

    const resumeButton = within(section).getByRole("button", { name: /Resume workspace/ });
    expect(resumeButton).toHaveTextContent("Resume workspace");
    expect(resumeButton).toHaveAccessibleName("Resume workspace: Neutral Atoms");
  });

  it("keeps the Opening state accessible name aligned with its visible label", async () => {
    let finishOpen: ((entry: WorkspaceEntry) => void) | undefined;
    vi.mocked(rpc).mockImplementation(async (method) => {
      if (method === "list_starters") return [starters[0]] as never;
      if (method === "open_starter") {
        return await new Promise<WorkspaceEntry>((resolve) => {
          finishOpen = resolve;
        });
      }
      return [] as never;
    });

    const { unmount } = renderPicker();

    const section = screen.getByRole("region", { name: "Simulated workspaces" });
    await within(section).findByRole("heading", { name: "Transmons" });

    const openButton = within(section).getByRole("button", { name: /Open workspace/ });
    fireEvent.click(openButton);

    const openingButton = await within(section).findByRole("button", { name: /Opening…/ });
    expect(openingButton).toHaveTextContent("Opening…");
    expect(openingButton).toHaveAccessibleName("Opening…: Transmons");

    // Unmount before resolving so WorkspacePicker skips window.location.assign.
    unmount();
    finishOpen?.({
      id: "transmons",
      name: "Transmons",
      root: "/tmp/transmons",
      starter: "transmons",
    });
  });
});
