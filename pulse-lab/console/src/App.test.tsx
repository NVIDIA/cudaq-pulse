// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { render, screen } from "@testing-library/react";
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { usePulseWorkspace, type Workspace, type WorkspaceEntry } from "./pulse/Workspace";
import { rpc } from "./pulse/rpc";

vi.mock("./pulse/rpc", async (importOriginal) => ({
  ...(await importOriginal<typeof import("./pulse/rpc")>()),
  rpc: vi.fn(),
}));

vi.mock("./pulse/Workspace", async (importOriginal) => ({
  ...(await importOriginal<typeof import("./pulse/Workspace")>()),
  usePulseWorkspace: vi.fn(),
}));

vi.mock("./components/compiler/CompilerTab", () => ({
  default: () => <div>Compiler view</div>,
}));

function mockWorkspace(workspace: Workspace, entries: WorkspaceEntry[]) {
  vi.mocked(usePulseWorkspace).mockReturnValue({
    workspace,
    entries,
    loading: false,
    error: "",
    refresh: vi.fn(async () => undefined),
  });
}

describe("App header accessible names", () => {
  beforeAll(() => {
    vi.stubGlobal(
      "ResizeObserver",
      class {
        observe() {}
        unobserve() {}
        disconnect() {}
      }
    );
  });

  afterAll(() => {
    vi.unstubAllGlobals();
  });

  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(rpc).mockResolvedValue([] as never);
  });

  it("matches visible text for the search button and simulated workspace switcher", async () => {
    mockWorkspace({ name: "Transmons", root: "/lab/transmons", environment: {} }, [
      { id: "transmons", name: "Transmons", root: "/lab/transmons", starter: "transmons" },
    ]);

    render(<App />);

    const searchButton = await screen.findByRole("button", { name: "Search workspace ⌘K" });
    expect(searchButton).toHaveAccessibleName("Search workspace ⌘K");
    expect(searchButton).toHaveAttribute("aria-keyshortcuts", "Meta+K Control+K");
    expect(searchButton).toHaveTextContent("Search workspace ⌘K");

    const switcher = screen.getByRole("button", {
      name: "Transmons Simulated. Switch workspace",
    });
    expect(switcher).toHaveAccessibleName("Transmons Simulated. Switch workspace");
    expect(switcher).not.toHaveAttribute("aria-description");
    expect(switcher).toHaveTextContent("Transmons Simulated");
  });

  it("matches visible text for a non-simulated workspace switcher", async () => {
    mockWorkspace({ name: "My Lab", root: "/lab/my-lab", environment: {} }, [
      { id: "my-lab", name: "My Lab", root: "/lab/my-lab" },
    ]);

    render(<App />);

    const switcher = await screen.findByRole("button", {
      name: "My Lab. Switch workspace",
    });
    expect(switcher).toHaveAccessibleName("My Lab. Switch workspace");
    expect(switcher).not.toHaveAttribute("aria-description");
    expect(switcher).toHaveTextContent("My Lab");
  });
});
