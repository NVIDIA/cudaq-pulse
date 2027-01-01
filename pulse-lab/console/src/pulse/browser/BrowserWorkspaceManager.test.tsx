// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { rpc } from "../rpc";
import type { WorkspaceEntry } from "../Workspace";
import BrowserWorkspaceManager from "./BrowserWorkspaceManager";

vi.mock("../rpc", () => ({ rpc: vi.fn() }));

const localWorkspaces: WorkspaceEntry[] = [
  { id: "a", name: "Alpha", root: "/workspaces/a" },
  { id: "b", name: "Alpha", root: "/workspaces/b" },
  { id: "c", name: "Beta", root: "/workspaces/c" },
  { id: "sample", name: "Built-in sample", root: "/starters/sample", starter: "sample" },
];

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

describe("BrowserWorkspaceManager saved workspace filter", () => {
  it("filters local workspace names case-insensitively and keeps each row's identity", () => {
    render(<BrowserWorkspaceManager entries={localWorkspaces} disabled={false} />);

    const filter = screen.getByRole("searchbox", { name: "Filter saved workspaces" });
    expect(
      screen.getAllByRole("link", { name: "Alpha" }).map((link) => link.getAttribute("href"))
    ).toEqual(["/?workspace=a#/", "/?workspace=b#/"]);
    expect(screen.getByRole("link", { name: "Beta" })).toHaveAttribute("href", "/?workspace=c#/");
    expect(screen.queryByText("Built-in sample")).not.toBeInTheDocument();

    fireEvent.change(filter, { target: { value: "ALP" } });

    expect(
      screen.getAllByRole("link", { name: "Alpha" }).map((link) => link.getAttribute("href"))
    ).toEqual(["/?workspace=a#/", "/?workspace=b#/"]);
    expect(screen.queryByRole("link", { name: "Beta" })).not.toBeInTheDocument();
    expect(screen.queryByText("Built-in sample")).not.toBeInTheDocument();
    expect(rpc).not.toHaveBeenCalled();
  });

  it("shows a no-match state and restores the full saved list with Clear", () => {
    render(<BrowserWorkspaceManager entries={localWorkspaces} disabled={false} />);

    const filter = screen.getByRole("searchbox", { name: "Filter saved workspaces" });
    fireEvent.change(filter, { target: { value: "zzz" } });

    expect(screen.getByRole("status")).toHaveTextContent('No saved workspaces match "zzz".');
    expect(screen.queryByRole("link", { name: "Alpha" })).not.toBeInTheDocument();
    expect(screen.queryByText("No saved workspaces yet.")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Clear" }));

    expect(filter).toHaveValue("");
    expect(screen.getAllByRole("link")).toHaveLength(3);
    expect(screen.getAllByRole("link", { name: "Alpha" })).toHaveLength(2);
    expect(screen.getByRole("link", { name: "Beta" })).toBeVisible();
    expect(screen.queryByText("Built-in sample")).not.toBeInTheDocument();
  });

  it("keeps the genuinely empty state when there are no local workspaces", () => {
    render(<BrowserWorkspaceManager entries={[localWorkspaces[3]]} disabled={false} />);

    expect(screen.getByText("No saved workspaces yet.")).toBeVisible();
    expect(
      screen.queryByRole("searchbox", { name: "Filter saved workspaces" })
    ).not.toBeInTheDocument();
    expect(screen.queryByText("Built-in sample")).not.toBeInTheDocument();
    expect(rpc).not.toHaveBeenCalled();
  });

  it("targets the matching IDs when renaming and deleting rows with duplicate names", async () => {
    const onChanged = vi.fn();
    vi.mocked(rpc).mockResolvedValue(undefined as never);
    render(
      <BrowserWorkspaceManager entries={localWorkspaces} disabled={false} onChanged={onChanged} />
    );

    fireEvent.change(screen.getByRole("searchbox", { name: "Filter saved workspaces" }), {
      target: { value: "ALP" },
    });
    const alphaRows = screen
      .getAllByRole("link", { name: "Alpha" })
      .map((link) => link.closest("li")!);
    fireEvent.click(within(alphaRows[0]).getByRole("button", { name: "Rename Alpha" }));
    const renameInput = within(alphaRows[0]).getByRole("textbox", { name: "New project name" });
    fireEvent.change(renameInput, { target: { value: "Alpha renamed" } });
    fireEvent.click(within(alphaRows[0]).getByRole("button", { name: "Save name" }));

    await waitFor(() => {
      expect(rpc).toHaveBeenCalledWith("rename_browser_workspace", {
        id: "a",
        name: "Alpha renamed",
      });
    });
    expect(onChanged).toHaveBeenCalledOnce();

    vi.mocked(rpc).mockClear();
    fireEvent.click(within(alphaRows[1]).getByRole("button", { name: "Delete Alpha" }));
    fireEvent.click(within(alphaRows[1]).getByRole("button", { name: "Confirm delete" }));

    await waitFor(() => {
      expect(rpc).toHaveBeenCalledWith("delete_browser_workspace", { id: "b" });
    });
    expect(onChanged).toHaveBeenCalledTimes(2);
  });
});
