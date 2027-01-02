// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { rpc } from "../rpc";
import { workspaceUrl, type WorkspaceEntry } from "../Workspace";
import BrowserWorkspaceManager from "./BrowserWorkspaceManager";

vi.mock("../rpc", () => ({ rpc: vi.fn() }));
vi.mock("../Workspace", () => ({
  workspaceUrl: vi.fn(),
  workspaceRecordingUrl: vi.fn(),
}));

const entries: WorkspaceEntry[] = [
  { id: "a", name: "Alpha", root: "/workspaces/a" },
  { id: "b", name: "Alpha", root: "/workspaces/b" },
  { id: "c", name: "Beta", root: "/workspaces/c" },
  { id: "sample", name: "Built-in sample", root: "/starters/sample", starter: "sample" },
];

function savedPanel() {
  const heading = screen.getByRole("heading", { name: "Saved in this browser" });
  const panel = heading.closest("section");
  if (!panel) throw new Error("Saved workspaces panel not found.");
  return within(panel);
}

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

beforeEach(() => {
  vi.mocked(workspaceUrl).mockImplementation((project) => `/open/${project.id}`);
});

describe("BrowserWorkspaceManager saved workspace filter", () => {
  it("filters by case-insensitive name, keeps both matching targets, and clears locally", () => {
    render(<BrowserWorkspaceManager entries={entries} disabled={false} />);
    const saved = savedPanel();

    expect(saved.getAllByRole("link", { name: "Alpha" })).toHaveLength(2);
    expect(saved.getByRole("link", { name: "Beta" })).toBeVisible();
    expect(saved.queryByText("Built-in sample")).not.toBeInTheDocument();

    const filter = saved.getByLabelText("Filter saved workspaces");
    fireEvent.change(filter, { target: { value: "ALP" } });

    expect(
      saved.getAllByRole("link", { name: "Alpha" }).map((link) => link.getAttribute("href"))
    ).toEqual(["/open/a", "/open/b"]);
    expect(saved.queryByRole("link", { name: "Beta" })).not.toBeInTheDocument();

    fireEvent.change(filter, { target: { value: "zzz" } });
    expect(saved.queryByRole("link", { name: "Alpha" })).not.toBeInTheDocument();
    expect(saved.getByRole("status")).toHaveTextContent('No saved workspaces match "zzz".');

    fireEvent.click(saved.getByRole("button", { name: "Clear" }));
    expect(filter).toHaveValue("");
    expect(saved.getAllByRole("link", { name: "Alpha" })).toHaveLength(2);
    expect(saved.getByRole("link", { name: "Beta" })).toBeVisible();
    expect(rpc).not.toHaveBeenCalled();
  });

  it("directs opening, renaming, and deleting to the distinct ID of each filtered row", async () => {
    vi.mocked(rpc).mockResolvedValue(undefined);
    const onChanged = vi.fn();
    render(<BrowserWorkspaceManager entries={entries} disabled={false} onChanged={onChanged} />);
    const saved = savedPanel();

    fireEvent.change(saved.getByLabelText("Filter saved workspaces"), { target: { value: "alp" } });
    expect(rpc).not.toHaveBeenCalled();

    const rows = saved.getAllByRole("listitem");
    expect(rows).toHaveLength(2);
    const rowFor = (id: string) => {
      const row = rows.find(
        (candidate) =>
          within(candidate).getByRole("link", { name: "Alpha" }).getAttribute("href") ===
          `/open/${id}`
      );
      if (!row) throw new Error(`Filtered row ${id} not found.`);
      return row;
    };
    const rowA = rowFor("a");
    const rowB = rowFor("b");

    fireEvent.click(within(rowA).getByRole("button", { name: "Rename Alpha" }));
    fireEvent.change(within(rowA).getByLabelText("New project name"), {
      target: { value: "Alpha first" },
    });
    fireEvent.click(within(rowA).getByRole("button", { name: "Save name" }));
    await waitFor(() =>
      expect(rpc).toHaveBeenCalledWith("rename_browser_workspace", { id: "a", name: "Alpha first" })
    );

    fireEvent.click(within(rowB).getByRole("button", { name: "Rename Alpha" }));
    fireEvent.change(within(rowB).getByLabelText("New project name"), {
      target: { value: "Alpha second" },
    });
    fireEvent.click(within(rowB).getByRole("button", { name: "Save name" }));
    await waitFor(() =>
      expect(rpc).toHaveBeenCalledWith("rename_browser_workspace", {
        id: "b",
        name: "Alpha second",
      })
    );

    fireEvent.click(within(rowA).getByRole("button", { name: "Delete Alpha" }));
    fireEvent.click(within(rowA).getByRole("button", { name: "Confirm delete" }));
    await waitFor(() => expect(rpc).toHaveBeenCalledWith("delete_browser_workspace", { id: "a" }));
    await waitFor(() => expect(onChanged).toHaveBeenCalledTimes(3));
  });

  it("keeps the genuinely empty state when only the built-in sample is present", () => {
    render(<BrowserWorkspaceManager entries={[entries[3]]} disabled={false} />);
    const saved = savedPanel();

    expect(saved.getByText("No saved workspaces yet.")).toBeVisible();
    expect(saved.queryByLabelText("Filter saved workspaces")).not.toBeInTheDocument();
    expect(saved.queryByText(/No saved workspaces match/)).not.toBeInTheDocument();
  });
});
