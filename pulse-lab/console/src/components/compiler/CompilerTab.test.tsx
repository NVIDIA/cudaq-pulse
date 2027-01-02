// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { act, fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, it, vi } from "vitest";
import CompilerTab from "./CompilerTab";

vi.mock("../../pulse/monaco", () => ({}));
vi.mock("./SourceEditor", () => ({
  default: ({ value, onEdit }: { value: string; onEdit: (text: string) => void }) =>
    <textarea aria-label="Source" value={value} onChange={event => onEdit(event.target.value)} />,
}));

vi.mock("../../pulse/rpc", () => ({
  rpc: async (method: string, params?: { path: string }) => {
    switch (method) {
      case "workspace": return { root: "project" };
      case "list_files": return ["a.py", "b.py", "c.py"].map(path => ({ path }));
      case "read_file": return { path: params?.path, text: params?.path, revision: "1" };
      default: return [];
    }
  },
}));

afterEach(() => { vi.unstubAllGlobals(); });

async function start() {
  vi.stubGlobal("matchMedia", (query: string) => ({
    matches: query === "(min-width: 64rem)", addEventListener: vi.fn(), removeEventListener: vi.fn(),
  }));
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  const user = userEvent.setup();
  render(<MemoryRouter initialEntries={["/?source=a.py"]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
    <CompilerTab toolchain={{ version: 0, openSettings: vi.fn() }} />
  </MemoryRouter>);
  await screen.findByDisplayValue("a.py");
  const workspace = screen.getByRole("complementary", { name: "Workspace files" });
  const open = (name: string) => fireEvent.click(within(workspace).getByTitle(name));
  const close = async (name: string) => {
    const button = await screen.findByRole("button", { name: `Close ${name}` });
    button.focus();
    await act(async () => { await user.keyboard("{Enter}"); });
    expect(button).not.toBeInTheDocument();
  };
  return { workspace, open, close };
}

it("focuses the next Close button without changing the selected file or losing a draft", async () => {
  const { open, close } = await start();
  open("b.py");
  fireEvent.change(await screen.findByDisplayValue("b.py"), { target: { value: "b.py draft" } });
  open("c.py");
  await screen.findByDisplayValue("c.py");
  const tabs = within(screen.getByRole("group", { name: "Open files" }));
  fireEvent.click(tabs.getByTitle("a.py"));
  await screen.findByDisplayValue("a.py");
  expect(tabs.getByTitle("b.py")).toHaveAccessibleName(/Unsaved changes/);
  await close("b.py");
  expect(tabs.getByRole("button", { name: "Close c.py" })).toHaveFocus();
  expect(tabs.getByTitle("a.py")).toHaveAttribute("aria-pressed", "true");
  open("b.py");
  expect(await screen.findByDisplayValue("b.py draft")).toBeVisible();
});

it("focuses the previous Close button when closing the rightmost file", async () => {
  const { open, close } = await start();
  open("b.py");
  await close("b.py");
  expect(screen.getByRole("button", { name: "Close a.py" })).toHaveFocus();
});

it("focuses Workspace files when closing the last file", async () => {
  const { workspace, close } = await start();
  await close("a.py");
  expect(workspace).toHaveFocus();
});

it("focuses Show workspace files when the sidebar is collapsed", async () => {
  const { close } = await start();
  fireEvent.click(screen.getByRole("button", { name: "Hide workspace files" }));
  await close("a.py");
  expect(screen.getByRole("button", { name: "Show workspace files" })).toHaveFocus();
});
