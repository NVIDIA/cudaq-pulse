// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { afterAll, beforeAll, beforeEach, expect, it, vi } from "vitest";
import { history } from "../../design/history";
import { rpc } from "../../pulse/rpc";
import ControlComposer from "./ControlComposer";
import { partKinds } from "./controlComposition";

vi.mock("../../pulse/rpc", () => ({ rpc: vi.fn() }));

const workspace = { name: "Lab", root: "/lab", environment: {} };

beforeEach(() => {
  history.clear();
  vi.mocked(rpc).mockReset();
  vi.mocked(rpc).mockImplementation(async method => {
    if (method === "list_files") return [] as never;
    throw new Error(method);
  });
});
beforeAll(() => {
  vi.stubGlobal("ResizeObserver", class {
    observe() {}
    unobserve() {}
    disconnect() {}
  });
});
afterAll(() => { vi.unstubAllGlobals(); });

const partIds = () => within(screen.getByRole("list", { name: "Parts" })).queryAllByRole("button").map(item => item.textContent);

it("offers every part kind and records palette additions and field edits as undoable steps", () => {
  render(<ControlComposer workspace={workspace} experiment={null} />);
  for (const kind of partKinds) expect(screen.getByRole("button", { name: `${kind}, add part` })).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "DAC, add part" }));
  expect(history.snapshot().undoLabel).toBe("add DAC dac");
  const rate = screen.getByRole("spinbutton", { name: "Sample rate (GHz)" });
  fireEvent.change(screen.getByRole("spinbutton", { name: "Sample grid" }), { target: { value: "4" } });
  fireEvent.change(screen.getByRole("spinbutton", { name: "Minimum samples" }), { target: { value: "8" } });
  expect(screen.getByText("2 ns")).toBeInTheDocument();
  expect(screen.getByText("4 ns")).toBeInTheDocument();
  fireEvent.change(rate, { target: { value: "2.4" } });
  fireEvent.change(rate, { target: { value: "2.5" } });
  expect(history.snapshot().undoLabel).toBe("edit Sample rate (GHz)");
  const size = history.snapshot().size;
  act(() => { history.undo(); });
  expect(history.snapshot().size).toBe(size - 1);
  expect(screen.getByRole("spinbutton", { name: "Sample rate (GHz)" })).toHaveValue(2);
});

it("removes the selected part with Delete inside the canvas and clears history when the document is replaced", () => {
  render(<ControlComposer workspace={workspace} experiment={null} />);
  fireEvent.click(screen.getByRole("button", { name: "Load single-qudit feedback example" }));
  fireEvent.click(screen.getByRole("button", { name: "sequencer Sequencer" }));
  fireEvent.keyDown(screen.getByRole("region", { name: "Wiring canvas" }), { key: "Delete" });
  expect(partIds()).not.toContain("sequencerSequencer");
  expect(history.snapshot().undoLabel).toBe("remove sequencer");
  act(() => { history.undo(); });
  expect(partIds()).toContain("sequencerSequencer");
  fireEvent.click(screen.getByRole("button", { name: "Cable, add part" }));
  expect(history.snapshot().canUndo).toBe(true);
  fireEvent.click(screen.getByRole("button", { name: "New blank composition" }));
  expect(history.snapshot().canUndo).toBe(true);
  const prompt = screen.getByRole("alertdialog", { name: "Discard unsaved draft?" });
  fireEvent.click(within(prompt).getByRole("button", { name: "Discard draft" }));
  expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
  expect(history.snapshot().canUndo).toBe(false);
  expect(partIds()).toEqual([]);
});

it("lets narrow screens opt into panning the diagram", () => {
  const width = window.innerWidth;
  vi.stubGlobal("innerWidth", 390);
  try {
    render(<ControlComposer workspace={workspace} experiment={null} />);
    const canvas = screen.getByRole("region", { name: "Wiring canvas" });
    const pan = screen.getByRole("button", { name: "Pan wiring" });
    expect(pan).toHaveAttribute("aria-pressed", "false");
    expect(canvas).toHaveClass("control-wiring__canvas--scroll");
    fireEvent.click(pan);
    expect(pan).toHaveAttribute("aria-pressed", "true");
    expect(canvas).toHaveClass("control-wiring__canvas--pan");
    fireEvent.click(pan);
    expect(canvas).toHaveClass("control-wiring__canvas--scroll");
  } finally {
    vi.stubGlobal("innerWidth", width);
  }
});
