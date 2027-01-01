// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it, vi } from "vitest";
import { history } from "../../design/history";
import { rpc } from "../../pulse/rpc";
import ControlComposer from "./ControlComposer";
import { ControlDraftProvider } from "./ControlDraft";
import { exampleComposition } from "./controlComposition";

vi.mock("../../pulse/rpc", () => ({ rpc: vi.fn() }));

const workspace = { name: "Lab", root: "/lab", environment: {} };
const saved = "devices/custom.electronics.json";

beforeEach(() => {
  history.clear();
  vi.mocked(rpc).mockReset();
  vi.mocked(rpc).mockImplementation(async method => {
    if (method === "list_files") return [{ path: saved }] as never;
    if (method === "read_file") return { path: saved, revision: "r1", text: JSON.stringify(exampleComposition()) } as never;
    if (method === "preview_control_composition") return {
      graph: "wiring graph", explanation: "Derived 28 ns of feedback",
      control_system: { controllers: [{}, {}], reference_clock_ghz: 0.01 },
      device: { carriers: [0], name: "device", clock_ghz: 2 },
    } as never;
    throw new Error(method);
  });
});
afterEach(() => { vi.restoreAllMocks(); });
beforeAll(() => {
  vi.stubGlobal("ResizeObserver", class {
    observe() {}
    unobserve() {}
    disconnect() {}
  });
});
afterAll(() => { vi.unstubAllGlobals(); });

const partIds = () => within(screen.getByRole("list", { name: "Parts" })).queryAllByRole("button")
  .map(item => item.querySelector(".font-mono")?.textContent);

function dirtyDraft() {
  fireEvent.click(screen.getByRole("button", { name: "Cable, add part" }));
  expect(partIds()).toEqual(["cable"]);
}

it("asks inline before discarding a draft and keeps it when the user keeps editing", () => {
  const confirm = vi.spyOn(window, "confirm");
  render(<ControlComposer workspace={workspace} experiment={null} />);
  dirtyDraft();
  const trigger = screen.getByRole("button", { name: "New blank composition" });
  trigger.focus();
  fireEvent.click(trigger);
  const prompt = screen.getByRole("alertdialog", { name: "Discard unsaved draft?" });
  expect(prompt).toHaveAccessibleDescription("Start a blank composition? Unsaved changes to this draft will be lost.");
  expect(within(prompt).getByRole("button", { name: "Keep editing" })).toHaveFocus();
  fireEvent.click(within(prompt).getByRole("button", { name: "Keep editing" }));
  expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
  expect(trigger).toHaveFocus();
  expect(partIds()).toEqual(["cable"]);

  fireEvent.click(screen.getByRole("button", { name: "Load single-qudit feedback example" }));
  fireEvent.keyDown(screen.getByRole("alertdialog"), { key: "Escape" });
  expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
  expect(partIds()).toEqual(["cable"]);

  fireEvent.click(screen.getByRole("button", { name: "Load single-qudit feedback example" }));
  fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Discard draft" }));
  expect(partIds()).toContain("sequencer");
  expect(partIds()).not.toContain("cable-2");
  expect(confirm).not.toHaveBeenCalled();
});

it("skips the prompt for a clean draft and guards opening and importing over a dirty one", async () => {
  render(<ControlComposer workspace={workspace} experiment={null} />);
  fireEvent.click(screen.getByRole("button", { name: "Load single-qudit feedback example" }));
  expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
  expect(partIds()).toContain("sequencer");
  fireEvent.click(screen.getByRole("button", { name: "Cable, add part" }));

  const file = screen.getByLabelText("Saved composition");
  await within(file).findByRole("option", { name: saved });
  fireEvent.change(file, { target: { value: saved } });
  fireEvent.click(screen.getByRole("button", { name: "Open composition" }));
  const prompt = screen.getByRole("alertdialog");
  expect(prompt).toHaveAccessibleDescription(`Open ${saved}? Unsaved changes to this draft will be lost.`);
  expect(rpc).not.toHaveBeenCalledWith("read_file", expect.anything());
  fireEvent.click(within(prompt).getByRole("button", { name: "Discard draft" }));
  await screen.findByText(`Opened ${saved}.`);
  expect(rpc).toHaveBeenCalledWith("read_file", { path: saved });

  fireEvent.click(screen.getByRole("button", { name: "Cable, add part" }));
  const upload = new File([JSON.stringify(exampleComposition())], "rig.electronics.json", { type: "application/json" });
  fireEvent.change(screen.getByLabelText("Import electronics file"), { target: { files: [upload] } });
  expect(screen.getByRole("alertdialog")).toHaveAccessibleDescription("Import rig.electronics.json? Unsaved changes to this draft will be lost.");
  fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Keep editing" }));
  expect(screen.queryByText("Imported as a draft.")).not.toBeInTheDocument();
  expect(partIds()).toContain("cable-2");
});

it("switches untouched wiring presets immediately, including after returning to Device", async () => {
  function view(open: boolean) {
    return <ControlDraftProvider>{open && <ControlComposer workspace={workspace} experiment={null} />}</ControlDraftProvider>;
  }
  const { rerender } = render(view(true));
  await screen.findByRole("option", { name: saved });
  fireEvent.click(screen.getByRole("button", { name: "Load single-qudit feedback example" }));
  fireEvent.click(screen.getByRole("button", { name: "Load shared readout example" }));
  expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
  expect(partIds()).toContain("return-cable");
  expect(screen.getByRole("button", { name: "Save composition" })).toBeEnabled();

  rerender(view(false));
  rerender(view(true));
  await screen.findByRole("option", { name: saved });
  fireEvent.click(screen.getByRole("button", { name: "Load single-qudit feedback example" }));
  expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
  expect(partIds()).not.toContain("return-cable");
});

it("guards edits to a preset's wiring and path before switching, even when a wiring edit was undone", async () => {
  render(<ControlComposer workspace={workspace} experiment={null} />);
  await screen.findByRole("option", { name: saved });
  fireEvent.click(screen.getByRole("button", { name: "Load single-qudit feedback example" }));
  fireEvent.click(screen.getByRole("button", { name: "Cable, add part" }));
  const shared = screen.getByRole("button", { name: "Load shared readout example" });
  fireEvent.click(shared);
  fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Keep editing" }));
  expect(partIds()).toContain("cable-2");

  act(() => { expect(history.undo()).toBe(true); });
  const path = screen.getByLabelText("Composition path");
  const presetPath = "devices/one-carrier-feedback.electronics.json";
  const customPath = "devices/my-feedback.electronics.json";
  fireEvent.change(path, { target: { value: customPath } });
  fireEvent.click(shared);
  fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Keep editing" }));
  expect(path).toHaveValue(customPath);
  expect(partIds()).not.toContain("cable-2");

  fireEvent.change(path, { target: { value: presetPath } });
  fireEvent.click(shared);
  expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
  expect(partIds()).toContain("return-cable");
});

it("gives a reloaded preset an unused filename so an existing saved copy is safe", async () => {
  const path = "devices/one-carrier-feedback.electronics.json";
  const second = "devices/one-carrier-feedback-2.electronics.json";
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    if (method === "list_files") return [path, second].map(path => ({ path })) as never;
    if (method === "create_file") return { ...params, revision: "created" } as never;
    throw new Error(method);
  });
  render(<ControlComposer workspace={workspace} experiment={null} />);
  await screen.findByRole("option", { name: path });
  fireEvent.click(screen.getByRole("button", { name: "Load single-qudit feedback example" }));
  const next = "devices/one-carrier-feedback-3.electronics.json";
  expect(screen.getByLabelText("Composition path")).toHaveValue(next);
  fireEvent.click(screen.getByRole("button", { name: "Save composition" }));
  await screen.findByText(`Saved ${next}.`);
  expect(rpc).toHaveBeenCalledWith("create_file", expect.objectContaining({ path: next }));
  expect(rpc).not.toHaveBeenCalledWith("write_file", expect.anything());
});

it("does not replace the current draft when a read from a closed Device view finishes", async () => {
  let finishRead!: () => void;
  vi.mocked(rpc).mockImplementation(async method => {
    if (method === "list_files") return [{ path: saved }] as never;
    if (method === "read_file") return new Promise(resolve => {
      finishRead = () => resolve({ path: saved, revision: "r1", text: JSON.stringify(exampleComposition()) } as never);
    });
    throw new Error(method);
  });
  function view(open: boolean) {
    return <ControlDraftProvider>{open && <ControlComposer workspace={workspace} experiment={null} />}</ControlDraftProvider>;
  }
  const { rerender } = render(view(true));
  await screen.findByRole("option", { name: saved });
  fireEvent.change(screen.getByLabelText("Saved composition"), { target: { value: saved } });
  fireEvent.click(screen.getByRole("button", { name: "Open composition" }));
  expect(screen.getByText("Opening composition…")).toBeVisible();

  rerender(view(false));
  rerender(view(true));
  await screen.findByRole("option", { name: saved });
  fireEvent.click(screen.getByRole("button", { name: "Load shared readout example" }));
  await act(async () => { finishRead(); });
  expect(screen.getByLabelText("Composition path")).toHaveValue("devices/shared-readout.electronics.json");
  expect(partIds()).toContain("return-cable");
});

it("summarizes the derived system above the timing derivation", async () => {
  render(<ControlComposer workspace={workspace} experiment={null} />);
  fireEvent.click(screen.getByRole("button", { name: "Load single-qudit feedback example" }));
  fireEvent.click(screen.getByRole("button", { name: "Measured delays (0)" }));
  fireEvent.click(screen.getByRole("button", { name: "Add measured delay" }));
  fireEvent.change(screen.getByLabelText("Measured time (ns)"), { target: { value: "28" } });
  fireEvent.click(screen.getByRole("button", { name: "Derive control system" }));
  const timing = await screen.findByLabelText("Timing derivation");
  const summary = screen.getByLabelText("Derived system summary");
  expect(summary.compareDocumentPosition(timing) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  const card = (label: string) => within(summary).getByText(label).nextElementSibling;
  expect(card("Controllers")).toHaveTextContent("2");
  expect(card("Analog lines")).toHaveTextContent("31 drive · 1 probe · 1 return");
  expect(card("Reference clock")).toHaveTextContent("0.01 GHzDevice clock 2 GHz");
  expect(card("Sample rate / grid")).toHaveTextContent("2 GS/s · grid 2Grid step 1 ns");
  expect(card("Measured delays")).toHaveTextContent("28 ns1 of 1 recorded");
  expect(screen.getByLabelText("Wiring graph")).toHaveTextContent("wiring graph");
});

it("removes a cable from each signal path before deriving and restores the paths with undo", async () => {
  render(<ControlComposer workspace={workspace} experiment={null} />);
  await screen.findByRole("option", { name: saved });
  fireEvent.click(screen.getByRole("button", { name: "Load single-qudit feedback example" }));
  const parts = screen.getByRole("list", { name: "Parts" });
  fireEvent.click(within(parts).getByRole("button", { name: /^cable / }));
  fireEvent.click(within(screen.getByRole("group", { name: "Part cable" })).getByRole("button", { name: "Remove part" }));
  fireEvent.click(screen.getByRole("button", { name: "Derive control system" }));
  await screen.findByLabelText("Derived system summary");
  const example = exampleComposition();
  const expected = {
    ...example,
    parts: example.parts.filter(part => part.id !== "cable"),
    lines: example.lines.map(line => ({ ...line, stages: [] })),
  };
  expect(rpc).toHaveBeenCalledWith("preview_control_composition", { document: expected });

  act(() => { expect(history.undo()).toBe(true); });
  expect(partIds()).toContain("cable");
  fireEvent.click(screen.getByRole("button", { name: "Derive control system" }));
  await waitFor(() => expect(rpc).toHaveBeenLastCalledWith("preview_control_composition", { document: example }));
});

it("keeps feedback-wire measurements consistent through removal and undo", async () => {
  render(<ControlComposer workspace={workspace} experiment={null} />);
  await screen.findByRole("option", { name: saved });
  fireEvent.click(screen.getByRole("button", { name: "Load single-qudit feedback example" }));
  fireEvent.click(screen.getByRole("button", { name: "Measured delays (0)" }));
  fireEvent.click(screen.getByRole("button", { name: "Add measured delay" }));
  fireEvent.change(screen.getByLabelText("Measured time (ns)"), { target: { value: "28" } });
  fireEvent.click(screen.getByRole("button", { name: "Feedback wires (1)" }));
  fireEvent.click(screen.getByRole("button", { name: "Remove wire" }));
  expect(screen.getByRole("button", { name: "Measured delays (0)" })).toBeInTheDocument();

  act(() => { expect(history.undo()).toBe(true); });
  fireEvent.click(screen.getByRole("button", { name: "Measured delays (1)" }));
  expect(screen.getByLabelText("Feedback wire")).toHaveValue("feedback");
  expect(screen.getByLabelText("Measured time (ns)")).toHaveValue(28);
});

it("badges DAC settings, part delays, and measured delays", () => {
  render(<ControlComposer workspace={workspace} experiment={null} />);
  fireEvent.click(screen.getByRole("button", { name: "Load single-qudit feedback example" }));
  const parts = screen.getByRole("list", { name: "Parts" });
  expect(within(parts).getByRole("button", { name: /^drive-dac/ })).toHaveTextContent("2 GS/s · grid 2");
  expect(within(parts).getByRole("button", { name: /^adc/ })).toHaveTextContent("pipeline 8 ns");
  fireEvent.click(within(parts).getByRole("button", { name: /^drive-dac/ }));
  expect(within(screen.getByRole("group", { name: "Part drive-dac" })).getByText("2 GS/s · grid 2")).toBeInTheDocument();

  fireEvent.click(screen.getByRole("button", { name: "Measured delays (0)" }));
  fireEvent.click(screen.getByRole("button", { name: "Add measured delay" }));
  fireEvent.change(screen.getByLabelText("Measured time (ns)"), { target: { value: "28" } });
  fireEvent.click(screen.getByRole("button", { name: "Add measured delay" }));
  const second = screen.getByRole("group", { name: "Measured delay 2" });
  fireEvent.change(within(second).getByLabelText("Measurement kind"), { target: { value: "round_trip" } });
  fireEvent.change(within(second).getByLabelText("Measured time (ns)"), { target: { value: "120" } });

  fireEvent.click(screen.getByRole("button", { name: "Feedback wires (1)" }));
  expect(within(screen.getByRole("group", { name: "Wire feedback" })).getByText("Measured 28 ns")).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Analog lines (3)" }));
  expect(within(screen.getByRole("group", { name: "Line return" })).getByText("Measured round trip 120 ns")).toBeInTheDocument();
  expect(within(screen.getByRole("group", { name: "Line drive" })).queryByText(/Measured/)).not.toBeInTheDocument();
});

it("reorders analog stages by keyboard buttons and drag, recording undoable steps", async () => {
  render(<ControlComposer workspace={workspace} experiment={null} />);
  fireEvent.click(screen.getByRole("button", { name: "Load single-qudit feedback example" }));
  fireEvent.click(screen.getByRole("button", { name: "Attenuator, add part" }));
  fireEvent.click(screen.getByRole("button", { name: "Analog lines (3)" }));
  const line = () => screen.getByRole("group", { name: "Line drive" });
  const stages = () => within(line()).getAllByRole("listitem").map(item => item.querySelector(".font-mono")?.textContent);
  fireEvent.change(within(line()).getByLabelText("Choose for Analog stages in signal order"), { target: { value: "attenuator" } });
  fireEvent.click(within(line()).getByRole("button", { name: "Add" }));
  expect(stages()).toEqual(["cable", "attenuator"]);
  expect(history.snapshot().undoLabel).toBe("add attenuator on drive line");

  fireEvent.click(within(line()).getByRole("button", { name: "Move attenuator earlier" }));
  expect(stages()).toEqual(["attenuator", "cable"]);
  expect(history.snapshot().undoLabel).toBe("move attenuator to position 1 on drive line");
  await waitFor(() => expect(within(line()).getByRole("button", { name: "Move attenuator later" })).toHaveFocus());
  expect(within(line()).getByRole("status")).toHaveTextContent("Moved attenuator to position 1 of 2.");
  act(() => { history.undo(); });
  expect(stages()).toEqual(["cable", "attenuator"]);

  const items = within(line()).getAllByRole("listitem");
  expect(items[1]).toHaveAttribute("draggable", "true");
  fireEvent.dragStart(items[1]);
  fireEvent.dragOver(items[0]);
  expect(items[0]).toHaveClass("is-drop-target");
  fireEvent.drop(items[0]);
  expect(stages()).toEqual(["attenuator", "cable"]);
  expect(history.snapshot().undoLabel).toBe("move attenuator to position 1 on drive line");
  expect(within(screen.getByRole("group", { name: "Line probe" })).getAllByRole("listitem")[0]).not.toHaveAttribute("draggable");
});

it("keeps a workspace draft and its undo history when returning to Device", async () => {
  function view(open: boolean) {
    return <ControlDraftProvider>{open && <ControlComposer workspace={workspace} experiment={null} />}</ControlDraftProvider>;
  }
  const { rerender } = render(view(true));
  await screen.findByRole("option", { name: saved });
  dirtyDraft();
  const path = "devices/custom-draft.electronics.json";
  fireEvent.change(screen.getByLabelText("Composition path"), { target: { value: path } });
  rerender(view(false));
  rerender(view(true));
  await screen.findByRole("option", { name: saved });
  expect(partIds()).toEqual(["cable"]);
  expect(screen.getByLabelText("Composition path")).toHaveValue(path);
  act(() => { expect(history.undo()).toBe(true); });
  expect(partIds()).toEqual([]);
  expect(screen.getByLabelText("Composition path")).toHaveValue(path);
});
