// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { createElement } from "react";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, expect, it, vi } from "vitest";
import { installVisualEditor } from "../../../web/visual.js";
import { history, recordChange } from "../design/history";
import PulseBuilderFrame from "./PulseBuilderFrame";

vi.mock("./rpc", () => ({ scopedUrl: () => "about:blank", rpc: vi.fn() }));

const firstPath = "routines/first.pulse.json";
const otherPath = "routines/other.pulse.json";
const renamedPath = "routines/renamed.pulse.json";
const program = name => ({ version: 2, name, operations: [], channels: [], parameters: [] });
const catalog = { channels: [], operations: [], profiles: [] };

beforeEach(() => history.clear());

function mockWorkspace() {
  const saved = [{ path: firstPath, revision: "first", program: program("first") },
    { path: otherPath, revision: "other", program: program("other") }];
  let finishSave;
  const rpc = vi.fn(async (method, params) => {
    if (method === "visual_catalog") return catalog;
    if (method === "read_visual") return saved.find(file => file.path === params.path);
    if (method === "save_visual") {
      return new Promise(resolve => {
        finishSave = () => {
          const file = { path: params.path, revision: "saved", program: params.program };
          saved.push(file);
          resolve(file);
        };
      });
    }
    throw new Error(method);
  });
  return { rpc, files: () => saved, refresh: async () => {}, finishSave: () => finishSave() };
}

function connect(frame, root, workspace) {
  function request(action, session, detail = {}) {
    return !frame.dispatchEvent(new CustomEvent("pulse-builder-history", {
      detail: { action, session, ...detail }, cancelable: true,
    }));
  }
  const builder = installVisualEditor(root, { ...workspace, graphHistory: {
    reset: session => request("reset", session),
    record: (session, before, after) => request("record", session, { before, after }),
    move: (session, offset) => request(offset < 0 ? "undo" : "redo", session),
  } });
  frame.contentWindow.addEventListener("pulse-console-history", event => {
    const { action, session, draft, ...snapshot } = event.detail;
    if (action === "state") builder.setSharedHistory(session, snapshot);
    else if (action === "apply" && builder.restoreSharedDraft(session, draft)) event.preventDefault();
  });
  return builder;
}

it("uses global undo order and keeps graph paths, drafts, and saved checkpoints", async () => {
  const shell = render(createElement(MemoryRouter, { future: { v7_startTransition: true, v7_relativeSplatPath: true } },
    createElement(PulseBuilderFrame, { contextReady: true })));
  const frame = screen.getByTitle("Pulse Builder");
  const root = frame.contentDocument.body.appendChild(document.createElement("div"));
  const view = within(root);
  const workspace = mockWorkspace();
  const builder = connect(frame, root, workspace);
  await builder.present();
  expect(builder.path).toBe(firstPath);
  expect(view.getByRole("button", { name: "Undo" }).disabled).toBe(true);

  let wiring = 0;
  recordChange("wiring", 0, 1, next => { wiring = next; });
  fireEvent.click(view.getByRole("button", { name: "File" }));
  fireEvent.change(view.getByRole("textbox", { name: "Routine name" }), { target: { value: "edited" } });
  fireEvent.change(view.getByRole("textbox", { name: "Visual file path" }), { target: { value: renamedPath } });
  recordChange("other edit", 1, 2, next => { wiring = next; });

  fireEvent.click(view.getByRole("button", { name: "Undo" }));
  expect(wiring).toBe(1);
  expect(view.getByRole("textbox", { name: "Visual file path" }).value).toBe(renamedPath);
  fireEvent.keyDown(view.getByRole("button", { name: "Undo" }), { key: "z", ctrlKey: true });
  expect(view.getByRole("textbox", { name: "Visual file path" }).value).toBe(firstPath);
  expect(history.undo()).toBe(true);
  expect(view.getByRole("textbox", { name: "Routine name" }).value).toBe("first");
  expect(builder.dirty).toBe(false);
  expect(history.redo()).toBe(true);
  fireEvent.click(view.getByRole("button", { name: "Redo" }));
  expect(view.getByRole("textbox", { name: "Visual file path" }).value).toBe(renamedPath);
  expect(view.getByRole("textbox", { name: "Routine name" }).value).toBe("edited");

  fireEvent.click(view.getByRole("button", { name: "Save program" }));
  expect(workspace.rpc).toHaveBeenLastCalledWith("save_visual", { path: renamedPath, revision: null, program: program("edited") });
  expect(history.undo()).toBe(false);
  expect(history.snapshot().undoLabel).toBe("pulse graph edit");
  workspace.finishSave();
  await waitFor(() => expect(builder.dirty).toBe(false));
  expect(builder.path).toBe(renamedPath);
  expect(history.undo()).toBe(true);
  expect(view.getByRole("textbox", { name: "Visual file path" }).value).toBe(firstPath);
  expect(builder.dirty).toBe(true);
  expect(history.redo()).toBe(true);
  expect(view.getByRole("textbox", { name: "Visual file path" }).value).toBe(renamedPath);
  expect(builder.dirty).toBe(false);

  history.undo();
  const confirm = vi.spyOn(window, "confirm").mockReturnValueOnce(false).mockReturnValueOnce(true);
  try {
    await builder.open(otherPath);
    expect(builder.path).toBe(renamedPath);
    expect(builder.dirty).toBe(true);
    await builder.open(otherPath);
    expect(builder.path).toBe(otherPath);
  } finally { confirm.mockRestore(); }
  expect(history.snapshot()).toMatchObject({ canUndo: true, canRedo: true, undoLabel: "wiring", redoLabel: "other edit" });
  expect(history.redo()).toBe(true);
  expect(builder.path).toBe(otherPath);
  expect(wiring).toBe(2);
  shell.unmount();
  expect(history.snapshot().undoLabel).toBe("other edit");
});

it("retains standalone graph undo without touching the Console stack", async () => {
  const root = document.body.appendChild(document.createElement("div"));
  try {
    const workspace = mockWorkspace();
    const builder = installVisualEditor(root, workspace);
    const view = within(root);
    await builder.present();
    fireEvent.click(view.getByRole("button", { name: "File" }));
    fireEvent.change(view.getByRole("textbox", { name: "Routine name" }), { target: { value: "edited" } });
    expect(history.snapshot().canUndo).toBe(false);
    fireEvent.click(view.getByRole("button", { name: "Undo" }));
    expect(view.getByRole("textbox", { name: "Routine name" })).toHaveValue("first");
    expect(builder.dirty).toBe(false);
  } finally { root.remove(); }
});
