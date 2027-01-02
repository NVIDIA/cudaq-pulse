// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { history } from "../../../design/history";
import VisualTimeline from "./VisualTimeline";

vi.mock("../../../pulse/rpc", () => ({ rpc: vi.fn().mockResolvedValue([]) }));

const lead = { id: "lead", kind: "wait", channel: "d0", duration_ns: 10 };
const blockA = { id: "Block A", kind: "square", channel: "d0", duration_ns: 20, amplitude: 0.5 };
const blockB = { ...blockA, id: "Block B" };
const program = (...operations: object[]) =>
  JSON.stringify({ version: 2, channels: [{ id: "d0", kind: "drive" }], operations });
const original = "Block A: square on d0, 10 to 30 ns, amplitude 0.5";

const drags = [
  { mode: "move", handle: "", to: { clientX: 200, clientY: 100 } },
  { mode: "resize", handle: "resize", to: { clientX: 200, clientY: 100 } },
  { mode: "amplitude", handle: "amplitude", to: { clientX: 100, clientY: 90 } },
];
const pointer = { pointerId: 1, button: 0, clientX: 100, clientY: 100 };
const moved = { ...pointer, clientX: 200 };

const block = (name = /^Block A:/) => screen.getByRole("button", { name });
const label = () => block().getAttribute("aria-label");

async function startDrag(handle = "") {
  const onEdit = vi.fn();
  const props = { path: "a.pulse.json", readOnly: false, onEdit };
  const view = render(<VisualTimeline {...props} text={program(lead, blockA)} />);
  await act(async () => {});
  const grip = handle ? block().querySelector<HTMLElement>(`[data-handle="${handle}"]`)! : block();
  fireEvent.pointerDown(grip, pointer);
  return { onEdit, grip, rerender: (text: string) => view.rerender(<VisualTimeline {...props} text={text} />) };
}

beforeEach(() => {
  history.clear();
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  HTMLElement.prototype.setPointerCapture = vi.fn();
  // jsdom has no PointerEvent, so fireEvent would drop the coordinates and the pointer id.
  vi.stubGlobal("PointerEvent", class extends MouseEvent {
    pointerId: number;
    constructor(type: string, init: PointerEventInit = {}) {
      super(type, init);
      this.pointerId = init.pointerId ?? 0;
    }
  });
});

afterEach(() => { vi.unstubAllGlobals(); });

describe.each(drags)("$mode drag", ({ handle, to }) => {
  it.each(["pointerCancel", "lostPointerCapture"] as const)("is rolled back by %s", async ending => {
    const { onEdit } = await startDrag(handle);
    fireEvent.pointerMove(block(), { ...pointer, ...to });
    expect(label()).not.toContain(original);

    fireEvent[ending](block(), pointer);
    expect(label()).toContain(original);
    fireEvent.pointerUp(block(), { ...pointer, ...to });
    expect(onEdit).not.toHaveBeenCalled();
    expect(history.snapshot().size).toBe(0);
  });

  it("commits once on pointerUp, also when the capture is lost afterwards", async () => {
    const { onEdit, rerender } = await startDrag(handle);
    fireEvent.pointerMove(block(), { ...pointer, ...to });
    const previewed = label();
    fireEvent.pointerUp(block(), { ...pointer, ...to });
    fireEvent.lostPointerCapture(block(), pointer);

    expect(onEdit).toHaveBeenCalledTimes(1);
    expect(history.snapshot().size).toBe(1);
    rerender(onEdit.mock.calls[0][0]);
    expect(label()).toBe(previewed);
    expect(label()).not.toContain(original);
    history.undo();
    expect(onEdit).toHaveBeenLastCalledWith(program(lead, blockA));
  });
});

it("stays rolled back when the capture is lost after a cancel, and the next drag commits", async () => {
  const { onEdit } = await startDrag();
  fireEvent.pointerMove(block(), moved);
  fireEvent.pointerCancel(block(), pointer);
  fireEvent.lostPointerCapture(block(), pointer);
  expect(onEdit).not.toHaveBeenCalled();

  fireEvent.pointerDown(block(), pointer);
  fireEvent.pointerMove(block(), moved);
  fireEvent.pointerUp(block(), moved);
  expect(onEdit).toHaveBeenCalledTimes(1);
  expect(history.snapshot().size).toBe(1);
});

it("keeps the drag when another pointer ends or a handle loses its own capture", async () => {
  const { onEdit, grip } = await startDrag("resize");
  fireEvent.pointerMove(block(), moved);
  fireEvent.pointerCancel(block(), { ...pointer, pointerId: 2 });
  fireEvent.lostPointerCapture(block(), { ...pointer, pointerId: 2 });
  fireEvent.lostPointerCapture(grip, pointer);
  fireEvent.pointerUp(block(), moved);

  expect(onEdit).toHaveBeenCalledTimes(1);
});

it.each([
  ["another block takes its key", [program(lead, blockB, blockA)], /^Block B:/],
  ["its block is removed and put back", [program(lead), program(lead, blockA)], /^Block A:/],
])("drops the drag when the text changes and %s", async (_, texts, name) => {
  const { onEdit, rerender } = await startDrag();
  fireEvent.pointerMove(block(), moved);
  for (const text of texts) rerender(text);

  fireEvent.pointerMove(block(name), moved);
  expect(block(name)).not.toHaveClass("is-dragging");
  fireEvent.pointerUp(block(name), moved);
  expect(onEdit).not.toHaveBeenCalled();
  expect(history.snapshot().size).toBe(0);
});
