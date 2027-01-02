// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import CommandPalette, { type PaletteItem } from "./CommandPalette";

const dialog = HTMLDialogElement.prototype;
const originalShow = dialog.showModal;
const originalClose = dialog.close;
const originalScroll = HTMLElement.prototype.scrollIntoView;

beforeEach(() => {
  dialog.showModal = function () { this.open = true; };
  dialog.close = function () { this.open = false; };
  HTMLElement.prototype.scrollIntoView = vi.fn();
});

afterEach(() => {
  dialog.showModal = originalShow;
  dialog.close = originalClose;
  HTMLElement.prototype.scrollIntoView = originalScroll;
});

it.each(["Home", "End"])("leaves %s and its Shift variant to the search input", (key) => {
  const first: PaletteItem = { id: "run", group: "Commands", label: "Run", run: vi.fn() };
  const second: PaletteItem = { id: "results", group: "Commands", label: "Run results", run: vi.fn() };
  render(<CommandPalette open onClose={vi.fn()} items={[first, second]} />);
  const search = screen.getByRole("combobox");
  fireEvent.change(search, { target: { value: "run" } });
  expect(fireEvent.keyDown(search, { key })).toBe(true);
  expect(fireEvent.keyDown(search, { key, shiftKey: true })).toBe(true);
});

it("keeps arrow navigation and Enter selection in the command palette", async () => {
  const run = vi.fn();
  const first: PaletteItem = { id: "run", group: "Commands", label: "Run", run };
  const second: PaletteItem = { id: "results", group: "Commands", label: "Run results", run: vi.fn() };
  render(<CommandPalette open onClose={vi.fn()} items={[first, second]} />);
  const search = screen.getByRole("combobox");
  fireEvent.change(search, { target: { value: "run" } });
  expect(fireEvent.keyDown(search, { key: "ArrowDown" })).toBe(false);
  expect(screen.getByRole("option", { selected: true })).toHaveTextContent("Run results");
  expect(fireEvent.keyDown(search, { key: "ArrowUp" })).toBe(false);
  expect(screen.getByRole("option", { selected: true })).toHaveTextContent("Run");
  expect(fireEvent.keyDown(search, { key: "Enter" })).toBe(false);
  await new Promise((resolve) => requestAnimationFrame(resolve));
  expect(run).toHaveBeenCalledTimes(1);
});

it("keeps the keyboard choice when matching workspace results arrive", () => {
  const first: PaletteItem = { id: "route", group: "Go to", label: "Run", run: vi.fn() };
  const choice: PaletteItem = { id: "topic", group: "Learn", label: "Run results", run: vi.fn() };
  const found: PaletteItem = { id: "file", group: "Files", label: "Run setup", run: vi.fn() };
  const props = { open: true, onClose: vi.fn() };
  const { rerender } = render(<CommandPalette {...props} items={[first, choice]} loading />);
  const search = screen.getByRole("combobox");
  fireEvent.change(search, { target: { value: "run" } });
  fireEvent.keyDown(search, { key: "ArrowDown" });
  expect(screen.getByRole("option", { selected: true })).toHaveTextContent("Run results");
  rerender(<CommandPalette {...props} items={[first, found, choice]} />);
  expect(screen.getByRole("option", { selected: true })).toHaveTextContent("Run results");
});
