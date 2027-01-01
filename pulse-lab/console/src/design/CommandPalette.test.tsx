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
