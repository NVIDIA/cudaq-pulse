// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { createRef } from "react";
import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import CopyButton from "./CopyButton";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

it("writes the full text, announces success and restores the original label", async () => {
  vi.useFakeTimers();
  const writeText = vi.fn().mockResolvedValue(undefined);
  vi.stubGlobal("navigator", { clipboard: { writeText } });
  render(<CopyButton text={"line one\nline two\n"} label="Copy MLIR" />);
  const button = screen.getByRole("button", { name: "Copy MLIR" });
  const status = screen.getByRole("status");
  expect(status).toHaveAttribute("aria-live", "polite");
  await act(async () => { fireEvent.click(button); });
  expect(writeText).toHaveBeenCalledWith("line one\nline two\n");
  expect(button).toHaveTextContent("Copied");
  expect(status).toHaveTextContent(/^Copied$/);
  act(() => vi.advanceTimersByTime(2000));
  expect(button).toHaveTextContent("Copy MLIR");
  expect(status).toBeEmptyDOMElement();
});

it("selects an existing link and announces the Mac shortcut when permission is denied", async () => {
  const writeText = vi.fn().mockRejectedValue(new Error("denied"));
  vi.stubGlobal("navigator", { platform: "MacIntel", clipboard: { writeText } });
  const link = createRef<HTMLInputElement>();
  const url = "https://example.org/#/run?share=abc";
  render(<><input ref={link} readOnly value={url} /><CopyButton text={url} target={link} /></>);
  fireEvent.click(screen.getByRole("button"));
  expect(await screen.findByText(/Couldn't copy\. Press ⌘C/)).toHaveAttribute("role", "status");
  expect(writeText).toHaveBeenCalledWith(url);
  expect(link.current).toHaveFocus();
  expect(link.current?.selectionStart).toBe(0);
  expect(link.current?.selectionEnd).toBe(url.length);
});

it("keeps the full output selected for manual copy when the clipboard is missing", () => {
  vi.useFakeTimers();
  vi.stubGlobal("navigator", { platform: "Linux" });
  const raw = 'pulse.sync %drive loc("entry.py":19:7)\n';
  render(<CopyButton text={() => raw} />);
  fireEvent.click(screen.getByRole("button"));
  const field = screen.getByRole("textbox", { name: "Text to copy" }) as HTMLTextAreaElement;
  expect(screen.getByRole("status")).toHaveTextContent("Couldn't copy. Press Ctrl+C");
  act(() => vi.advanceTimersByTime(2000));
  expect(screen.getByRole("status")).toBeEmptyDOMElement();
  expect(field).toHaveFocus();
  expect(field.value.slice(field.selectionStart, field.selectionEnd)).toBe(raw);
  fireEvent.blur(field);
  expect(screen.queryByRole("textbox")).not.toBeInTheDocument();
});

it("ignores a delayed rejection after switching files", async () => {
  let reject!: () => void;
  const pending = new Promise<void>((_, fail) => { reject = () => fail(new Error("denied")); });
  vi.stubGlobal("navigator", { clipboard: { writeText: () => pending } });
  const { rerender } = render(<CopyButton text="old" />);
  fireEvent.click(screen.getByRole("button"));
  rerender(<CopyButton text="new" />);
  await act(async () => { reject(); });
  expect(screen.getByRole("status")).toBeEmptyDOMElement();
  expect(screen.queryByRole("textbox")).not.toBeInTheDocument();
});
