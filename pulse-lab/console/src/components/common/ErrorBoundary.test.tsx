// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it, vi } from "vitest";
import ErrorBoundary from "./ErrorBoundary";

let failing = true;

const dialog = HTMLDialogElement.prototype;
const originalModal = dialog.showModal;
const originalClose = dialog.close;

beforeAll(() => {
  dialog.showModal = function () { this.open = true; };
  dialog.close = function () { this.open = false; };
});

afterAll(() => {
  dialog.showModal = originalModal;
  dialog.close = originalClose;
});

function Chart() {
  if (failing) throw new Error("bad chart data");
  return <p>chart drawn</p>;
}

beforeEach(() => {
  failing = true;
  vi.spyOn(console, "error").mockImplementation(() => {});
});

afterEach(() => {
  vi.restoreAllMocks();
});

it("shows a crash in its view and keeps the rest of the page", () => {
  render(<>
    <nav>Navigation</nav>
    <ErrorBoundary view="Device"><Chart /></ErrorBoundary>
  </>);
  const panel = screen.getByRole("alert", { name: "Device stopped working" });
  expect(panel.textContent).toContain("bad chart data");
  expect(screen.getByText("Navigation")).toBeTruthy();
  expect(console.error).toHaveBeenCalledWith("[Pulse Lab] UI error in Device:", expect.any(Error), expect.anything());
});

it("mounts the view again on Try again", () => {
  render(<ErrorBoundary view="Device"><Chart /></ErrorBoundary>);
  failing = false;
  fireEvent.click(screen.getByRole("button", { name: "Try again" }));
  expect(screen.getByText("chart drawn")).toBeTruthy();
  expect(screen.queryByRole("alert")).toBeNull();
});

it("clears the crash when its reset key changes", () => {
  const { rerender } = render(<ErrorBoundary view="Device" resetKey="/device"><Chart /></ErrorBoundary>);
  expect(screen.getByRole("alert")).toBeTruthy();
  failing = false;
  rerender(<ErrorBoundary view="Device" resetKey="/run"><Chart /></ErrorBoundary>);
  expect(screen.getByText("chart drawn")).toBeTruthy();
});

it("copies the view, message, URL, browser and stack", async () => {
  const writeText = vi.fn().mockResolvedValue(undefined);
  Object.defineProperty(navigator, "clipboard", { value: { writeText }, configurable: true });
  render(<ErrorBoundary view="Calibration"><Chart /></ErrorBoundary>);
  fireEvent.click(screen.getByRole("button", { name: "Copy details" }));
  await waitFor(() => expect(screen.getByRole("button", { name: "Copied" })).toBeTruthy());
  const text = writeText.mock.calls[0][0] as string;
  expect(text).toContain("View: Calibration");
  expect(text).toContain("Error: bad chart data");
  expect(text).toContain(`URL: ${window.location.href}`);
  expect(text).toContain(`Browser: ${navigator.userAgent}`);
  expect(text).toContain("Stack:");
});

it("links to the issue tracker", () => {
  render(<ErrorBoundary view="Run"><Chart /></ErrorBoundary>);
  const link = screen.getByRole("link", { name: "Report it" });
  expect(link.getAttribute("href")).toBe("https://github.com/NVIDIA/cudaq-pulse/issues/new/choose");
});

it("offers Reload instead of Try again when the view's code failed to load", () => {
  function Lazy(): JSX.Element {
    throw new TypeError("Failed to fetch dynamically imported module: /assets/DeviceWorkspace.js");
  }
  render(<ErrorBoundary view="Device"><Lazy /></ErrorBoundary>);
  expect(screen.getByRole("button", { name: "Reload" })).toBeTruthy();
  expect(screen.queryByRole("button", { name: "Try again" })).toBeNull();
});

it("shows a view that lived in a drawer in a modal dialog with Close", () => {
  const onDismiss = vi.fn();
  render(<ErrorBoundary view="Learn" onDismiss={onDismiss}><Chart /></ErrorBoundary>);
  const modal = screen.getByRole("dialog", { name: "Learn stopped working" }) as HTMLDialogElement;
  expect(modal.open).toBe(true);
  fireEvent.click(screen.getByRole("button", { name: "Close" }));
  expect(onDismiss).toHaveBeenCalledOnce();
  fireEvent(modal, new Event("cancel", { cancelable: true }));
  expect(onDismiss).toHaveBeenCalledTimes(2);
});

it("shows the panel for a thrown value that is not an Error, even a falsy one", () => {
  function Throws(): JSX.Element {
    throw undefined;
  }
  render(<ErrorBoundary view="Run"><Throws /></ErrorBoundary>);
  expect(screen.getByRole("alert", { name: "Run stopped working" }).textContent).toContain("undefined");
});

it("replaces the page as the last resort when it holds no view", () => {
  render(<ErrorBoundary><Chart /></ErrorBoundary>);
  expect(screen.getByRole("heading", { name: "Something went wrong" })).toBeTruthy();
  expect(screen.getByRole("button", { name: "Reload" })).toBeTruthy();
  expect(console.error).toHaveBeenCalledWith("[Pulse Lab] UI error:", expect.any(Error), expect.anything());
});
