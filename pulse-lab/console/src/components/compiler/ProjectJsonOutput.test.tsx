// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import ProjectJsonOutput from "./ProjectJsonOutput";

const props = {
  path: "routines/pulse.pulse.json",
  text: '{\n  "version": 2\n}\n',
  snapshot: "",
  loading: false,
  error: "",
  notice: "",
  dirty: false,
  fontSize: 13,
};

afterEach(() => { vi.unstubAllGlobals(); });

it("copies the exact JSON and exposes working-draft actions without a text editor", async () => {
  const writeText = vi.fn().mockResolvedValue(undefined);
  vi.stubGlobal("navigator", { clipboard: { writeText } });
  const onSave = vi.fn();
  const onReload = vi.fn();
  render(<ProjectJsonOutput {...props} dirty line={2} onSave={onSave} onReload={onReload} />);

  expect(screen.getByText("Draft")).toBeVisible();
  expect(screen.queryByRole("textbox")).not.toBeInTheDocument();
  expect(screen.getByLabelText("JSON content").textContent).toBe(props.text);
  expect(screen.getByText('"version": 2').tagName).toBe("MARK");
  fireEvent.click(screen.getByRole("button", { name: "Copy" }));
  expect(await screen.findByRole("button", { name: "Copied" })).toBeVisible();
  expect(screen.getByRole("status")).toHaveTextContent(/^Copied$/);
  expect(writeText).toHaveBeenCalledWith(props.text);
  fireEvent.click(screen.getByRole("button", { name: "Save draft" }));
  fireEvent.click(screen.getByRole("button", { name: "Reload" }));
  expect(onSave).toHaveBeenCalledOnce();
  expect(onReload).toHaveBeenCalledOnce();
});

it("selects the entire JSON across the highlighted line without clipboard access", () => {
  vi.stubGlobal("navigator", { platform: "Linux" });
  render(<ProjectJsonOutput {...props} line={2} />);
  fireEvent.click(screen.getByRole("button", { name: "Copy" }));
  expect(document.activeElement).toBe(screen.getByLabelText("JSON content"));
  expect(window.getSelection()?.toString()).toBe(props.text);
  expect(screen.getByRole("status")).toHaveTextContent("Ctrl+C");
});

it("keeps recorded JSON immutable and can return to the working file", () => {
  const onWorkingFile = vi.fn();
  render(<ProjectJsonOutput {...props} snapshot="123456789abc" dirty onSave={vi.fn()} onReload={vi.fn()} onWorkingFile={onWorkingFile} />);

  expect(screen.getByText("Recorded 12345678")).toBeVisible();
  expect(screen.queryByRole("button", { name: "Save draft" })).not.toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Reload" })).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Working file" }));
  expect(onWorkingFile).toHaveBeenCalledOnce();
});
