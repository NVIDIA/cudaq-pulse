// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import SourceEditor from "./SourceEditor";
import { rpc } from "../../pulse/rpc";

vi.mock("../../pulse/rpc", () => ({ rpc: vi.fn() }));
vi.mock("@monaco-editor/react", () => ({
  __esModule: true,
  default: ({ value }: { value: string }) => <div data-testid="source-editor">{value}</div>,
  DiffEditor: ({
    original,
    modified,
    options,
  }: {
    original: string;
    modified: string;
    options: { readOnly: boolean };
  }) => (
    <div
      data-testid="diff-editor"
      data-original={original}
      data-modified={modified}
      data-read-only={String(options.readOnly)}
    />
  ),
}));

const callbacks = () => ({
  onPath: vi.fn(),
  onNewSource: vi.fn(),
  onEdit: vi.fn(),
  onSave: vi.fn(),
  onReload: vi.fn(),
});
const props = (overrides: Partial<React.ComponentProps<typeof SourceEditor>> = {}) => ({
  path: "notes.py",
  value: "print('old')",
  snapshot: "run-1",
  loading: false,
  notice: "",
  dirty: true,
  fontSize: 14,
  mappedLines: [],
  builderActive: false,
  ...callbacks(),
  ...overrides,
});

describe("recorded source comparison", () => {
  beforeEach(() => {
    vi.mocked(rpc).mockReset();
  });

  it("reads the saved workspace file on demand and passes recorded then saved content to a read-only diff", async () => {
    vi.mocked(rpc).mockResolvedValue({
      path: "notes.py",
      text: "print('new')",
      revision: "saved-1",
    });
    const actions = callbacks();
    render(<SourceEditor {...props()} {...actions} />);
    expect(rpc).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Compare with saved file" }));
    expect(await screen.findByTestId("diff-editor")).toHaveAttribute(
      "data-original",
      "print('old')"
    );
    expect(screen.getByTestId("diff-editor")).toHaveAttribute("data-modified", "print('new')");
    expect(screen.getByTestId("diff-editor")).toHaveAttribute("data-read-only", "true");
    expect(rpc).toHaveBeenCalledWith("read_file", { path: "notes.py" });
    expect(screen.getByText("Recorded source")).toBeInTheDocument();
    expect(screen.getByText("Saved workspace file")).toBeInTheDocument();
    expect(actions.onEdit).not.toHaveBeenCalled();
    expect(actions.onSave).not.toHaveBeenCalled();
    expect(actions.onReload).not.toHaveBeenCalled();
  });

  it("hides comparison when there is no recorded source context", () => {
    const { rerender } = render(<SourceEditor {...props({ snapshot: "" })} />);
    expect(
      screen.queryByRole("button", { name: "Compare with saved file" })
    ).not.toBeInTheDocument();
    rerender(<SourceEditor {...props({ path: "" })} />);
    expect(
      screen.queryByRole("button", { name: "Compare with saved file" })
    ).not.toBeInTheDocument();
  });

  it("hides comparison for a captured input with no matching workspace file", () => {
    render(<SourceEditor {...props({ capturedInput: true, showWorkingFile: false })} />);
    expect(
      screen.queryByRole("button", { name: "Compare with saved file" })
    ).not.toBeInTheDocument();
  });

  it("shows comparison for a captured input with a matching workspace file", () => {
    render(<SourceEditor {...props({ capturedInput: true, showWorkingFile: true })} />);
    expect(screen.getByRole("button", { name: "Compare with saved file" })).toBeInTheDocument();
  });

  it("shows an explicit no-differences state for identical text", async () => {
    vi.mocked(rpc).mockResolvedValue({
      path: "notes.py",
      text: "print('old')",
      revision: "saved-1",
    });
    render(<SourceEditor {...props()} />);
    fireEvent.click(screen.getByRole("button", { name: "Compare with saved file" }));
    expect(await screen.findByText(/No differences/)).toBeInTheDocument();
  });

  it("passes removed recorded lines and added saved lines in the correct direction", async () => {
    const recorded = "keep()\nremove_me()";
    const saved = "keep()\nadd_me()";
    vi.mocked(rpc).mockResolvedValue({ path: "notes.py", text: saved, revision: "saved-1" });
    render(<SourceEditor {...props({ value: recorded })} />);
    fireEvent.click(screen.getByRole("button", { name: "Compare with saved file" }));
    const diff = await screen.findByTestId("diff-editor");
    expect(diff).toHaveAttribute("data-original", recorded);
    expect(diff).toHaveAttribute("data-modified", saved);
  });

  it("shows the loading state and a useful error when the saved file is missing", async () => {
    let rejectRead!: (reason: Error) => void;
    vi.mocked(rpc).mockImplementation(
      () =>
        new Promise((_, reject) => {
          rejectRead = reject;
        })
    );
    render(<SourceEditor {...props()} />);
    fireEvent.click(screen.getByRole("button", { name: "Compare with saved file" }));
    expect(screen.getByRole("status")).toHaveTextContent("Loading saved workspace file");
    rejectRead(new Error("File not found"));
    expect(await screen.findByRole("alert")).toHaveTextContent("File not found");
  });

  it("suppresses a delayed response after switching files or recorded runs", async () => {
    let finishRead!: (file: { path: string; text: string; revision: string }) => void;
    vi.mocked(rpc).mockImplementation(
      () =>
        new Promise((resolve) => {
          finishRead = resolve;
        })
    );
    const { rerender } = render(<SourceEditor {...props()} />);
    fireEvent.click(screen.getByRole("button", { name: "Compare with saved file" }));
    expect(screen.getByRole("status")).toHaveTextContent("Loading");
    rerender(<SourceEditor {...props({ path: "other.py", value: "other", snapshot: "run-2" })} />);
    finishRead({ path: "notes.py", text: "stale", revision: "stale" });
    await waitFor(() => expect(screen.queryByTestId("diff-editor")).not.toBeInTheDocument());
    expect(screen.getByTestId("source-editor")).toHaveTextContent("other");
    expect(screen.queryByText("stale")).not.toBeInTheDocument();
  });

  it("suppresses a delayed response when the workspace file becomes unavailable", async () => {
    let finishRead!: (file: { path: string; text: string; revision: string }) => void;
    vi.mocked(rpc).mockImplementation(
      () =>
        new Promise((resolve) => {
          finishRead = resolve;
        })
    );
    const { rerender } = render(<SourceEditor {...props({ showWorkingFile: true })} />);
    fireEvent.click(screen.getByRole("button", { name: "Compare with saved file" }));
    expect(screen.getByRole("status")).toHaveTextContent("Loading");
    rerender(<SourceEditor {...props({ showWorkingFile: false })} />);
    finishRead({ path: "notes.py", text: "no longer available", revision: "saved-1" });
    await waitFor(() => expect(screen.queryByTestId("diff-editor")).not.toBeInTheDocument());
    expect(screen.getByTestId("source-editor")).toHaveTextContent("print('old')");
  });

  it("closes back to the exact recorded draft without invoking editor callbacks", async () => {
    vi.mocked(rpc).mockResolvedValue({
      path: "notes.py",
      text: "print('new')",
      revision: "saved-1",
    });
    const actions = callbacks();
    render(<SourceEditor {...props({ value: "print('draft')" })} {...actions} />);
    fireEvent.click(screen.getByRole("button", { name: "Compare with saved file" }));
    await screen.findByTestId("diff-editor");
    fireEvent.click(screen.getByRole("button", { name: "Close comparison" }));
    expect(screen.getByTestId("source-editor")).toHaveTextContent("print('draft')");
    expect(actions.onEdit).not.toHaveBeenCalled();
    expect(actions.onSave).not.toHaveBeenCalled();
    expect(actions.onReload).not.toHaveBeenCalled();
    expect(actions.onPath).not.toHaveBeenCalled();
  });

  it("does not display a pending result after closing the comparison", async () => {
    let finishRead!: (file: { path: string; text: string; revision: string }) => void;
    vi.mocked(rpc).mockImplementation(
      () =>
        new Promise((resolve) => {
          finishRead = resolve;
        })
    );
    render(<SourceEditor {...props()} />);
    fireEvent.click(screen.getByRole("button", { name: "Compare with saved file" }));
    expect(screen.getByRole("status")).toHaveTextContent("Loading saved workspace file");
    fireEvent.click(screen.getByRole("button", { name: "Close comparison" }));
    await act(async () => {
      finishRead({ path: "notes.py", text: "late saved content", revision: "saved-1" });
      await Promise.resolve();
    });
    expect(screen.queryByTestId("diff-editor")).not.toBeInTheDocument();
    expect(screen.getByTestId("source-editor")).toHaveTextContent("print('old')");
  });

  it("does not update state or warn after unmounting during a pending comparison", async () => {
    let finishRead!: (file: { path: string; text: string; revision: string }) => void;
    vi.mocked(rpc).mockImplementation(
      () =>
        new Promise((resolve) => {
          finishRead = resolve;
        })
    );
    const consoleError = vi.spyOn(console, "error").mockImplementation(() => undefined);
    const { unmount } = render(<SourceEditor {...props()} />);
    fireEvent.click(screen.getByRole("button", { name: "Compare with saved file" }));
    expect(screen.getByRole("status")).toHaveTextContent("Loading saved workspace file");
    unmount();
    await act(async () => {
      finishRead({ path: "notes.py", text: "late saved content", revision: "saved-1" });
      await Promise.resolve();
    });
    expect(consoleError).not.toHaveBeenCalled();
    consoleError.mockRestore();
  });
});
