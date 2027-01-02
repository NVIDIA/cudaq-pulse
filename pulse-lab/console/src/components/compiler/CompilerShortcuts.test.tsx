// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { useState } from "react";
import { MemoryRouter } from "react-router-dom";
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import CommandPalette from "../../design/CommandPalette";
import { useCompilerStore } from "../../stores/compilerStore";
import CompilerTab from "./CompilerTab";

// A dirty notes.py whose save and compile actions are stubs.
const { compiler } = vi.hoisted(() => ({
  compiler: {
    path: "notes.py", text: "edited", dirty: true, canCompile: true, compileKey: "notes", snapshot: "",
    loading: false, busy: false, paths: ["notes.py"], draftPaths: ["notes.py"], recipes: [],
    allRecipes: [], hardware: [], result: null, error: "", notice: "", externalLine: 0, point: 0, points: 1,
    recipe: {
      path: "experiments/notes.lab.json", revision: "recipe1",
      recipe: {
        version: 1, name: "Notes", target: "devices/target.json", axes: [],
        routine: { source: "notes.py", kind: "python" },
      },
    },
    pendingRun: "", sourceInput: false, requiresSave: false, lastAttempt: { current: "" },
    save: vi.fn(), compile: vi.fn(), edit: vi.fn(), cancel: vi.fn(), reload: vi.fn(), selectPath: vi.fn(),
  },
}));

vi.mock("./pulseCompiler", () => ({ usePulseCompiler: () => compiler }));
vi.mock("../../pulse/rpc", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../../pulse/rpc")>()),
  rpc: vi.fn(async (method: string) =>
    method === "toolchain_readiness" ? { status: "ready", adapter: "kernel", checks: [] } : []),
}));
vi.mock("../../pulse/monaco", () => ({}));
vi.mock("@monaco-editor/react", () => ({
  default: ({ path }: { path?: string }) => <textarea aria-label={`Editor ${path}`} />,
}));

const shortcuts = [
  { name: "Ctrl+S", keys: { key: "s", ctrlKey: true }, command: compiler.save },
  { name: "Cmd+S", keys: { key: "s", metaKey: true }, command: compiler.save },
  { name: "Ctrl+Enter", keys: { key: "Enter", ctrlKey: true }, command: compiler.compile },
  { name: "Cmd+Enter", keys: { key: "Enter", metaKey: true }, command: compiler.compile },
];

function Compiler() {
  const [paletteOpen, setPaletteOpen] = useState(false);
  return <MemoryRouter>
    <button type="button" onClick={() => setPaletteOpen(true)}>Open palette</button>
    <CompilerTab toolchain={{ version: 0, openSettings: vi.fn() }} />
    <CommandPalette open={paletteOpen} onClose={() => setPaletteOpen(false)} items={[]} />
  </MemoryRouter>;
}

const nextFrame = () => act(() => new Promise<void>(resolve => { requestAnimationFrame(() => resolve()); }));

function expectNoCommand() {
  expect(compiler.save).not.toHaveBeenCalled();
  expect(compiler.compile).not.toHaveBeenCalled();
}

describe("Compiler keyboard shortcuts", () => {
  // jsdom has no layout, modal state, or dialog methods.
  const modal = new WeakSet<Element>();
  const matches = Element.prototype.matches;
  const { showModal, close } = HTMLDialogElement.prototype;
  const { scrollIntoView } = Element.prototype;
  const store = useCompilerStore.getState();

  beforeAll(() => {
    HTMLDialogElement.prototype.showModal = function () { this.open = true; modal.add(this); };
    HTMLDialogElement.prototype.close = function () { this.open = false; modal.delete(this); };
    Element.prototype.scrollIntoView = () => {};
    vi.spyOn(Element.prototype, "matches").mockImplementation(function (this: Element, selector: string) {
      return selector === ":modal" ? modal.has(this) : matches.call(this, selector);
    });
    // The palette only lists page actions that are on screen.
    vi.spyOn(Element.prototype, "getClientRects").mockReturnValue([{}] as unknown as DOMRectList);
    vi.stubGlobal("matchMedia", (media: string) =>
      ({ media, matches: false, addEventListener() {}, removeEventListener() {} }));
    vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} });
  });

  afterAll(() => {
    HTMLDialogElement.prototype.showModal = showModal;
    HTMLDialogElement.prototype.close = close;
    Element.prototype.scrollIntoView = scrollIntoView;
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    useCompilerStore.setState(store, true);
  });

  beforeEach(() => {
    vi.clearAllMocks();
    useCompilerStore.setState({ autoCompile: false });
  });

  it("runs nothing behind an open dialog and each command once from the editor after it closes", async () => {
    render(<Compiler />);
    fireEvent.click(screen.getByRole("button", { name: "Open palette" }));
    const search = screen.getByRole("combobox", { name: /^Search workspaces/ });
    await nextFrame();
    expect(search).toHaveFocus();
    // Enter would run the first result, so this must be the Compile command.
    const results = screen.getByRole("listbox", { name: "Search results" });
    expect(within(results).getAllByRole("option")[0]).toHaveTextContent("Compile the current experiment");

    for (const target of [search, document.body]) {
      for (const { keys } of shortcuts) expect(fireEvent.keyDown(target, keys)).toBe(false);
    }
    await nextFrame();
    expectNoCommand();

    fireEvent.click(screen.getByRole("button", { name: "Close command palette" }));
    const editor = screen.getByRole("textbox", { name: "Editor project/notes.py" });
    editor.focus();
    for (const { name, keys, command } of shortcuts) {
      vi.clearAllMocks();
      fireEvent.keyDown(editor, keys);
      expect(command, name).toHaveBeenCalledTimes(1);
      expect(command === compiler.save ? compiler.compile : compiler.save, name).not.toHaveBeenCalled();
    }
  });

  it("still runs the highlighted palette command on a plain Enter", async () => {
    render(<Compiler />);
    fireEvent.click(screen.getByRole("button", { name: "Open palette" }));
    fireEvent.keyDown(screen.getByRole("combobox", { name: /^Search workspaces/ }), { key: "Enter" });
    await nextFrame();
    expect(compiler.compile).toHaveBeenCalledTimes(1);
  });

  it("runs no palette command for a held Enter", async () => {
    render(<Compiler />);
    fireEvent.click(screen.getByRole("button", { name: "Open palette" }));
    const search = screen.getByRole("combobox", { name: /^Search workspaces/ });
    // A held Ctrl+Enter repeats as a plain Enter once Ctrl is released.
    expect(fireEvent.keyDown(search, { key: "Enter", repeat: true })).toBe(false);
    await nextFrame();
    expectNoCommand();
    expect(screen.getByRole("dialog", { name: "Command palette" })).toHaveAttribute("open");
  });

  it("leaves an Enter that confirms input composition to the input method", async () => {
    render(<Compiler />);
    fireEvent.click(screen.getByRole("button", { name: "Open palette" }));
    const search = screen.getByRole("combobox", { name: /^Search workspaces/ });
    expect(fireEvent.keyDown(search, { key: "Enter", isComposing: true })).toBe(true);
    await nextFrame();
    expectNoCommand();
    expect(screen.getByRole("dialog", { name: "Command palette" })).toHaveAttribute("open");
  });

  it("ignores key repeat and input composition without handing the key to the browser", () => {
    render(<Compiler />);
    const editor = screen.getByRole("textbox", { name: "Editor project/notes.py" });
    for (const state of [{ repeat: true }, { isComposing: true }]) {
      for (const { keys } of shortcuts) expect(fireEvent.keyDown(editor, { ...keys, ...state })).toBe(false);
    }
    expectNoCommand();
  });

  it("keeps working beside a docked assistant, which is not modal", () => {
    render(<><Compiler /><dialog id="pulse-assistant" open>Assistant</dialog></>);
    const editor = screen.getByRole("textbox", { name: "Editor project/notes.py" });
    for (const { keys } of shortcuts) fireEvent.keyDown(editor, keys);
    expect(compiler.save).toHaveBeenCalledTimes(2);
    expect(compiler.compile).toHaveBeenCalledTimes(2);
  });
});
