// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { createEvent, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { rpc } from "../../pulse/rpc";
import OutputPanel from "./OutputPanel";
import type { Run } from "./pulseCompiler";

vi.mock("@monaco-editor/react", () => ({ default: ({ value }: { value?: string }) => <pre data-testid="output-code">{value}</pre> }));
vi.mock("../../pulse/rpc", () => ({ rpc: vi.fn(), scopedUrl: (path: string) => path }));

it("labels earlier output and opens its actual recorded point", () => {
  const run: Run = {
    id: "compiled", action: "compile", status: "succeeded", recipe_path: "experiments/drive.lab.json",
    point_index: 0, schedule: { events: [] },
  };
  const onController = vi.fn();
  const props = {
    result: { run }, busy: false, error: "", source: "drive.py", saved: true, sourceText: "", fontSize: 12,
    snapshot: "", onJump: vi.fn(), onMappedLines: vi.fn(), onController, onSaveMlir: vi.fn(),
  };
  const { rerender } = render(<OutputPanel {...props} selectedPoint={0} />);
  expect(props.onMappedLines).toHaveBeenCalledWith([]);
  expect(screen.getByRole("status")).toHaveTextContent("Compiled");
  rerender(<OutputPanel {...props} selectedPoint={4} />);
  expect(screen.getByRole("status")).toHaveTextContent("Earlier output · Point 1");
  expect(screen.getByText("Point 5 is selected. Compile it to update this output.")).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "Inspect recorded point 1" }));
  expect(onController).toHaveBeenCalledWith(run, 0);
});

it("distinguishes saved source, editor drafts and recorded source in compiler output", () => {
  const source = "drive.mlir";
  const sourceText = "pulse.drive %0";
  const run: Run = {
    id: "compiled", action: "compile", status: "succeeded", recipe_path: "experiments/drive.lab.json",
    editor_draft: true, schedule: { events: [] },
  };
  const props = {
    result: { run, draftSource: source, draftText: sourceText }, busy: false, error: "", source, sourceText,
    fontSize: 12, snapshot: "", onJump: vi.fn(), onMappedLines: vi.fn(), onController: vi.fn(), onSaveMlir: vi.fn(),
  };
  const { rerender } = render(<OutputPanel {...props} saved />);
  expect(screen.getByText("compiled · Saved source")).toBeVisible();
  rerender(<OutputPanel {...props} saved={false} />);
  expect(screen.getByText("compiled · Editor draft")).toBeVisible();
  rerender(<OutputPanel {...props} saved={false} sourceText="pulse.drive %1" />);
  expect(screen.getByText("compiled · Recorded source")).toBeVisible();
});

it("retains and labels an earlier successful compile when a different draft fails", async () => {
  const run: Run = {
    id: "earlier-compile", action: "compile", status: "succeeded", recipe_path: "experiments/drive.lab.json",
    artifacts: { scheduled_mlir: {} }, schedule: { events: [] },
  };
  const diagnostic = "Line 7. The browser Pulse kernel does not recognize 'drvie'. Did you mean 'drive'?";
  vi.mocked(rpc).mockResolvedValueOnce({ text: "pulse.drive %0", encoding: "utf-8", downloadUrl: "" });
  const { rerender } = render(<OutputPanel result={{ run, draftSource: "drive.py", draftText: "drive(port, shape)" }}
    source="other.py" sourceText="print('draft')" snapshot="" busy={false} error={diagnostic}
    saved={false} fontSize={12} onJump={vi.fn()} onMappedLines={vi.fn()} onController={vi.fn()} onSaveMlir={vi.fn()} />);
  expect(screen.getByRole("alert")).toHaveTextContent(diagnostic);
  expect(screen.getByText("Previous compile").parentElement).toHaveTextContent("drive.py");
  await waitFor(() => expect(screen.getByTestId("output-code")).toHaveTextContent("pulse.drive %0"));
  rerender(<OutputPanel result={{ run, draftSource: "drive.py", draftText: "drive(port, shape)" }}
    source="drive.py" sourceText="drive(port, shape)" snapshot="" busy={false} error=""
    saved={false} fontSize={12} onJump={vi.fn()} onMappedLines={vi.fn()} onController={vi.fn()} onSaveMlir={vi.fn()} />);
  expect(screen.queryByText("Previous compile")).not.toBeInTheDocument();
});

it("filters, navigates, clears and copies original compiler diagnostics", async () => {
  const messages = [
    "Missing value",
    { message: "Missing label\nCheck the input" },
    "Unknown action",
  ];
  const run: Run = {
    id: "earlier-compile", action: "compile", status: "succeeded", recipe_path: "experiments/drive.lab.json",
    diagnostics: messages, artifacts: { scheduled_mlir: {} }, schedule: { events: [] },
  };
  vi.mocked(rpc).mockResolvedValue({ text: "pulse.drive %0", encoding: "utf-8", downloadUrl: "" });
  const clipboard = vi.fn().mockResolvedValue(undefined);
  const previousClipboard = Object.getOwnPropertyDescriptor(navigator, "clipboard");
  Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText: clipboard } });
  const multilineDiagnostic = () => screen.getByText((_, element) =>
    element?.tagName === "BUTTON" && element.textContent === "Missing label\nCheck the input");
  const panel = (shown: Run) => <OutputPanel result={{ run: shown, draftSource: "drive.py", draftText: "drive(port)" }}
    source="other.py" sourceText="draft" snapshot="" busy={false} error="Current compile failed"
    saved={false} fontSize={12} onJump={vi.fn()} onMappedLines={vi.fn()}
    onController={vi.fn()} onSaveMlir={vi.fn()} />;
  try {
    const view = render(panel(run));

    expect(screen.getByText("Previous compile")).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Diagnostics (3)" }));
    expect(screen.getByText("Missing value")).toBeVisible();
    expect(multilineDiagnostic()).toBeVisible();
    expect(screen.getByText("Unknown action")).toBeVisible();

    const filter = screen.getByRole("searchbox", { name: "Filter diagnostics" });
    fireEvent.change(filter, { target: { value: "missing" } });
    expect(screen.getByText("2 matches")).toBeVisible();
    expect(screen.getByText("Missing value")).toBeVisible();
    expect(multilineDiagnostic()).toBeVisible();
    expect(screen.queryByText("Unknown action")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    expect(multilineDiagnostic()).toHaveAttribute("aria-current", "true");
    const plainArrow = createEvent.keyDown(filter, { key: "ArrowUp", bubbles: true, cancelable: true });
    fireEvent(filter, plainArrow);
    expect(plainArrow.defaultPrevented).toBe(false);
    expect(multilineDiagnostic()).toHaveAttribute("aria-current", "true");
    fireEvent.keyDown(filter, { key: "ArrowUp", altKey: true });
    expect(screen.getByText("Missing value")).toHaveAttribute("aria-current", "true");
    fireEvent.keyDown(filter, { key: "ArrowDown", altKey: true });
    expect(multilineDiagnostic()).toHaveAttribute("aria-current", "true");
    expect(screen.getByRole("button", { name: "Next" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Copy" }));
    await waitFor(() => expect(clipboard).toHaveBeenCalledWith("Missing label\nCheck the input"));

    fireEvent.change(filter, { target: { value: "not present" } });
    expect(screen.getByText("0 matches")).toBeVisible();
    expect(screen.getByText("No matching diagnostics")).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Clear" }));
    expect(screen.getByText("3 matches")).toBeVisible();
    expect(screen.getByText("Missing value")).toBeVisible();
    expect(multilineDiagnostic()).toBeVisible();
    expect(screen.getByText("Unknown action")).toBeVisible();
    expect(screen.getByText("Previous compile")).toBeVisible();

    fireEvent.change(screen.getByRole("searchbox", { name: "Filter diagnostics" }), { target: { value: "unknown" } });
    expect(screen.getByText("1 match")).toBeVisible();
    view.rerender(panel({ ...run, id: "later-compile" }));
    expect(screen.getByRole("searchbox", { name: "Filter diagnostics" })).toHaveValue("");
    expect(screen.getByText("3 matches")).toBeVisible();

    fireEvent.click(screen.getByRole("button", { name: "Diagnostics (3)" }));
    expect(screen.queryByRole("searchbox", { name: "Filter diagnostics" })).not.toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole("button", { name: "Copy" }))
      .toHaveAttribute("title", "Copy MLIR with source locations"));
    clipboard.mockClear();
    fireEvent.click(screen.getByRole("button", { name: "Copy" }));
    await waitFor(() => expect(clipboard).toHaveBeenCalledWith(expect.stringContaining("pulse.drive %0")));
    expect(clipboard).not.toHaveBeenCalledWith(expect.stringContaining("Missing"));
  } finally {
    if (previousClipboard) Object.defineProperty(navigator, "clipboard", previousClipboard);
    else Reflect.deleteProperty(navigator, "clipboard");
  }
});

it("opens the exact trace row when schedule metadata cannot distinguish two timed operations", async () => {
  const run: Run = {
    id: "ambiguous", action: "compile", status: "succeeded", recipe_path: "experiments/drive.lab.json",
    schedule: { events: ["a", "b"].map(channel => ({
      operation: "drive", channel, start_ns: 0, duration_ns: 48, start_cycles: 0, duration_cycles: 48,
    })) },
    artifacts: { scheduled_mlir: {} },
  };
  const onLineFocus = vi.fn();
  vi.mocked(rpc).mockResolvedValueOnce({
    text: "pulse.drive %0 <{start_cycles = 0 : i64, duration_cycles = 48 : i64}>",
    encoding: "utf-8", downloadUrl: "",
  });
  render(<OutputPanel result={{ run }} busy={false} error="" source="drive.mlir" sourceText="" saved
    fontSize={12} snapshot="" onJump={vi.fn()} onMappedLines={vi.fn()} onLineFocus={onLineFocus}
    onController={vi.fn()} onSaveMlir={vi.fn()} />);
  await waitFor(() => expect(screen.getByTestId("output-code")).toHaveTextContent("pulse.drive"));
  fireEvent.click(screen.getByRole("button", { name: /Instruction 1 drive on b/ }));
  await waitFor(() => expect(screen.getByRole("combobox", { name: "Compiler output" })).toHaveValue("@trace"));
  expect(screen.getByTestId("output-code")).toHaveTextContent(/0 ns \+48 ns\s+b\s+drive/);
  expect(onLineFocus).toHaveBeenLastCalledWith(undefined, true);
});

it("waits for Scheduled MLIR when an instruction is selected while output loads", async () => {
  const run: Run = {
    id: "loading", action: "compile", status: "succeeded", recipe_path: "experiments/drive.lab.json",
    schedule: { events: [{ operation: "drive", channel: "q0", start_ns: 0, duration_ns: 48, start_cycles: 0, duration_cycles: 48 }] },
    artifacts: { scheduled_mlir: {} },
  };
  const onLineFocus = vi.fn();
  vi.mocked(rpc).mockResolvedValueOnce({
    text: 'pulse.drive %0 <{start_cycles = 0 : i64, duration_cycles = 48 : i64}> loc("drive.mlir":3:5)',
    encoding: "utf-8", downloadUrl: "",
  });
  render(<OutputPanel result={{ run }} busy={false} error="" source="drive.mlir" sourceText="" saved
    fontSize={12} snapshot={run.id} onJump={vi.fn()} onMappedLines={vi.fn()} onLineFocus={onLineFocus}
    onController={vi.fn()} onSaveMlir={vi.fn()} />);
  fireEvent.click(screen.getByRole("button", { name: /Instruction 0 drive on q0/ }));
  await waitFor(() => expect(onLineFocus).toHaveBeenLastCalledWith({ line: 3, follow: true, outputLine: 1 }, true));
  expect(screen.getByRole("combobox", { name: "Compiler output" })).toHaveValue("scheduled_mlir");
});

it("maps a pinned Python run whose recipe points to generated MLIR", async () => {
  const source = "routines/authored.py";
  const run: Run = {
    id: "pinned", action: "compile", status: "succeeded", recipe_path: "experiments/drive.lab.json",
    recipe: { version: 1, name: "Recorded pulse", target: "Transmon", axes: [],
      routine: { source: "routines/captured.mlir", kind: "mlir", entry: "main" } },
    artifacts: { captured_mlir: {}, scheduled_mlir: {} },
    source_inputs: [{ path: source, revision: "capture" }],
    schedule: { events: [{ operation: "wait", channel: "q0", start_ns: 0, duration_ns: 16, start_cycles: 0, duration_cycles: 16 }] },
  };
  const captured = [
    "func.func @main() {",
    "  %n = arith.constant 16 : i64",
    `  pulse.wait %n : i64 loc("${source}":8:5)`,
    "}",
  ].join("\n");
  const scheduled = captured.replace(` : i64 loc("${source}":8:5)`, " <{start_cycles = 0 : i64, duration_cycles = 16 : i64}> : i64");
  for (const text of [captured, scheduled, captured]) {
    vi.mocked(rpc).mockResolvedValueOnce({ text, encoding: "utf-8", downloadUrl: "" });
  }
  const onJump = vi.fn();
  render(<OutputPanel result={{ run }} busy={false} error="" source={source} sourceText="" saved
    fontSize={12} snapshot={run.id} onJump={onJump} onMappedLines={vi.fn()}
    onController={vi.fn()} onSaveMlir={vi.fn()} />);
  fireEvent.change(screen.getByRole("combobox", { name: "Compiler output" }), { target: { value: "scheduled_mlir" } });
  fireEvent.click(screen.getByRole("button", { name: /Instruction 0 wait on q0/ }));
  fireEvent.click(await screen.findByRole("button", { name: "Source line" }));
  expect(onJump).toHaveBeenCalledWith(source, 8, run.id, false, undefined, true);
});

it("hides Schedule JSON and lets users turn off mapped code highlights", async () => {
  const run: Run = {
    id: "linked", action: "compile", status: "succeeded", recipe_path: "experiments/drive.lab.json",
    schedule: { events: [] }, artifacts: {
      scheduled_mlir: {}, schedule: { path: "schedule.json" }, archived_schedule: { path: "archive/schedule.json" },
    },
  };
  vi.mocked(rpc).mockResolvedValueOnce({
    text: 'pulse.drive %0 loc("drive.mlir":3:5)', encoding: "utf-8", downloadUrl: "",
  });
  const mapped = vi.fn();
  render(<OutputPanel result={{ run }} busy={false} error="" source="drive.mlir" sourceText="" saved
    fontSize={12} snapshot={run.id} onJump={vi.fn()} onMappedLines={mapped}
    onController={vi.fn()} onSaveMlir={vi.fn()} />);
  expect(screen.queryByRole("option", { name: "Schedule JSON" })).not.toBeInTheDocument();
  expect(screen.queryByRole("option", { name: "schedule.json" })).not.toBeInTheDocument();
  expect(screen.getByRole("option", { name: "Schedule trace" })).toBeInTheDocument();
  await waitFor(() => expect(mapped).toHaveBeenLastCalledWith([3]));
  const toggle = screen.getByRole("button", { name: "Code links" });
  expect(toggle).toHaveAttribute("aria-pressed", "true");
  fireEvent.click(toggle);
  expect(toggle).toHaveAttribute("aria-pressed", "false");
  expect(mapped).toHaveBeenLastCalledWith([]);
  expect(localStorage.getItem("pulse-console-code-links")).toBe("false");
  fireEvent.click(toggle);
  expect(mapped).toHaveBeenLastCalledWith([3]);
  localStorage.removeItem("pulse-console-code-links");
});

it("hides the legacy capture banner without hiding example comments or their source links", async () => {
  const digest = "a".repeat(64);
  vi.mocked(rpc).mockResolvedValueOnce({
    text: [
      `// Python source SHA-256 ${digest}`,
      `// Python device SHA-256 ${digest}`,
      `// Python import SHA-256 ${digest} "calibration.py"`,
      "// CUDA-Q Pulse Python capture, CPython 3.12.7 (Pyodide 0.27.7), packed schema 1.1",
      "// Drive the calibrated transition.",
      'pulse.drive %0 loc("drive.py":3:5)',
    ].join("\n"),
    encoding: "utf-8", downloadUrl: "",
  });
  const run: Run = {
    id: "legacy", action: "compile", status: "succeeded", recipe_path: "experiments/drive.lab.json",
    artifacts: { captured_mlir: {} },
  };
  const mapped = vi.fn();
  render(<OutputPanel result={{ run }} busy={false} error="" source="drive.py" sourceText="" saved
    fontSize={12} snapshot={run.id} onJump={vi.fn()} onMappedLines={mapped}
    onController={vi.fn()} onSaveMlir={vi.fn()} />);
  await waitFor(() => expect(mapped).toHaveBeenLastCalledWith([3]));
  const editor = screen.getByTestId("output-code");
  expect(editor).toHaveTextContent("Drive the calibrated transition.");
  expect(editor).not.toHaveTextContent(/SHA-256|Pyodide/);
});

it("hides MLIR location text while retaining source jumps and saved locations", async () => {
  const source = "routines/authored.py";
  const text = `#origin = loc("${source}":8:5)\npulse.drive %0 loc(#origin)`;
  vi.mocked(rpc).mockResolvedValueOnce({ text, encoding: "utf-8", downloadUrl: "" });
  const run: Run = {
    id: "recorded", action: "compile", status: "succeeded", recipe_path: "experiments/drive.lab.json",
    artifacts: { scheduled_mlir: {} },
  };
  const onJump = vi.fn();
  const onSaveMlir = vi.fn();
  render(<OutputPanel result={{ run }} busy={false} error="" source={source} sourceText="" saved
    fontSize={12} snapshot={run.id} onJump={onJump} onMappedLines={vi.fn()}
    onController={vi.fn()} onSaveMlir={onSaveMlir} />);
  fireEvent.click(await screen.findByRole("button", { name: "Source line" }));
  expect(onJump).toHaveBeenCalledWith(source, 8, run.id, false, undefined, undefined);
  const editor = screen.getByTestId("output-code");
  expect(editor).toHaveTextContent("pulse.drive %0");
  expect(editor).not.toHaveTextContent(/loc\(|#origin/);
  fireEvent.click(screen.getByRole("button", { name: "Copy" }));
  const field = screen.getByRole("textbox", { name: "Text to copy" }) as HTMLTextAreaElement;
  expect(field.value.slice(field.selectionStart, field.selectionEnd)).toBe(text);
  fireEvent.click(screen.getByRole("button", { name: "Save MLIR source" }));
  expect(onSaveMlir).toHaveBeenCalledWith(text, run, undefined);
});

it("shows the output and selects the schedule event a link names, and reports them for new links", async () => {
  const { useCompilerStore } = await import("../../stores/compilerStore");
  const run: Run = {
    id: "shared", action: "compile", status: "succeeded", recipe_path: "experiments/drive.lab.json",
    artifacts: { pulse_mlir: {}, scheduled_mlir: {} },
    schedule: { events: [
      { operation: "drive", channel: "line.0", start_cycles: 0, duration_cycles: 8, start_ns: 0, duration_ns: 4 },
      { operation: "drive", channel: "line.1", start_cycles: 8, duration_cycles: 8, start_ns: 4, duration_ns: 4 },
    ] },
  };
  const text = [0, 8].map(start => `%a${start}, %t${start} = pulse.drive %line, %shape, %t <{duration_cycles = 8 : i64, start_cycles = ${start} : i64}>`)
    .join("\n");
  vi.mocked(rpc).mockResolvedValue({ text, encoding: "utf-8", downloadUrl: "" });
  render(<OutputPanel linkSearch="?share=starter-example&artifact=scheduled_mlir&event=1" result={{ run }} source="drive.mlir"
    sourceText="" snapshot="" busy={false} error="" saved fontSize={12}
    onJump={vi.fn()} onMappedLines={vi.fn()} onController={vi.fn()} onSaveMlir={vi.fn()} />);
  expect(screen.getByRole("combobox", { name: "Compiler output" })).toHaveValue("scheduled_mlir");
  await waitFor(() => expect(screen.getByRole("button", { name: /^Instruction 1 drive on line\.1 / })).toHaveClass("is-linked"));
  expect(useCompilerStore.getState().outputView).toEqual({ artifact: "scheduled_mlir", event: 1 });

  fireEvent.change(screen.getByRole("combobox", { name: "Compiler output" }), { target: { value: "pulse_mlir" } });
  expect(useCompilerStore.getState().outputView).toEqual({ artifact: "pulse_mlir" });
});
