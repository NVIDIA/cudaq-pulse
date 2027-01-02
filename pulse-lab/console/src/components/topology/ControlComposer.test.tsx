// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterAll, beforeAll, beforeEach, expect, it, vi } from "vitest";
import { rpc } from "../../pulse/rpc";
import type { RecipeFile } from "../sweeps/sweepData";
import ControlComposer from "./ControlComposer";
import { ControlDraftProvider } from "./ControlDraft";
import { exampleComposition, starterCompositionPath } from "./controlComposition";

vi.mock("../../pulse/rpc", () => ({ rpc: vi.fn() }));
const runtime = vi.hoisted(() => ({ browser: false }));
vi.mock("../../pulse/runtimeMode", () => ({ get browserRuntime() { return runtime.browser; } }));

const workspace = { name: "Lab", root: "/lab", environment: {} };
const experiment: RecipeFile = {
  path: "experiments/reset.lab.json", revision: "recipe-revision",
  recipe: { name: "Reset", target: "device", axes: [], routine: { kind: "python", source: "routines/reset.py", entry: "reset" } },
};

beforeEach(() => {
  runtime.browser = false;
  vi.mocked(rpc).mockReset();
});
beforeAll(() => {
  vi.stubGlobal("ResizeObserver", class {
    observe() {}
    unobserve() {}
    disconnect() {}
  });
});
afterAll(() => { vi.unstubAllGlobals(); });

const starterFile = () => ({ path: starterCompositionPath, revision: "starter-revision", text: JSON.stringify(exampleComposition()) });

it.each(["transmons", "neutral-atoms", "cat-qubits"])("opens the %s starter wiring without writing or attaching", async starter => {
  vi.mocked(rpc).mockImplementation(async method => {
    if (method === "list_files") return [{ path: starterCompositionPath }] as never;
    if (method === "read_file") return starterFile() as never;
    throw new Error(method);
  });
  const renderComposer = (experimentPending: boolean) =>
    <ControlComposer workspace={workspace} experiment={experiment} starter={starter} experimentPending={experimentPending} />;
  const { rerender } = render(renderComposer(true));
  await within(screen.getByLabelText("Saved composition")).findByRole("option", { name: starterCompositionPath });
  expect(rpc).not.toHaveBeenCalledWith("read_file", expect.anything());

  rerender(renderComposer(false));
  expect(await screen.findByRole("button", { name: "Analog lines (3)" })).toBeVisible();
  expect(screen.getByLabelText("Saved composition")).toHaveValue(starterCompositionPath);
  expect(screen.getByLabelText("Composition path")).toHaveValue(starterCompositionPath);
  expect(screen.getByRole("button", { name: "Save composition" })).toBeDisabled();
  expect(vi.mocked(rpc).mock.calls.map(([method]) => method)).toEqual(["list_files", "read_file"]);
});

it.each([
  ["working edit", "Composition path"],
  ["saved file selection", "Saved composition"],
])("keeps a %s made while the default composition is loading", async (_kind, label) => {
  const path = "devices/hand-wired.electronics.json";
  let finishRead: (value: ReturnType<typeof starterFile>) => void = () => {};
  const pending = new Promise<ReturnType<typeof starterFile>>(resolve => { finishRead = resolve; });
  vi.mocked(rpc).mockImplementation(async method => {
    if (method === "list_files") return [{ path: starterCompositionPath }, { path }] as never;
    if (method === "read_file") return pending as never;
    throw new Error(method);
  });
  render(<ControlComposer workspace={workspace} experiment={experiment} starter="transmons" />);
  await waitFor(() => expect(rpc).toHaveBeenCalledWith("read_file", { path: starterCompositionPath }));
  fireEvent.change(screen.getByLabelText(label), { target: { value: path } });
  await act(async () => finishRead(starterFile()));
  expect(screen.getByLabelText(label)).toHaveValue(path);
  expect(screen.getByRole("button", { name: "Analog lines (0)" })).toBeVisible();
});

it("reopens the intentionally blank draft after leaving the Device view", async () => {
  vi.mocked(rpc).mockImplementation(async method => {
    if (method === "list_files") return [{ path: starterCompositionPath }] as never;
    if (method === "read_file") return starterFile() as never;
    throw new Error(method);
  });
  const renderComposer = (open: boolean) => <ControlDraftProvider>{open &&
    <ControlComposer workspace={workspace} experiment={experiment} starter="cat-qubits" />}
  </ControlDraftProvider>;
  const { rerender } = render(renderComposer(true));
  await screen.findByRole("button", { name: "Analog lines (3)" });
  fireEvent.click(screen.getByRole("button", { name: "New blank composition" }));
  rerender(renderComposer(false));
  rerender(renderComposer(true));
  await within(screen.getByLabelText("Saved composition")).findByRole("option", { name: starterCompositionPath });
  expect(screen.getByRole("button", { name: "Analog lines (0)" })).toBeVisible();
  expect(vi.mocked(rpc).mock.calls.filter(([method]) => method === "read_file")).toHaveLength(1);
});

it.each([
  { name: "a custom workspace", starter: undefined, attached: undefined },
  { name: "an experiment with attached wiring", starter: "transmons", attached: "devices/attached.electronics.json" },
])("leaves the default composition unopened for $name", async ({ starter, attached }) => {
  const selected = { ...experiment, recipe: { ...experiment.recipe,
    routine: { ...experiment.recipe.routine, options: { control_composition: attached } },
  } };
  vi.mocked(rpc).mockResolvedValue([{ path: starterCompositionPath }]);
  render(<ControlComposer workspace={workspace} experiment={selected} starter={starter} />);
  await within(screen.getByLabelText("Saved composition")).findByRole("option", { name: starterCompositionPath });
  expect(screen.getByRole("button", { name: "Analog lines (0)" })).toBeVisible();
  expect(vi.mocked(rpc).mock.calls.map(([method]) => method)).toEqual(["list_files"]);
});

it("keeps the editor usable if loading the starter composition fails", async () => {
  vi.mocked(rpc).mockImplementation(async method => {
    if (method === "list_files") return [{ path: starterCompositionPath }] as never;
    if (method === "read_file") throw new Error("Saved file is unavailable.");
    throw new Error(method);
  });
  render(<ControlComposer workspace={workspace} experiment={experiment} starter="neutral-atoms" />);
  expect(await screen.findByRole("alert")).toHaveTextContent("Could not load starter wiring. Saved file is unavailable.");
  fireEvent.click(screen.getByRole("button", { name: "Load single-qudit feedback example" }));
  expect(screen.getByRole("button", { name: "Analog lines (3)" })).toBeVisible();
});

it("waits for the selected experiment before deriving a rack", async () => {
  vi.mocked(rpc).mockImplementation(async method => {
    if (method === "list_files") return [] as never;
    if (method === "preview_control_composition") return {
      graph: "wiring graph", explanation: "Derived 28 ns of feedback", control_system: { controllers: [{}] },
    } as never;
    throw new Error(method);
  });
  const { rerender } = render(<ControlComposer workspace={workspace} experiment={experiment} />);
  fireEvent.click(screen.getByRole("button", { name: "Load single-qudit feedback example" }));
  rerender(<ControlComposer workspace={workspace} experiment={null} experimentPending />);
  expect(screen.getByRole("button", { name: "Load shared readout example" })).toBeDisabled();
  const derive = screen.getByRole("button", { name: "Derive control system" });
  expect(derive).toBeDisabled();
  fireEvent.click(derive);
  expect(rpc).not.toHaveBeenCalledWith("preview_control_composition", expect.anything());

  rerender(<ControlComposer workspace={workspace} experiment={experiment} />);
  fireEvent.click(derive);
  await screen.findByLabelText("Timing derivation");
  expect(rpc).toHaveBeenCalledWith("preview_control_composition", { document: exampleComposition(), recipe_path: experiment.path });
});

it("keeps derived Pulse MLIR selectable when the clipboard is unavailable", async () => {
  const mlir = "module {\n  pulse.sync %drive\n}";
  vi.mocked(rpc).mockImplementation(async method => {
    if (method === "list_files") return [] as never;
    if (method === "preview_control_composition") return {
      graph: "wiring graph", explanation: "Derived timing", control_system: {}, mlir,
    } as never;
    throw new Error(method);
  });
  render(<ControlComposer workspace={workspace} experiment={experiment} />);
  fireEvent.click(screen.getByRole("button", { name: "Load single-qudit feedback example" }));
  fireEvent.click(screen.getByRole("button", { name: "Derive control system" }));
  fireEvent.click(await screen.findByText("Pulse MLIR"));
  fireEvent.click(screen.getByRole("button", { name: "Copy Pulse MLIR" }));
  expect(screen.getByLabelText("Pulse MLIR")).toHaveFocus();
  expect(window.getSelection()?.toString()).toBe(mlir);
});

it("edits shared references and measured delay, derives, saves, and attaches the saved composition", async () => {
  const onAttached = vi.fn();
  const attached = { ...experiment, revision: "attached-recipe" };
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    if (method === "list_files") return [] as never;
    if (method === "preview_control_composition") return {
      graph: "wiring graph", explanation: "Derived 28 ns of feedback", control_system: { controllers: [{}] },
      device: { carriers: [0], name: "device", clock_ghz: 2 },
    } as never;
    if (method === "create_file") return { ...params, revision: "new-file" } as never;
    if (method === "attach_control_composition") return attached as never;
    throw new Error(method);
  });
  const { rerender } = render(<ControlComposer workspace={workspace} experiment={experiment} onAttached={onAttached} />);
  fireEvent.click(screen.getByRole("button", { name: "Load single-qudit feedback example" }));
  fireEvent.click(screen.getByRole("button", { name: "sequencer Sequencer" }));
  const id = screen.getByLabelText("ID");
  fireEvent.change(id, { target: { value: "core" } });
  fireEvent.blur(id);
  fireEvent.click(screen.getByRole("button", { name: "Measured delays (0)" }));
  fireEvent.click(screen.getByRole("button", { name: "Add measured delay" }));
  fireEvent.change(screen.getByLabelText("Measured time (ns)"), { target: { value: "28" } });
  const actions = screen.getByRole("group", { name: "Composition actions" });
  expect(within(actions).getByRole("button", { name: "Attach to experiment" })).toBeDisabled();
  expect(within(actions).getByRole("button", { name: "Save composition" })).toHaveAccessibleDescription(
    "Save the composition before attaching it to Reset.",
  );
  fireEvent.click(screen.getByRole("button", { name: "Derive control system" }));
  expect(await screen.findByLabelText("Timing derivation")).toHaveTextContent("Derived 28 ns of feedback");
  expect(screen.queryByRole("list", { name: "Controller sample rates" })).not.toBeInTheDocument();
  const next = exampleComposition();
  for (const part of next.parts) {
    if (part.id === "sequencer") part.id = "core";
    if (part.fields.sequencer === "sequencer") part.fields.sequencer = "core";
  }
  next.wires[0].target = "core";
  next.measurements = [{ kind: "wire", wire: "feedback", ns: 28 }];
  const path = "devices/one-carrier-feedback.electronics.json";
  expect(rpc).toHaveBeenCalledWith("preview_control_composition", { document: next, recipe_path: experiment.path });
  fireEvent.click(screen.getByRole("button", { name: "Save composition" }));
  await waitFor(() => expect(screen.getByRole("button", { name: "Attach to experiment" })).toBeEnabled());
  expect(within(actions).getByRole("button", { name: "Attach to experiment" })).toHaveAccessibleDescription(
    "Attach the saved composition to Reset.",
  );
  expect(rpc).toHaveBeenCalledWith("create_file", { path, text: JSON.stringify(next, null, 2) + "\n" });
  fireEvent.click(screen.getByRole("button", { name: "Attach to experiment" }));
  await waitFor(() => expect(onAttached).toHaveBeenCalledOnce());
  expect(rpc).toHaveBeenCalledWith("attach_control_composition", {
    path: experiment.path, revision: experiment.revision, composition: path, composition_revision: "new-file",
  });
  rerender(<ControlComposer workspace={workspace} experiment={attached} onAttached={onAttached} />);
  expect(screen.getByLabelText("Timing derivation")).toHaveTextContent("Derived 28 ns of feedback");
  rerender(<ControlComposer workspace={workspace} experiment={{ ...attached, revision: "new-target" }} onAttached={onAttached} />);
  expect(screen.queryByLabelText("Timing derivation")).not.toBeInTheDocument();
});

it.each([
  { options: {}, selection: "Automatic" },
  { options: { controller: { controller: 1 } }, selection: "Controller 1" },
  { options: { controller_export: false, controller: { controller: 1 } }, selection: "Disabled" },
])("shows controller sample rates and $selection export selection for a derived rack", async ({ options, selection }) => {
  const recipe = { ...experiment, recipe: { ...experiment.recipe, routine: { ...experiment.recipe.routine, options } } };
  vi.mocked(rpc).mockImplementation(async method => {
    if (method === "list_files") return [] as never;
    if (method === "preview_control_composition") return {
      graph: "rack", explanation: "Derived timing", control_system: { controllers: [
        { model: "Drive sequencer", clock_ghz: 2, sample_rate_ghz: 4 },
        { model: "Readout sequencer", clock_ghz: 1.5 },
      ] },
    } as never;
    throw new Error(method);
  });
  render(<MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
    <ControlComposer workspace={workspace} experiment={recipe} />
  </MemoryRouter>);
  fireEvent.click(screen.getByRole("button", { name: "Load single-qudit feedback example" }));
  fireEvent.click(screen.getByRole("button", { name: "Derive control system" }));
  const list = await screen.findByRole("list", { name: "Controller sample rates" });
  const [first, second] = within(list).getAllByRole("listitem");
  expect(first).toHaveTextContent("Controller 0 · Drive sequencer");
  expect(first).toHaveTextContent("4 GSa/s");
  expect(second).toHaveTextContent("Controller 1 · Readout sequencer");
  expect(second).toHaveTextContent("1.5 GSa/s");
  expect(screen.getByText("Controller export").nextElementSibling).toHaveTextContent(selection);
  expect(screen.getByRole("link", { name: "Edit in Compiler" })).toHaveAttribute("href", "/?recipe=experiments%2Freset.lab.json&edit=experiment");
});

it("shows independent shared outputs and the SDK's one-tone default", async () => {
  vi.mocked(rpc).mockImplementation(async method => {
    if (method === "list_files") return [] as never;
    if (method === "preview_control_composition") return {
      graph: "rack", explanation: "Derived timing", control_system: { controllers: [{
        drive_lines: [
          { qudits: [0, 1], max_concurrent_tones: 2, name: "Multiplexed drive" },
          { qudits: [2, 3] },
          { qudits: [4, 5], max_concurrent_tones: 2, broadcast: true, name: "Broadcast laser" },
          { qudit: 6, name: "Dedicated drive" },
        ],
        readout_lines: [{ qudits: [0, 1], max_concurrent_tones: 2, return_delay_ns: { 0: 7, 1: 12 } }],
      }] },
    } as never;
    throw new Error(method);
  });
  render(<ControlComposer workspace={workspace} experiment={experiment} />);
  fireEvent.click(screen.getByRole("button", { name: "Load single-qudit feedback example" }));
  fireEvent.click(screen.getByRole("button", { name: "Derive control system" }));
  const list = await screen.findByRole("list", { name: "Derived shared drive outputs" });
  const rows = within(list).getAllByRole("listitem");
  expect(rows).toHaveLength(2);
  expect(rows[0]).toHaveTextContent("Controller 0 · Multiplexed drive");
  expect(rows[0]).toHaveTextContent("q0, q1");
  expect(rows[0]).toHaveTextContent("Up to 2 tones at once");
  expect(rows[1]).toHaveTextContent("q2, q3");
  expect(rows[1]).toHaveTextContent("Up to 1 tone at once");
  expect(list).not.toHaveTextContent("Broadcast laser");
  expect(list).not.toHaveTextContent("Dedicated drive");
  const feedline = screen.getByRole("list", { name: "Derived shared readout outputs" });
  expect(feedline).toHaveTextContent("q0, q1");
  expect(feedline).toHaveTextContent("Return delays · q0 · 7 ns, q1 · 12 ns");
});

it("opens an existing minimal document and preserves its revision when saving changes", async () => {
  const path = "devices/custom.electronics.json";
  const document = { version: 1, parts: [{ id: "source", kind: "Reference", fields: { ghz: 1 } }], lines: [] };
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    if (method === "list_files") return [{ path }, { path: "routines/reset.py" }] as never;
    if (method === "read_file") return { path, revision: "file-revision", text: JSON.stringify(document) } as never;
    if (method === "write_file") return { ...params, revision: "updated" } as never;
    throw new Error(method);
  });
  render(<ControlComposer workspace={workspace} experiment={null} />);
  const file = screen.getByLabelText("Saved composition");
  await within(file).findByRole("option", { name: path });
  fireEvent.change(file, { target: { value: path } });
  fireEvent.click(screen.getByRole("button", { name: "Open composition" }));
  const frequency = await screen.findByLabelText("Reference clock (GHz)");
  fireEvent.change(frequency, { target: { value: "2" } });
  fireEvent.click(screen.getByRole("button", { name: "Save composition" }));
  await waitFor(() => expect(rpc).toHaveBeenCalledWith("write_file", {
    path, revision: "file-revision", text: JSON.stringify({
      ...document, parts: [{ ...document.parts[0], fields: { ghz: 2 } }], wires: [], measurements: [],
    }, null, 2) + "\n",
  }));
  await screen.findByText(`Saved ${path}.`);
  expect(screen.queryByRole("button", { name: "Attach to experiment" })).not.toBeInTheDocument();
});

it("validates changes to the attached file and allows saving rejected changes under a separate path", async () => {
  const path = "devices/working.electronics.json";
  const draft = "devices/draft.electronics.json";
  const document = { version: 1, parts: [{ id: "source", kind: "Reference", fields: { ghz: 1 } }], lines: [] };
  const selected = { ...experiment, recipe: { ...experiment.recipe,
    routine: { ...experiment.recipe.routine, options: { control_composition: path } },
  } };
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    if (method === "list_files") return [{ path }] as never;
    if (method === "read_file") return { path, revision: "file-revision", text: JSON.stringify(document) } as never;
    if (method === "preview_control_composition") throw new Error("Missing control line.");
    if (method === "create_file") return { ...params, revision: "draft-revision" } as never;
    throw new Error(method);
  });
  render(<ControlComposer workspace={workspace} experiment={selected} />);
  fireEvent.click(screen.getByRole("button", { name: "Open attached composition" }));
  const frequency = await screen.findByLabelText("Reference clock (GHz)");
  fireEvent.change(frequency, { target: { value: "2" } });
  const save = screen.getByRole("button", { name: "Save composition" });
  fireEvent.click(save);
  expect(await screen.findByRole("alert")).toHaveTextContent("Missing control line.");
  expect(rpc).not.toHaveBeenCalledWith("write_file", expect.anything());
  fireEvent.change(screen.getByLabelText("Composition path"), { target: { value: draft } });
  fireEvent.click(save);
  await screen.findByText(`Saved ${draft}.`);
  expect(rpc).toHaveBeenCalledWith("create_file", { path: draft, text: expect.any(String) });
});

it.each([
  { kind: "visual", source: "visuals/reset.pulse.json", entry: "reset", options: { language: "mlir" } },
  { kind: "mlir", source: "routines/reset.mlir", entry: "reset", options: { place_qudits: false } },
])("derives and attaches an offline $kind experiment and keeps local file interchange", async routine => {
  runtime.browser = true;
  const browserExperiment = { ...experiment, recipe: { ...experiment.recipe, routine } };
  const path = "devices/one-carrier-feedback.electronics.json";
  const attached = { ...browserExperiment, revision: "attached", recipe: { ...browserExperiment.recipe,
    routine: { ...routine, options: { ...routine.options, control_composition: path } },
  } };
  const onAttached = vi.fn();
  const mlir = "module { pulse.sequence @reset() }";
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    if (method === "list_files") return [] as never;
    if (method === "create_file") return { ...params, revision: "file-revision" } as never;
    if (method === "preview_control_composition") return {
      mlir, explanation: "Derived 17 ns of feedback", graph: "readout → feedback → drive",
      control_system: { controllers: [{}] },
    } as never;
    if (method === "attach_control_composition") return attached as never;
    throw new Error(method);
  });
  const { rerender } = render(<ControlComposer workspace={workspace} experiment={browserExperiment} onAttached={onAttached} />);
  fireEvent.click(screen.getByRole("button", { name: "Load single-qudit feedback example" }));
  expect(screen.getByRole("link", { name: "Download composition" })).toHaveAttribute("download", "one-carrier-feedback.electronics.json");
  expect(screen.getByLabelText("Import electronics file")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Attach to experiment" })).toBeDisabled();
  fireEvent.click(screen.getByRole("button", { name: "Derive control system" }));
  expect(await screen.findByLabelText("Timing derivation")).toHaveTextContent("Derived 17 ns of feedback");
  fireEvent.click(screen.getByText("Wiring graph and control system JSON"));
  expect(screen.getByLabelText("Wiring graph")).toHaveTextContent("readout → feedback → drive");
  fireEvent.click(screen.getByText("Checked Pulse MLIR"));
  expect(screen.getByLabelText("Pulse MLIR")).toHaveTextContent(mlir);
  expect(rpc).toHaveBeenCalledWith("preview_control_composition", { document: exampleComposition(), recipe_path: browserExperiment.path });

  fireEvent.click(screen.getByRole("button", { name: "Save composition" }));
  await waitFor(() => expect(screen.getByRole("button", { name: "Attach to experiment" })).toBeEnabled());
  fireEvent.click(screen.getByRole("button", { name: "Attach to experiment" }));
  await waitFor(() => expect(onAttached).toHaveBeenCalledOnce());
  expect(rpc).toHaveBeenCalledWith("attach_control_composition", {
    path: browserExperiment.path, revision: browserExperiment.revision, composition: path, composition_revision: "file-revision",
  });
  rerender(<ControlComposer workspace={workspace} experiment={attached} onAttached={onAttached} />);
  expect(screen.getByLabelText("Pulse MLIR")).toHaveTextContent(mlir);
  expect(screen.queryByRole("button", { name: "Attach to experiment" })).not.toBeInTheDocument();
});

it("derives a rack on its own when the opened browser experiment is already scheduled", async () => {
  runtime.browser = true;
  const concrete = { ...experiment, recipe: { ...experiment.recipe,
    routine: { kind: "mlir", source: "routines/scheduled.mlir", entry: "reset", options: { concrete: true } },
  } };
  vi.mocked(rpc).mockImplementation(async method => {
    if (method === "list_files") return [] as never;
    if (method === "preview_control_composition") return {
      explanation: "Rack wiring derived", graph: "rack", control_system: { controllers: [{}] },
    } as never;
    throw new Error(method);
  });
  render(<ControlComposer workspace={workspace} experiment={concrete}
    attachmentHint={<a href="/device?recipe=editable#control-actions">Open a compatible experiment</a>} />);
  fireEvent.click(screen.getByRole("button", { name: "Load single-qudit feedback example" }));
  expect(screen.queryByRole("button", { name: "Attach to experiment" })).not.toBeInTheDocument();
  const actions = within(screen.getByRole("group", { name: "Composition actions" }));
  expect(actions.getByRole("link", { name: "Open a compatible experiment" })).toBeVisible();
  expect(actions.getByRole("button", { name: "Save composition" })).toBeEnabled();
  fireEvent.click(screen.getByRole("button", { name: "Derive control system" }));
  expect(await screen.findByLabelText("Timing derivation")).toHaveTextContent("Rack wiring derived");
  expect(rpc).toHaveBeenCalledWith("preview_control_composition", { document: exampleComposition() });
});
