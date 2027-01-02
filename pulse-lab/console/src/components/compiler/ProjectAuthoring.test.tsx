// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { rpc } from "../../pulse/rpc";
import { ExperimentDialog, NewSourceDialog } from "./ProjectAuthoring";
import type { Recipe } from "./pulseCompiler";

vi.mock("../../pulse/rpc", () => ({ rpc: vi.fn() }));
const runtime = vi.hoisted(() => ({ browser: false }));
vi.mock("../../pulse/runtimeMode", () => ({ get browserRuntime() { return runtime.browser; } }));

const sharedProps = {
  sourceText: "",
  paths: ["targets/known.system.json", "targets/known.target.json", "programs/circuit.pulse.json", "experiments/existing.lab.json"],
  recipes: [],
  hardware: [],
  close: vi.fn(),
};

const originalModal = HTMLDialogElement.prototype.showModal;
const originalClose = HTMLDialogElement.prototype.close;
beforeAll(() => {
  HTMLDialogElement.prototype.showModal = function () { this.open = true; };
  HTMLDialogElement.prototype.close = function () { this.open = false; };
});

describe("project experiment authoring", () => {
  const existing: Recipe = {
    path: "experiments/complex.lab.json", revision: "revision", text: "",
    recipe: { version: 1, name: "Complex experiment", target: "device", axes: [],
      parameters: { amplitude: 0.125, shots: 4, enabled: false, note: "", matrix: [[1, 0], [0, 1]], fallback: null },
      routine: { source: "routines/kernel.py", kind: "python", entry: "calibrate", dependencies: ["external/existing file.config"],
        options: { nested: { gain: 0.2 } } } },
  };

  it("edits all fixed parameter types and synchronizes changes with advanced JSON", async () => {
    vi.mocked(rpc).mockResolvedValueOnce(existing);
    const onSaved = vi.fn();
    render(<ExperimentDialog {...sharedProps} existing={existing} sourcePath="routines/kernel.py" onSaved={onSaved} />);
    const row = (index: number) => within(screen.getByRole("group", { name: `Fixed parameter ${index}` }));
    const advanced = screen.getByLabelText<HTMLTextAreaElement>("Fixed parameters (JSON object)");
    expect(row(1).getByLabelText("Value type")).toHaveValue("number");
    expect(row(2).getByLabelText("Value type")).toHaveValue("integer");
    expect(row(3).getByLabelText("Value")).toHaveValue("false");
    expect(row(4).getByLabelText("Value")).toHaveValue("");
    expect(row(6).getByLabelText("JSON value")).toHaveValue("null");

    fireEvent.change(row(1).getByLabelText("Value"), { target: { value: "2.5e-1" } });
    fireEvent.change(row(2).getByLabelText("Value"), { target: { value: "1e2" } });
    fireEvent.change(row(3).getByLabelText("Value"), { target: { value: "true" } });
    fireEvent.change(row(4).getByLabelText("Value"), { target: { value: "phase A" } });
    fireEvent.change(row(5).getByLabelText("JSON value"), { target: { value: '{"lane":[0,1],"metadata":null}' } });
    const edited = { amplitude: .25, shots: 100, enabled: true, note: "phase A", matrix: { lane: [0, 1], metadata: null }, fallback: null };
    expect(JSON.parse(advanced.value)).toEqual(edited);

    fireEvent.change(advanced, { target: { value: JSON.stringify({ ...edited, note: "changed in JSON", lanes: [7, 8] }) } });
    expect(row(4).getByLabelText("Value")).toHaveValue("changed in JSON");
    expect(row(7).getByLabelText("Value type")).toHaveValue("json");
    fireEvent.click(row(7).getByRole("button", { name: "Remove fixed parameter 7" }));
    expect(JSON.parse(advanced.value)).toEqual({ ...edited, note: "changed in JSON" });
    submit("Save experiment");
    await waitFor(() => expect(onSaved).toHaveBeenCalledWith(existing));
    expect(rpc).toHaveBeenCalledWith("write_recipe", expect.objectContaining({ recipe: expect.objectContaining({
      parameters: { ...edited, note: "changed in JSON" }, routine: existing.recipe.routine,
    }) }));
  });

  it("keeps invalid edits local rather than submitting the last valid parameter values", async () => {
    render(<ExperimentDialog {...sharedProps} existing={existing} sourcePath="routines/kernel.py" onSaved={vi.fn()} />);
    const first = within(screen.getByRole("group", { name: "Fixed parameter 1" }));
    const advanced = screen.getByLabelText<HTMLTextAreaElement>("Fixed parameters (JSON object)");
    fireEvent.change(first.getByLabelText("Value"), { target: { value: "1e-" } });
    expect(first.getByLabelText("Value")).toHaveValue("1e-");
    expect(advanced).toBeDisabled();
    submit("Save experiment");
    expect(await screen.findByRole("alert")).toHaveTextContent("amplitude needs a finite number.");
    expect(rpc).not.toHaveBeenCalled();

    fireEvent.change(first.getByLabelText("Value"), { target: { value: "0.25" } });
    fireEvent.change(advanced, { target: { value: "{" } });
    expect(first.getByLabelText("Parameter name")).toBeDisabled();
    expect(advanced).toHaveValue("{");
    fireEvent.change(advanced, { target: { value: '{"amplitude":0.75}' } });
    expect(first.getByLabelText("Value")).toBeEnabled();
    expect(first.getByLabelText("Value")).toHaveValue("0.75");
  });

  it("adds workspace files and manual dependency paths without replacing unrelated options", async () => {
    vi.mocked(rpc).mockResolvedValueOnce(existing);
    render(<ExperimentDialog {...sharedProps} paths={[...sharedProps.paths, "routines/helpers.py"]} existing={existing}
      sourcePath="routines/kernel.py" onSaved={vi.fn()} />);
    const path = screen.getByLabelText<HTMLInputElement>("Dependency path");
    expect(Array.from(path.list!.options, option => option.value)).toContain("routines/helpers.py");
    for (const value of ["routines/helpers.py", "maps/manual source.cfg"]) {
      fireEvent.change(path, { target: { value } });
      fireEvent.click(screen.getByRole("button", { name: "Add dependency" }));
    }
    const raw = screen.getByLabelText<HTMLTextAreaElement>("Dependencies (JSON array)");
    expect(JSON.parse(raw.value)).toEqual(["external/existing file.config", "routines/helpers.py", "maps/manual source.cfg"]);
    fireEvent.change(raw, { target: { value: '["external/existing file.config", "external/metadata.dat"]' } });
    expect(screen.getByText("external/metadata.dat")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Remove dependency external/metadata.dat" }));
    submit("Save experiment");
    await waitFor(() => expect(rpc).toHaveBeenCalledWith("write_recipe", expect.objectContaining({ recipe: expect.objectContaining({
      routine: existing.recipe.routine,
    }) })));
  });

  it("validates and saves a measured drive curve without overwriting other calibrations", async () => {
    const sourcePath = "programs/circuit.pulse.json";
    const originalOptions = {
      language: "mlir", clock_ghz: 2, area_drives: {
        1: { rate_rad_per_ns: 0.46, anharmonicity_hz: -300e6 }, 2: { rate_rad_per_ns: 0.5 },
      },
    };
    const recipe: Recipe = { ...existing, recipe: { ...existing.recipe, routine: {
      kind: "visual", source: sourcePath, options: originalOptions,
    } } };
    vi.mocked(rpc).mockResolvedValueOnce(recipe);
    render(<ExperimentDialog {...sharedProps} existing={recipe} sourcePath={sourcePath} onSaved={vi.fn()}
      sourceText={JSON.stringify({ channels: [{ id: "drive", kind: "drive", carrier: 1 }] })} />);
    const samples = screen.getByLabelText("Measured samples");
    const carrier = screen.getByLabelText("Physical qudit ID");
    expect(carrier).toHaveValue("1");
    fireEvent.change(samples, { target: { value: "0, 0\n0.1, 0.2\n0.2, 0.12" } });
    expect(screen.getByText(/rates must not decrease/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Apply curve" })).toBeDisabled();
    submit("Save experiment");
    expect(await screen.findByRole("alert")).toHaveTextContent("Apply or discard");
    expect(rpc).not.toHaveBeenCalled();

    fireEvent.change(samples, { target: { value: "0, 0\n0.1, 0.08\n0.2, 0.14" } });
    fireEvent.change(screen.getByLabelText("Calibrated peak amplitude (automatic duration)"), { target: { value: "0.2" } });
    fireEvent.click(screen.getByRole("button", { name: "Apply curve" }));
    expect(screen.getByText("Rabi rate (rad/ns)")).toBeInTheDocument();
    await waitFor(() => expect(carrier).toBeEnabled());
    submit("Save experiment");
    await waitFor(() => expect(rpc).toHaveBeenCalledWith("write_recipe", expect.objectContaining({
      recipe: expect.objectContaining({ routine: expect.objectContaining({ options: { ...originalOptions, area_drives: {
        1: { ...originalOptions.area_drives[1], response_curve: [[0, 0], [0.1, 0.08], [0.2, 0.14]], peak_amplitude: 0.2 },
        2: originalOptions.area_drives[2],
      } } }) }),
    })));
  });

  it("infers an entry from the selected source while honoring independent adapter and entry changes", async () => {
    let resolveMlir: (value: unknown) => void = () => undefined;
    const mlir = new Promise(resolve => { resolveMlir = resolve; });
    vi.mocked(rpc).mockImplementation(async (method, params) => {
      if (method !== "read_file") throw new Error(method);
      if (params?.path === "routines/second.mlir") return mlir as never;
      return { text: "def helper():\n    pass\n\n@pulse.kernel(unroll_threshold=0)\ndef calibrated_pulse():\n    pass\n" } as never;
    });
    render(<ExperimentDialog {...sharedProps} paths={[...sharedProps.paths, "routines/second.mlir", "routines/third.py", "routines/last.mlir"]}
      sourcePath="routines/first.py" sourceText="def first():\n    pass\n" onSaved={vi.fn()} />);
    const source = screen.getByLabelText("Routine source");
    const adapter = screen.getByLabelText("Routine adapter");
    const entry = screen.getByLabelText("Entry point");
    expect(entry).toHaveValue("first");
    fireEvent.change(source, { target: { value: "routines/second.mlir" } });
    expect(adapter).toHaveValue("mlir");
    expect(screen.getByRole("button", { name: "Create experiment" })).toBeDisabled();
    fireEvent.change(source, { target: { value: "routines/third.py" } });
    await waitFor(() => expect(entry).toHaveValue("calibrated_pulse"));
    await act(async () => resolveMlir({ text: "func.func @auxiliary() { return }" }));
    expect(entry).toHaveValue("calibrated_pulse");
    expect(adapter).toHaveValue("python");

    fireEvent.change(entry, { target: { value: "my_entry" } });
    fireEvent.change(source, { target: { value: "routines/last.mlir" } });
    expect(adapter).toHaveValue("mlir");
    expect(entry).toHaveValue("my_entry");
    fireEvent.change(adapter, { target: { value: "command" } });
    fireEvent.change(source, { target: { value: "routines/third.py" } });
    expect(adapter).toHaveValue("command");
    expect(entry).toHaveValue("my_entry");
  });

  it("writes a classical reply table and rejects duplicate inputs", async () => {
    const sourcePath = "programs/wait.mlir";
    const recipe: Recipe = { ...existing, recipe: { ...existing.recipe, routine: {
      kind: "mlir", source: sourcePath, entry: "main",
      options: { classical_handlers: { delay: { kind: "identity" }, invert: { kind: "not_bit" } } },
    } } };
    vi.mocked(rpc).mockResolvedValueOnce(recipe);
    render(<ExperimentDialog {...sharedProps} existing={recipe} sourcePath={sourcePath} onSaved={vi.fn()} />);
    fireEvent.change(screen.getByLabelText("Response for delay"), { target: { value: "lookup" } });
    fireEvent.change(screen.getByLabelText("Input 1 for delay"), { target: { value: "4" } });
    fireEvent.change(screen.getByLabelText("Reply 1 for delay"), { target: { value: "16" } });
    fireEvent.click(screen.getByRole("button", { name: "Add reply for delay" }));
    fireEvent.change(screen.getByLabelText("Input 2 for delay"), { target: { value: "4" } });
    submit("Save experiment");
    expect(await screen.findByRole("alert")).toHaveTextContent("distinct inputs");
    expect(rpc).not.toHaveBeenCalled();

    fireEvent.change(screen.getByLabelText("Input 2 for delay"), { target: { value: "16" } });
    fireEvent.change(screen.getByLabelText("Reply 2 for delay"), { target: { value: "4" } });
    submit("Save experiment");
    await waitFor(() => expect(rpc).toHaveBeenCalledWith("write_recipe", expect.objectContaining({
      recipe: expect.objectContaining({ routine: expect.objectContaining({ options: {
        classical_handlers: { delay: { kind: "lookup", values: [[4, 16], [16, 4]] }, invert: { kind: "not_bit" } },
      } }) }),
    })));
  });
});
afterAll(() => {
  HTMLDialogElement.prototype.showModal = originalModal;
  HTMLDialogElement.prototype.close = originalClose;
});
beforeEach(() => {
  runtime.browser = false;
  vi.mocked(rpc).mockReset();
});

function submit(label: string) {
  const submitter = screen.getByRole<HTMLButtonElement>("button", { name: label });
  fireEvent(submitter.form!, new SubmitEvent("submit", { bubbles: true, cancelable: true, submitter }));
}

it("creates and opens a blank file using the typed filename", async () => {
  const file = { path: "routines/custom.mlir", text: "", revision: "saved" };
  vi.mocked(rpc).mockResolvedValueOnce(file);
  const onCreated = vi.fn();
  render(<NewSourceDialog close={vi.fn()} onCreated={onCreated} />);
  const dialog = screen.getByRole("dialog", { name: "New file" });
  expect(within(dialog).queryByRole("combobox")).not.toBeInTheDocument();
  fireEvent.change(within(dialog).getByLabelText("Project-relative source path"), { target: { value: file.path } });
  submit("Create file");
  await waitFor(() => expect(onCreated).toHaveBeenCalledWith(file));
  expect(rpc).toHaveBeenCalledWith("create_file", { path: file.path, text: "" });
});

it("saves the complete recorded MLIR as an editable project source", async () => {
  const recorded = { path: "routines/scheduled-feedback.mlir", text: "// original output\nmodule {\n}\n" };
  const created = { ...recorded, revision: "saved" };
  vi.mocked(rpc).mockResolvedValueOnce(created);
  const onCreated = vi.fn();
  render(<NewSourceDialog recorded={recorded} close={vi.fn()} onCreated={onCreated} />);
  expect(screen.getByLabelText("Project-relative source path")).toHaveValue(recorded.path);
  submit("Save MLIR source");
  await waitFor(() => expect(onCreated).toHaveBeenCalledWith(created));
  expect(rpc).toHaveBeenCalledWith("create_file", recorded);
});

describe("project target profiles in the experiment dialog", () => {
  it.each([
    { options: { simulation: { seed: 7, branches: "sampled" } }, expected: 7 },
    { options: { seed: 0, simulation: { seed: 7, branches: "sampled" } }, expected: 0 },
  ])("shows browser shot seed $expected and clears both seed settings on save", async ({ options, expected }) => {
    runtime.browser = true;
    const source = "routines/feedback.mlir";
    const existing: Recipe = {
      path: "experiments/existing.lab.json", revision: "pinned-revision", text: "",
      recipe: { version: 1, name: "Feedback", target: "q0", axes: [], shots: 8,
        routine: { source, kind: "mlir", entry: "main", options } },
    };
    vi.mocked(rpc).mockResolvedValueOnce(existing);
    render(<ExperimentDialog {...sharedProps} existing={existing} sourcePath={source} onSaved={vi.fn()} />);
    const seed = screen.getByLabelText("Shot seed");
    const advanced = screen.getByLabelText<HTMLTextAreaElement>("Routine options (JSON object)");
    expect(seed).toHaveValue(expected);
    fireEvent.change(seed, { target: { value: "13" } });
    expect(JSON.parse(advanced.value)).toEqual({ seed: 13, simulation: { branches: "sampled" } });
    fireEvent.change(seed, { target: { value: "" } });
    expect(seed).toHaveValue(null);
    submit("Save experiment");
    await waitFor(() => expect(rpc).toHaveBeenCalledWith("write_recipe", expect.objectContaining({
      recipe: expect.objectContaining({ routine: expect.objectContaining({
        options: { simulation: { branches: "sampled" } },
      }) }),
    })));
  });

  it("edits Python simulator options without discarding other setup", async () => {
    const source = "routines/feedback.py";
    const options = { simulation: { dt_ns: 0.025, seed: 7, iq: true, readout: "ideal" } };
    const existing: Recipe = {
      path: "experiments/existing.lab.json", revision: "pinned-revision", text: "",
      recipe: { version: 1, name: "Feedback", target: "q0", axes: [], routine: {
        source, kind: "python", entry: "feedback", options,
      } },
    };
    vi.mocked(rpc).mockResolvedValueOnce(existing);
    render(<ExperimentDialog {...sharedProps} existing={existing} sourcePath={source} onSaved={vi.fn()} />);
    const step = screen.getByLabelText("Maximum integration step (ns)");
    const seed = screen.getByLabelText("Shot seed");
    expect(step).toHaveValue(0.025);
    expect(seed).toHaveValue(7);
    fireEvent.change(step, { target: { value: "0" } });
    submit("Save experiment");
    expect(await screen.findByRole("alert")).toHaveTextContent("integration step must be finite and positive");
    expect(rpc).not.toHaveBeenCalled();

    fireEvent.change(step, { target: { value: "0.05" } });
    fireEvent.change(seed, { target: { value: "13" } });
    fireEvent.change(screen.getByLabelText("Readout branch coverage"), { target: { value: "sampled" } });
    fireEvent.click(screen.getByRole("checkbox", { name: "Record final density matrix" }));
    submit("Save experiment");
    await waitFor(() => expect(rpc).toHaveBeenCalledWith("write_recipe", expect.objectContaining({
      recipe: expect.objectContaining({ routine: expect.objectContaining({ options: {
        simulation: { iq: true, readout: "ideal", dt_ns: 0.05, seed: 13, branches: "sampled", record_density_matrix: true },
      } }) }),
    })));
  });

  it("toggles direct C ABI density capture while retaining simulator options", () => {
    const existing: Recipe = {
      path: "experiments/existing.lab.json", revision: "pinned-revision", text: "",
      recipe: { version: 1, name: "Coherence", target: "q0", axes: [], routine: {
        source: "routines/coherence.mlir", kind: "mlir", entry: "main",
        options: { simulation: { backend: "cpu", branches: "all" } },
      } },
    };
    render(<ExperimentDialog {...sharedProps} existing={existing} sourcePath="routines/coherence.mlir" onSaved={vi.fn()} />);
    const toggle = screen.getByRole("checkbox", { name: "Record final density matrix" });
    const options = screen.getByLabelText<HTMLTextAreaElement>("Routine options (JSON object)");
    expect(toggle).not.toBeChecked();
    fireEvent.click(toggle);
    expect(JSON.parse(options.value).simulation).toEqual({ backend: "cpu", branches: "all", record_density_matrix: true });
    fireEvent.click(toggle);
    expect(JSON.parse(options.value).simulation).toEqual({ backend: "cpu", branches: "all" });
  });

  it("toggles simulator I/Q capture without changing other SDK simulation options", () => {
    const existing: Recipe = {
      path: "experiments/existing.lab.json", revision: "pinned-revision", text: "",
      recipe: { version: 1, name: "Readout", target: "q0", axes: [], routine: {
        source: "routines/readout.py", kind: "python", entry: "readout",
        options: { system_file: "targets/known.system.json", simulation: { seed: 7, dt_ns: 0.05 } },
      } },
    };
    render(<ExperimentDialog {...sharedProps} existing={existing} sourcePath="routines/readout.py" onSaved={vi.fn()} />);
    const toggle = screen.getByRole("checkbox", { name: "Record simulated I/Q samples" });
    const options = screen.getByLabelText<HTMLTextAreaElement>("Routine options (JSON object)");
    fireEvent.click(toggle);
    expect(JSON.parse(options.value).simulation).toEqual({ seed: 7, dt_ns: 0.05, iq: true });
    fireEvent.click(toggle);
    expect(JSON.parse(options.value).simulation).toEqual({ seed: 7, dt_ns: 0.05 });
  });

  it("saves visually authored simulation couplings with the existing routine options", async () => {
    const existing: Recipe = {
      path: "experiments/existing.lab.json", revision: "pinned-revision", text: "",
      recipe: { version: 1, name: "Coupled pair", target: "coupled", axes: [], routine: {
        source: "routines/pair.mlir", kind: "mlir", entry: "main", options: { modes: [2, 5], dt_ns: 0.1 },
      } },
    };
    vi.mocked(rpc).mockResolvedValueOnce(existing);
    render(<ExperimentDialog {...sharedProps} existing={existing} sourcePath="routines/pair.mlir" onSaved={vi.fn()} />);
    fireEvent.click(screen.getByText("Simulator interactions"));
    fireEvent.click(screen.getByRole("button", { name: "Add exchange coupling" }));
    const exchange = within(screen.getByRole("group", { name: "Exchange coupling 1" }));
    expect(exchange.getByLabelText("First qudit")).toHaveValue(2);
    expect(exchange.getByLabelText("Second qudit")).toHaveValue(5);
    fireEvent.change(exchange.getByLabelText("Exchange strength (Hz)"), { target: { value: "5e6" } });
    fireEvent.click(screen.getByRole("button", { name: "Add static zz" }));
    const zz = within(screen.getByRole("group", { name: "Static ZZ 1" }));
    fireEvent.change(zz.getByLabelText("ZZ rate (Hz)"), { target: { value: "7e5" } });
    fireEvent.click(zz.getByLabelText("Select a specific level pair"));
    fireEvent.change(zz.getByLabelText("Second level"), { target: { value: "2" } });
    submit("Save experiment");
    await waitFor(() => expect(rpc).toHaveBeenCalledWith("write_recipe", expect.objectContaining({ recipe: expect.objectContaining({
      routine: expect.objectContaining({ options: {
        modes: [2, 5], dt_ns: 0.1, exchange_couplings: [{ carriers: [2, 5], strength_hz: 5e6 }],
        static_zz: [{ carriers: [2, 5], rate_hz: 7e5, levels: [1, 2] }],
      } }),
    }) })));
  });

  it("selects compact controller output while preserving its sample rate", () => {
    const existing: Recipe = {
      path: "experiments/existing.lab.json", revision: "pinned-revision", text: "",
      recipe: { version: 1, name: "Existing", target: "q0", axes: [], routine: {
        source: "routines/kernel.py", kind: "python", entry: "kernel",
        options: { controller: { controller: 3, sample_rate_ghz: 4 } },
      } },
    };
    render(<ExperimentDialog {...sharedProps} existing={existing} sourcePath="routines/kernel.py" onSaved={vi.fn()} />);
    fireEvent.click(screen.getByText("Bindings, sweep axes, and adapter options"));
    const format = screen.getByLabelText("Controller format");
    const partition = screen.getByLabelText("Controller partition");
    const options = screen.getByLabelText<HTMLTextAreaElement>("Routine options (JSON object)");
    expect(format).toHaveValue("1");
    expect(partition).toHaveValue(3);
    fireEvent.change(format, { target: { value: "2" } });
    expect(partition).toBeDisabled();
    expect(JSON.parse(options.value).controller).toEqual({ version: 2, sample_rate_ghz: 4 });
    expect(screen.getByText("Format v2 requires one controller on the program clock without line delays.")).toBeVisible();
    const exportController = screen.getByLabelText("Export controller program");
    expect(exportController).toBeChecked();
    fireEvent.click(exportController);
    expect(format).toBeDisabled();
    expect(JSON.parse(options.value).controller_export).toBe(false);
    fireEvent.click(exportController);
    expect(format).toBeEnabled();
    expect(JSON.parse(options.value).controller_export).toBeUndefined();
    fireEvent.change(format, { target: { value: "1" } });
    expect(partition).toBeEnabled();
    expect(JSON.parse(options.value).controller).toEqual({ version: 1, sample_rate_ghz: 4 });
  });

  it("edits the same options in either view and saves existing recipes with their revision", async () => {
    const existing: Recipe = {
      path: "experiments/existing.lab.json", revision: "pinned-revision", text: "",
      recipe: { version: 1, name: "Existing", target: "q0", axes: [], routine: {
        source: "routines/kernel.py", kind: "python", entry: "kernel", options: {
          system_file: "external/old system.profile", nested: { fanout: 4 },
        },
      } },
    };
    const onSaved = vi.fn();
    vi.mocked(rpc).mockResolvedValueOnce({ point_count: 1 }).mockResolvedValueOnce(existing);
    render(<ExperimentDialog {...sharedProps} existing={existing} sourcePath="routines/kernel.py" onSaved={onSaved} />);

    const system = screen.getByLabelText<HTMLInputElement>("System file");
    expect(system).toHaveValue("external/old system.profile");
    expect(Array.from(system.list!.options, option => option.value)).toEqual(["targets/known.system.json", "targets/known.target.json"]);
    fireEvent.change(system, { target: { value: "external/new system.profile" } });

    const advanced = screen.getByLabelText<HTMLTextAreaElement>("Routine options (JSON object)");
    expect(JSON.parse(advanced.value)).toEqual({
      system_file: "external/new system.profile", nested: { fanout: 4 },
    });
    const nextOptions = { ...JSON.parse(advanced.value), controller: { sample_rate_ghz: 2, controller: 1 } };
    fireEvent.change(advanced, { target: { value: JSON.stringify(nextOptions) } });
    const partition = screen.getByLabelText("Controller partition");
    expect(partition).toHaveValue(1);
    fireEvent.change(partition, { target: { value: "0" } });
    nextOptions.controller.controller = 0;
    expect(JSON.parse(advanced.value).controller).toEqual(nextOptions.controller);
    expect(screen.getByLabelText("System file")).toHaveValue("external/new system.profile");

    submit("Validate recipe");
    await screen.findByText("1 planned point.");
    expect(rpc).toHaveBeenNthCalledWith(1, "validate", { recipe: expect.objectContaining({
      routine: expect.objectContaining({ kind: "python", options: nextOptions }),
    }) });
    submit("Save experiment");
    await waitFor(() => expect(onSaved).toHaveBeenCalledWith(existing));
    expect(rpc).toHaveBeenNthCalledWith(2, "write_recipe", {
      path: existing.path, revision: existing.revision, recipe: expect.objectContaining({
        routine: expect.objectContaining({ kind: "python", options: nextOptions }),
      }),
    });
  });

  it("preserves profile paths while switching a visual compiler or repairing advanced JSON", () => {
    render(<ExperimentDialog {...sharedProps} sourcePath="programs/circuit.pulse.json" onSaved={vi.fn()}
      generated={{ path: "programs/circuit.pulse.json", language: "python", routine_options: { system_file: "external/device.config" } }} />);
    const compiler = screen.getByLabelText("Pulse graph compiler adapter");
    const advanced = screen.getByLabelText<HTMLTextAreaElement>("Routine options (JSON object)");
    expect(compiler).toHaveValue("python");
    expect(screen.getByLabelText("System file")).toHaveValue("external/device.config");
    expect(Array.from((compiler as HTMLSelectElement).options, option => option.value)).toEqual(["", "mlir", "python"]);
    fireEvent.change(compiler, { target: { value: "mlir" } });
    fireEvent.change(screen.getByLabelText("Target profile"), { target: { value: "external/device-target.config" } });
    fireEvent.change(compiler, { target: { value: "python" } });
    expect(screen.queryByLabelText("Target profile")).not.toBeInTheDocument();
    expect(JSON.parse(advanced.value)).toEqual({ language: "python", system_file: "external/device.config", target_profile: "external/device-target.config" });
    expect(screen.getByLabelText("System file")).toHaveValue("external/device.config");
    const valid = advanced.value;
    fireEvent.change(advanced, { target: { value: "{" } });
    expect(screen.getByLabelText("System file")).toBeDisabled();
    expect(advanced).toHaveValue("{");
    fireEvent.change(advanced, { target: { value: valid } });
    expect(screen.getByLabelText("System file")).toHaveValue("external/device.config");
    fireEvent.change(compiler, { target: { value: "mlir" } });
    expect(screen.getByLabelText("Target profile")).toHaveValue("external/device-target.config");
  });
});
