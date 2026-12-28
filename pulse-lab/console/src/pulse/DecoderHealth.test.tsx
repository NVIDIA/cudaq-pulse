// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { Link, MemoryRouter, Route, Routes } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import RecordedController from "../components/controller/ControllerTab";
import type { RecordedRun } from "../components/controller/recordedTypes";
import DecoderHealth from "./DecoderHealth";
import { rpc } from "./rpc";

vi.mock("./rpc", () => ({ rpc: vi.fn(), scopedUrl: (path: string) => path }));
const runtime = vi.hoisted(() => ({ browser: false }));
vi.mock("./runtimeMode", () => ({ get browserRuntime() { return runtime.browser; } }));
beforeEach(() => {
  runtime.browser = false;
  vi.mocked(rpc).mockReset();
});

function open(route = "/qec", starter?: string) {
  render(<MemoryRouter initialEntries={[route]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
    <DecoderHealth starter={starter} />
    <Link to="/qec">Open default QEC view</Link>
  </MemoryRouter>);
}

describe("Decoder health workspace", () => {
  it.each([
    { label: "browser simulation", browser: true, mode: "simulator", matrix: false },
    { label: "native SDK simulation", browser: false, mode: "simulator", matrix: true },
    { label: "desktop hardware adapter", browser: false, mode: "hardware", matrix: false },
  ])("links retained shots to the captured mapping for a $label", async ({ browser, mode, matrix }) => {
    runtime.browser = browser;
    const code = {
      version: 1, name: "Recorded phase checks", qubits: 2, memory_basis: "X",
      checks: [{ id: "X01", basis: "X", support: [0, 1] }], logical: { X: [0], Z: [0, 1] },
    };
    const bindings = [0, 1].map(round => ({ readout: 0, qudit: 2, iteration: [round] }));
    const measurements = bindings.map((binding, index) => ({ ...binding, start_ns: index * 2, end_ns: index * 2 + 1 }));
    const records = [[0, 1], [1, 1], [-1, 0]];
    const run = {
      id: "recorded-shots", status: "succeeded", action: "run", recipe_path: "experiments/phase.lab.json",
      recipe: { routine: { options: { qec_readouts: {
        version: 1, code, rounds: bindings.map(binding => ({ X01: binding })),
      } } } },
      execution: { mode }, results: [{ index: 0 }, { index: 1 }],
    };
    let finishDiagnostics = () => {};
    const diagnosticsReady = new Promise<void>(resolve => { finishDiagnostics = resolve; });
    vi.mocked(rpc).mockImplementation(async (method, params) => {
      if (method === "list_runs") return [run] as never;
      if (method === "get_run") return run as never;
      if (method === "get_point") return {
        index: params?.index, artifacts: params?.index === 1 ? { shot_records: {}, decoder_diagnostics: {} } : {},
        ...(matrix && params?.index === 1 ? { measurements } : {}),
      } as never;
      if (method === "read_artifact" && params?.name === "decoder_diagnostics") {
        await diagnosticsReady;
        return { encoding: "utf-8", text: JSON.stringify({ version: 1, decoder: "Recorded decoder", status: "Available" }) } as never;
      }
      if (method === "read_artifact") return {
        encoding: "utf-8", text: JSON.stringify(matrix ? records : { measurements, records }),
      } as never;
      throw new Error(method);
    });
    open("/qec?run=recorded-shots&point=1");
    expect(await screen.findByText("Recorded phase checks · 2 complete binary shots · 1 skipped or nonbinary")).toBeInTheDocument();
    const cells = () => within(screen.getByRole("table", { name: "Recorded QEC detector changes" }))
      .getAllByRole("cell").map(cell => cell.textContent);
    expect(cells()).toEqual(["0", "1", "1", "1"]);
    expect(rpc).toHaveBeenCalledWith("read_artifact", { id: run.id, name: "shot_records", index: 1 });
    fireEvent.change(screen.getByRole("spinbutton", { name: "Recorded shot" }), { target: { value: "3" } });
    expect(cells()).toEqual(["Skipped", "0", "—", "1"]);
    finishDiagnostics();
    await screen.findByText("Recorded decoder");
    expect(cells()).toEqual(["Skipped", "0", "—", "1"]);

    fireEvent.change(screen.getByRole("combobox", { name: "Point" }), { target: { value: "0" } });
    expect(await screen.findByText("This point has no retained shot records.")).toBeInTheDocument();
    expect(screen.queryByRole("table", { name: "Recorded QEC detector changes" })).not.toBeInTheDocument();
    expect(rpc).not.toHaveBeenCalledWith("read_artifact", { id: run.id, name: "shot_records", index: 0 });
  });

  it.each([
    { label: "browser simulation", browser: true, mode: "simulator", backend: "simulator" },
    { label: "desktop hardware adapter", browser: false, mode: "hardware", backend: "hardware:partner" },
  ])("authors revision-checked mappings for a $label", async ({ browser, mode, backend }) => {
    runtime.browser = browser;
    const code = {
      version: 1, name: "Phase checks", qubits: 2, memory_basis: "X",
      checks: [{ id: "X01", basis: "X", support: [0, 1] }], logical: { X: [0], Z: [0, 1] },
    };
    const path = "experiments/mapping.lab.json";
    const source = "routines/mapping.mlir";
    const recipe = {
      name: "Phase memory", target: "device", backend, shots: 16, axes: [],
      routine: { kind: "mlir", source, entry: "main", options: { clock_ghz: 1 } },
    };
    const run = {
      id: "mapping-run", status: "succeeded", action: "run", recipe, recipe_path: path, source_revision: "source",
      execution: { mode, backend }, results: [{ index: 0 }],
    };
    const identities = [0, 1].map(readout => ({ readout, qudit: 2, iteration: [] }));
    const measurements = identities.map((identity, index) => ({ ...identity, start_ns: index * 2, end_ns: index * 2 + 1 }));
    let revision = "initial";
    vi.mocked(rpc).mockImplementation(async (method, params) => {
      if (method === "list_runs") return [run] as never;
      if (method === "get_run") return run as never;
      if (method === "get_point") return { index: 0, measurements, artifacts: { shot_records: {} } } as never;
      if (method === "read_file") return (params?.path === source
        ? { revision: "source" } : { text: JSON.stringify(code) }) as never;
      if (method === "read_recipe") return {
        path, revision, recipe: { ...recipe, name: revision === "initial" ? recipe.name : "Renamed phase memory" },
      } as never;
      if (method === "read_artifact") return {
        encoding: "utf-8", text: JSON.stringify(browser ? { measurements, records: [[0, 1]] } : [[0, 1]]),
      } as never;
      if (method === "write_recipe") {
        if (params?.revision !== revision) throw Object.assign(new Error("The experiment changed."), { code: "conflict" });
        return { path, revision: "mapped", recipe: params.recipe } as never;
      }
      throw new Error(method);
    });

    open("/qec?run=mapping-run&point=0");
    fireEvent.click(await screen.findByText("Map recorded readouts"));
    const round1 = await screen.findByRole("combobox", { name: "Round 1, check X01 readout" });
    expect(round1).toHaveValue("");
    const save = screen.getByRole("button", { name: "Save readout mapping" });
    expect(save).toBeDisabled();
    fireEvent.change(round1, { target: { value: "0" } });
    fireEvent.change(screen.getByRole("combobox", { name: "Mapping round" }), { target: { value: "1" } });
    const round2 = screen.getByRole("combobox", { name: "Round 2, check X01 readout" });
    expect(round2).toHaveValue("");
    expect(within(round2).getByRole("option", { name: /Readout 0/ })).toBeDisabled();
    fireEvent.change(round2, { target: { value: "1" } });
    revision = "new";
    fireEvent.click(save);
    expect(await screen.findByRole("alert")).toHaveTextContent("The experiment changed.");
    fireEvent.click(screen.getByRole("button", { name: "Reload working experiment" }));
    await screen.findByText("Phase checks · Renamed phase memory");
    expect(round2).toHaveValue("1");
    fireEvent.click(save);
    expect(await screen.findByRole("link", { name: "Open saved experiment in Run" }))
      .toHaveAttribute("href", "/run?recipe=experiments%2Fmapping.lab.json");
    expect(rpc).toHaveBeenCalledWith("write_recipe", {
      path, revision: "new", recipe: {
        ...recipe, name: "Renamed phase memory", routine: { ...recipe.routine, options: {
          ...recipe.routine.options, qec_readouts: { version: 1, code, rounds: identities.map(identity => ({ X01: identity })) },
        } },
      },
    });
    expect(screen.queryByRole("table", { name: "Recorded QEC detector changes" })).not.toBeInTheDocument();
    expect(rpc).not.toHaveBeenCalledWith("submit", expect.anything());
  });

  it("opens the requested recorded point, shows diagnostics, and clears them when changing points", async () => {
    const run = {
      id: "recorded-decoder-run", action: "run", status: "succeeded",
      decoder_point: 0,
      recipe: { name: "Decoder sweep", target: "surface-code-lab", routine: { source: "routines/decode.py" } },
      execution: { mode: "simulator", backend: "simulator" },
      results: [{ index: 0, display_point: { round: 1 } }, { index: 1, display_point: { round: 2 } }],
    };
    vi.mocked(rpc).mockImplementation(async (method, params) => {
      if (method === "list_runs") return [run] as never;
      if (method === "get_run") return run as never;
      if (method === "get_point") {
        if (params?.index === 0) return { index: 0, metrics: { population: 0.5 }, artifacts: {} } as never;
        return { index: 1, metrics: { decoder_rounds: 30 }, artifacts: { decoder_diagnostics: {}, scheduled_mlir: {} } } as never;
      }
      if (method === "read_artifact") return { encoding: "utf-8", text: JSON.stringify({
        version: 1, decoder: "surface_decoder", status: "Completed",
        calls: [
          { function: "surface_decoder", latency_ns: 12, deadline_ns: 10, in_time: false, syndrome: [1, 0] },
          { function: "surface_decoder", latency_ns: 8, deadline_ns: 10, in_time: true, answer: [1] },
        ],
      }) } as never;
      throw new Error(method);
    });
    open("/qec?run=recorded-decoder-run&point=1", "transmons");
    expect(await screen.findByText("1 on time · 1 late")).toBeInTheDocument();
    expect(screen.getByText("10 ns")).toBeInTheDocument();
    expect(screen.getByText("decoder_rounds")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Decoder telemetry · decoder_diagnostics" }))
      .toHaveAttribute("href", "/artifact?id=recorded-decoder-run&name=decoder_diagnostics&index=1");
    expect(screen.getByRole("link", { name: "Inspect recorded point" }))
      .toHaveAttribute("href", "/run?run=recorded-decoder-run&point=1&view=measurements#measurements");
    expect(screen.queryByRole("region", { name: "Simulated detector examples" })).not.toBeInTheDocument();
    expect(rpc).toHaveBeenCalledWith("read_artifact", { id: run.id, name: "decoder_diagnostics", index: 1 });
    fireEvent.click(screen.getByRole("link", { name: "Show QEC simulation" }));
    expect(screen.getByRole("region", { name: "Simulated detector examples" })).toBeVisible();
    expect(screen.getByRole("combobox", { name: "Point" })).toHaveValue("1");
    fireEvent.change(screen.getByRole("combobox", { name: "Point" }), { target: { value: "0" } });
    expect(await screen.findByText("This point contains no named decoder feedback or decoder metrics.")).toBeInTheDocument();
    expect(screen.getByRole("region", { name: "Simulated detector examples" })).toBeVisible();
    expect(screen.queryByText("1 on time · 1 late")).not.toBeInTheDocument();
    expect(screen.queryByText("decoder_rounds")).not.toBeInTheDocument();
  });

  it("links the retained hardware readout point from Run to QEC and back", async () => {
    const run: RecordedRun = {
      id: "partner-run", action: "run", status: "succeeded", recipe_path: "experiments/partners.lab.json",
      execution: { mode: "hardware", backend: "hardware:partner" }, results: [{ index: 3 }, { index: 7 }],
    };
    vi.mocked(rpc).mockImplementation(async (method, params) => {
      if (method === "list_runs") return [run] as never;
      if (method === "get_run") return run as never;
      if (method === "get_point") {
        return { index: params?.index, artifacts: params?.index === 7 ? { shot_records: {} } : {} } as never;
      }
      throw new Error(method);
    });
    vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
    try {
      render(<MemoryRouter initialEntries={["/run?recipe=experiments%2Fworking.lab.json&run=partner-run&point=3"]}
        future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
        <Routes>
          <Route path="/run" element={<RecordedController run={run} runs={[run]} loading={false} selectRun={vi.fn()} refresh={vi.fn()} />} />
          <Route path="/qec" element={<DecoderHealth />} />
        </Routes>
      </MemoryRouter>);
      const picker = screen.getByRole("combobox", { name: "Recorded point" });
      await waitFor(() => expect(rpc).toHaveBeenCalledWith("get_point", { id: run.id, index: 3 }));
      expect(screen.queryByRole("link", { name: "Inspect in QEC" })).not.toBeInTheDocument();
      fireEvent.change(picker, { target: { value: "7" } });
      const openQec = await screen.findByRole("link", { name: "Inspect in QEC" });
      expect(openQec).toHaveAttribute("href", "/qec?run=partner-run&point=7&working_recipe=experiments%2Fworking.lab.json#decoder");
      fireEvent.click(openQec);
      expect(await screen.findByText("Hardware recording")).toBeInTheDocument();
      expect(screen.getByRole("combobox", { name: "Point" })).toHaveValue("7");
      expect(await screen.findByRole("link", { name: "Map this point’s readouts" })).toHaveAttribute(
        "href", "/qec?run=partner-run&point=7&working_recipe=experiments%2Fworking.lab.json#qec-readout-mapping",
      );
      expect(screen.getByRole("link", { name: "Inspect recorded point" })).toHaveAttribute(
        "href", "/run?run=partner-run&point=7&view=measurements&recipe=experiments%2Fworking.lab.json#measurements",
      );
      fireEvent.click(screen.getByText("Set up a decoder or check code"));
      expect(screen.getByRole("link", { name: "Control electronics" })).toHaveAttribute("href", "/device#control-composition");
      expect(screen.getByRole("link", { name: "hardware adapter" })).toHaveAttribute("href", "/device#adapters");
      expect(rpc).not.toHaveBeenCalledWith("submit", expect.anything());
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("shows the project empty state and excludes compile jobs from the selector", async () => {
    vi.mocked(rpc).mockImplementation(async method => {
      if (method === "list_runs") return [{ id: "compile", action: "compile", status: "succeeded" }] as never;
      throw new Error(method);
    });
    open();
    expect(await screen.findByText("No experiment runs are recorded in this project.")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Open Run" })).toHaveAttribute("href", "/run#run");
    expect(screen.getByRole("combobox", { name: "Run" })).toBeDisabled();
    await waitFor(() => expect(screen.queryByText("Loading recorded decoder data…")).not.toBeInTheDocument());
  });

  it.each([
    ["transmons", "Rotated surface code", "Z1"], ["neutral-atoms", "Steane [[7,1,3]] code", "X1"],
    ["cat-qubits", "X-basis repetition checks", "X1"],
  ])("keeps simulated %s detectors available when inspecting an unrelated run", async (starter, name, check) => {
    const run = {
      id: "ordinary-run", action: "run", status: "succeeded", decoder_point: null,
      recipe: { name: "Ordinary pulse run" }, results: [{ index: 0 }, { index: 1 }],
    };
    vi.mocked(rpc).mockImplementation(async (method, params) => {
      if (method === "read_file") throw { code: "not_found" };
      if (method === "list_runs") return [run] as never;
      if (method === "get_run") return run as never;
      if (method === "get_point") return { index: params?.index, artifacts: {} } as never;
      throw new Error(method);
    });
    open("/qec", starter);
    const examples = screen.getByRole("region", { name: "Simulated detector examples" });
    const panel = within(examples);
    expect(panel.getByText(name)).toBeInTheDocument();
    expect(panel.getByRole("status")).toHaveTextContent("2 detector events");
    fireEvent.click(panel.getByRole("button", { name: `Select check ${check} on diagram` }));
    expect(panel.getByRole("button", { name: `Inspect check ${check}` })).toHaveAttribute("aria-pressed", "true");
    expect(panel.getByText("0 ⊕ 1 = 1")).toBeInTheDocument();
    fireEvent.click(panel.getByRole("button", { name: "Round 3" }));
    expect(panel.getByRole("status")).toHaveTextContent("1 detector event");
    const picker = screen.getByRole("combobox", { name: "Run" });
    await waitFor(() => expect(picker).toBeEnabled());
    expect(picker).toHaveValue("");
    expect(rpc).not.toHaveBeenCalledWith("get_run", expect.anything());
    fireEvent.change(picker, { target: { value: run.id } });
    const point = screen.getByRole("combobox", { name: "Point" });
    await waitFor(() => expect(point).toHaveValue("0"));
    fireEvent.change(point, { target: { value: "1" } });
    await waitFor(() => expect(rpc).toHaveBeenCalledWith("get_point", { id: run.id, index: 1 }));
    expect(examples).toBeVisible();
    expect(panel.getByRole("status")).toHaveTextContent("1 detector event");
    expect(screen.getByRole("region", { name: "QEC memory simulation" })).toBeVisible();
  });

  it("prefers recorded command evidence and selects its first diagnostic point", async () => {
    const runs = [
      { id: "fresh-other", action: "run", status: "succeeded", decoder_point: null },
      { id: "native-configured", action: "run", status: "succeeded", decoder_point: null,
        recipe: { routine: { options: { classical_handlers: { surface_decoder: {} } } } } },
      { id: "command-evidence", action: "run", status: "succeeded", decoder_point: 1,
        recipe: { name: "External evidence", routine: { kind: "command" } }, results: [{ index: 0 }, { index: 1 }] },
    ];
    vi.mocked(rpc).mockImplementation(async (method) => {
      if (method === "list_runs") return runs as never;
      if (method === "get_run") return runs[2] as never;
      if (method === "get_point") return { index: 1, artifacts: { "external.decoder_telemetry.json": {} } } as never;
      if (method === "read_artifact") return { encoding: "utf-8", text: JSON.stringify({ version: 1, decoder: "Command decoder", status: "Recorded" }) } as never;
      throw new Error(method);
    });
    open();
    expect(await screen.findByText("Command decoder")).toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: "Run" })).toHaveValue("command-evidence");
    expect(screen.getByRole("combobox", { name: "Point" })).toHaveValue("1");
    expect(rpc).toHaveBeenCalledWith("list_runs", { decoder_discovery: true });
    expect(rpc).toHaveBeenCalledWith("get_point", { id: "command-evidence", index: 1 });
    expect(rpc).not.toHaveBeenCalledWith("get_run", { id: "native-configured" });
    expect(rpc).not.toHaveBeenCalledWith("get_run", { id: "fresh-other" });
  });

  it("reads a run-wide adapter artifact from its own scope alongside explicit point artifacts", async () => {
    const run = {
      id: "hardware-evidence", action: "run", status: "succeeded", decoder_point: 0,
      execution: { mode: "hardware", backend: "hardware:mock" }, results: [{ index: 0 }, { index: 1 }],
      artifacts: { qec_telemetry: {} },
    };
    vi.mocked(rpc).mockImplementation(async method => {
      if (method === "list_runs") return [run] as never;
      if (method === "get_run") return run as never;
      if (method === "get_point") return { index: 1, artifacts: { execution_notes: {} }, metrics: { decoder_rounds: 10 } } as never;
      if (method === "read_artifact") return { encoding: "utf-8", text: JSON.stringify({
        version: 1, decoder: "Hardware decoder", status: "Recorded", metrics: { decoder_rounds: 40 },
      }) } as never;
      throw new Error(method);
    });
    open("/qec?run=hardware-evidence&point=1");
    expect(await screen.findByText("Run-wide telemetry")).toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: "Point" })).toHaveValue("1");
    expect(rpc).toHaveBeenCalledWith("read_artifact", { id: "hardware-evidence", name: "qec_telemetry" });
    expect(screen.getByRole("link", { name: "Run telemetry · qec_telemetry" }))
      .toHaveAttribute("href", "/artifact?id=hardware-evidence&name=qec_telemetry");
    expect(screen.getByRole("link", { name: "execution_notes" }))
      .toHaveAttribute("href", "/artifact?id=hardware-evidence&name=execution_notes&index=1");
    expect(screen.getByText("10")).toBeInTheDocument();
    expect(screen.queryByText("40")).not.toBeInTheDocument();
  });
});

it("keeps the memory simulation settings while inspecting recorded decoder evidence", async () => {
  const run = { id: "memory-recorded", action: "run", status: "succeeded", decoder_point: 0, results: [{ index: 0 }, { index: 1 }] };
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    if (method === "read_file") throw { code: "not_found" };
    if (method === "list_runs") return [run] as never;
    if (method === "get_run") return run as never;
    if (method === "get_point") return { index: params?.index, artifacts: {} } as never;
    throw new Error(method);
  });
  open("/qec", "transmons");
  const shots = await screen.findByRole("spinbutton", { name: "Shots" });
  fireEvent.change(shots, { target: { value: "333" } });
  const point = await screen.findByRole("combobox", { name: "Point" });
  await waitFor(() => expect(point).toBeEnabled());
  fireEvent.change(point, { target: { value: "1" } });
  await waitFor(() => expect(point).toHaveValue("1"));
  expect(shots).toBeVisible();
  expect(shots).toHaveValue(333);
  fireEvent.click(screen.getByRole("link", { name: "Open default QEC view" }));
  expect(await screen.findByRole("spinbutton", { name: "Shots" })).toHaveValue(333);
});
