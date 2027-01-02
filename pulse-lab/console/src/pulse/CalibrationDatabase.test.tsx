// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import CalibrationDatabase from "./CalibrationDatabase";
import DeviceWorkspace from "./DeviceWorkspace";
import { calibrationForCarrier, collectDefinitionCalls, parseCalibrationProfile } from "./calibrationData";
import { rpc } from "./rpc";
import systemFile from "./test-fixtures/surface17-system.json";
import targetFile from "./test-fixtures/surface17-target.json";

vi.mock("./rpc", () => ({ rpc: vi.fn() }));
vi.mock("reactflow", async importOriginal => ({
  ...await importOriginal<typeof import("reactflow")>(),
  default: ({ nodes }: { nodes: { id: string; data: { label: ReactNode } }[] }) =>
    <>{nodes.map(node => <div key={node.id}>{node.data.label}</div>)}</>,
  Background: () => null,
}));

const calls = [{ kind: "definition_call", definition: "x", id: "apply_x", carriers: [0] }];

describe("workspace calibration data", () => {
  // A real two-carrier extract of upstream transmon_surface17 and the tutorial
  // square definitions, saved with QuantumSystem.as_dict() and _target.export().
  it("preserves definitions in both upstream file formats and associates only declared physical calibrations", () => {
    const system = parseCalibrationProfile(systemFile)!;
    const target = parseCalibrationProfile(targetFile)!;
    expect(system.definitions.map(definition => definition.mlir)).toEqual(target.definitions.map(definition => definition.mlir));
    expect(system.topology.carriers?.map(carrier => carrier.id)).toEqual([0, 13]);
    const usages = collectDefinitionCalls({ operations: calls });
    const storage = calibrationForCarrier(system, 0, usages);
    expect(storage.defined.map(row => row.definition.name)).toEqual(["x"]);
    expect(storage.templates.map(row => row.name)).toEqual(["x_q13"]);
    expect(storage.gates.find(gate => gate.gate === "cz")?.carriers).toEqual([13, 0]);
    const neighbor = calibrationForCarrier(system, 13, usages);
    expect(neighbor.defined).toEqual([]);
    expect(neighbor.templates.map(row => row.name)).toEqual(["x_q13"]);
    expect(neighbor.gates.find(gate => gate.gate === "cz")?.carriers).toEqual([13, 0]);
    expect(target.gates.some(gate => gate.gate === "readout" && gate.carriers[0] === 13)).toBe(true);
  });
});

describe("calibration database workspace view", () => {
  beforeEach(() => { vi.clearAllMocks(); });

  it("filters published rows with the carrier graph and shows exact stored MLIR and revision", async () => {
    const path = "devices/surface17-system.json";
    const recipePath = "experiments/gate.lab.json";
    const revision = "3d20ad998448f63dd2b8bf526130a91d64a49558c2a5051f36fa29f24a1bc7df";
    const saved = {
      list_recipes: [{ name: "Square calibration", path: recipePath }], list_files: [{ path, size: 5427 }],
      read_recipe: { path: recipePath, revision: "recipe", recipe: {
        name: "Square calibration", target: "surface17", axes: [],
        routine: { kind: "visual", source: "visual/gate.pulse.json", entry: "gate", options: { language: "python", system_file: path } },
      } },
      read_file: { path, text: JSON.stringify(systemFile), revision },
      read_visual: { program: { operations: calls } },
    };
    vi.mocked(rpc).mockImplementation(async method => saved[method as keyof typeof saved] as never);
    render(<MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <CalibrationDatabase workspace={{ name: "Device lab", root: "/lab", default_recipe: recipePath, environment: {} }} />
    </MemoryRouter>);
    const q13 = await screen.findByRole("button", { name: /Qudit 13$/ });
    expect(screen.getByText(revision)).toBeInTheDocument();
    expect(await screen.findByRole("button", { name: "x 1 call" })).toBeInTheDocument();
    fireEvent.click(q13);
    expect(screen.getByRole("button", { name: /Qudit 13$/ })).toHaveAttribute("aria-pressed", "true");
    expect(screen.queryByRole("button", { name: "x 1 call" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "readout q13" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "readout q0" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "cz q13, q0" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "x_q13 Unbound template" }));
    expect(screen.getByLabelText("Stored Pulse MLIR").textContent).toBe(systemFile.calibrations.definitions.x_q13.join("\n"));
    fireEvent.click(screen.getByRole("button", { name: "Copy MLIR" }));
    expect(screen.getByLabelText("Stored Pulse MLIR")).toHaveFocus();
    expect(window.getSelection()?.toString()).toBe(systemFile.calibrations.definitions.x_q13.join("\n"));
    expect(screen.getByText('calibrations.definitions["x_q13"]')).toBeInTheDocument();
  });

  it("identifies the selected cat mode and shows configured values without inventing gate records", async () => {
    const path = "devices/cat-system.json";
    const recipePath = "experiments/cat.lab.json";
    const saved = {
      list_recipes: [{ name: "Cat displacement", path: recipePath }],
      list_files: [{ path }],
      read_recipe: { path: recipePath, revision: "recipe", recipe: {
        name: "Cat displacement", target: "cat", axes: [],
        routine: { kind: "mlir", source: "routines/cat.mlir", options: { device_profile: path } },
      } },
      read_file: { path, revision: "profile", text: JSON.stringify({
        format: "cudaq-pulse.system/1",
        name: "Cat chain",
        qudits: [
          { index: 4, label: "C2", frequency_hz: 4.4e9, t1_us: 100 },
          { index: 5, label: "B2", frequency_hz: 7.4e9, t1_us: 0.016 },
        ],
      }) },
    };
    vi.mocked(rpc).mockImplementation(async method => saved[method as keyof typeof saved] as never);
    render(<MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <CalibrationDatabase workspace={{ name: "Cat lab", root: "/lab", default_recipe: recipePath, environment: {} }} />
    </MemoryRouter>);
    fireEvent.click(await screen.findByRole("button", { name: "C2, Qudit 4" }));
    expect(screen.getByText("C2 · Qudit 4")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Configured profile values" })).toBeInTheDocument();
    expect(screen.getByTitle("4400000000 Hz")).toHaveTextContent("4.4 GHz");
    expect(screen.getByTitle("100 µs")).toHaveTextContent("100 µs");
    expect(screen.getByRole("button", { name: "Select C2 (q4), frequency 4.4 GHz" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByText("This selection has no stored gate calibration or called MLIR definition.")).toBeInTheDocument();
    expect(screen.queryByLabelText("Published calibration record")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Select B2 (q5), frequency 7.4 GHz" }));
    expect(screen.getByText("B2 · Qudit 5")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "B2, Qudit 5" })).toHaveAttribute("aria-pressed", "true");
  });

  const recorded = {
    id: "recorded",
    status: "succeeded",
    recipe_path: "experiments/removed.lab.json",
    recipe_revision: "old-recipe-revision",
    recipe: { name: "Recorded square calibration", target: "surface17", axes: [], routine: {
      kind: "visual", source: "visual/recorded.pulse.json", entry: "gate",
      options: { language: "mlir", target_profile: "devices/recorded.json" },
    } },
  };
  const lab = { name: "Device lab", root: "/lab", default_recipe: "experiments/default.lab.json", environment: {} };

  function mockRecordedInputs() {
    vi.mocked(rpc).mockImplementation(async (method, params) => {
      switch (method) {
        case "list_recipes": return [{ name: "Default", path: lab.default_recipe }] as never;
        case "list_files": return [{ path: "devices/current.json", size: 100 }] as never;
        case "list_runs": return [recorded] as never;
        case "get_run":
          if (params?.id === recorded.id) return recorded as never;
          throw new Error("Run unavailable.");
        case "read_snapshot_file": {
          const path = params?.path;
          const text = path === recorded.recipe.routine.source
            ? { operations: calls, channels: [{ id: "drive", kind: "drive", carrier: 0 }] }
            : systemFile;
          return { path, revision: "pinned-profile-revision", text: JSON.stringify(text) } as never;
        }
        default: throw new Error(`Unexpected workspace read: ${method}`);
      }
    });
  }

  it("loads the non-default captured profile for a run-only calibration URL after recipe deletion", async () => {
    mockRecordedInputs();
    render(<MemoryRouter initialEntries={["/calibration?run=recorded&carrier=0"]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <CalibrationDatabase workspace={lab} />
    </MemoryRouter>);
    expect(await screen.findByText("Recorded profile · Recorded square calibration · Run recorded")).toBeInTheDocument();
    expect(await screen.findByText("pinned-profile-revision")).toBeInTheDocument();
    expect(await screen.findByRole("button", { name: "x 1 call" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Qudit 0$/ })).toHaveAttribute("aria-pressed", "true");
    expect(screen.queryByText("Measured Rabi response · q0")).not.toBeInTheDocument();
    expect(rpc).not.toHaveBeenCalledWith("read_recipe", expect.anything());
    expect(rpc).not.toHaveBeenCalledWith("read_file", expect.anything());
  });

  it("rejects a recorded calibration link that names a different working experiment", async () => {
    mockRecordedInputs();
    render(<MemoryRouter initialEntries={[`/calibration?recipe=${lab.default_recipe}&run=${recorded.id}`]}
      future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <CalibrationDatabase workspace={lab} />
    </MemoryRouter>);
    expect(await screen.findByRole("alert")).toHaveTextContent("The recorded run belongs to a different experiment.");
    expect(rpc).not.toHaveBeenCalledWith("read_recipe", expect.anything());
    expect(rpc).not.toHaveBeenCalledWith("read_file", expect.anything());
    expect(rpc).not.toHaveBeenCalledWith("read_snapshot_file", expect.anything());
  });

  it("shows captured topology and keeps the run when opening the calibration database from Device", async () => {
    mockRecordedInputs();
    render(<MemoryRouter initialEntries={["/device?run=recorded"]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <Routes>
        <Route path="/device" element={<DeviceWorkspace workspace={lab} refreshWorkspace={vi.fn()} />} />
        <Route path="/calibration" element={<CalibrationDatabase workspace={lab} />} />
      </Routes>
    </MemoryRouter>);
    expect(await screen.findByRole("heading", { name: "Recorded target profile" })).toBeInTheDocument();
    expect(await screen.findByRole("button", { name: /Qudit 13$/ })).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Control electronics" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("link", { name: "Calibration database" }));
    expect(await screen.findByText("pinned-profile-revision")).toBeInTheDocument();
    expect(rpc).toHaveBeenCalledWith("read_snapshot_file", { id: recorded.id, path: "devices/recorded.json" });
    expect(rpc).not.toHaveBeenCalledWith("read_recipe", expect.anything());
    expect(rpc).not.toHaveBeenCalledWith("read_file", expect.anything());
  });

  it("keeps a measured curve draft when an external edit changes the recipe revision", async () => {
    const path = "devices/surface17-system.json";
    const recipePath = "experiments/gate.lab.json";
    const recipe = { name: "Calibrated Gaussian", target: "surface17", axes: [], routine: {
      kind: "visual", source: "visual/gate.pulse.json",
      options: { language: "mlir", target_profile: path, area_drives: { 13: { rate_rad_per_ns: 0.6 } } },
    } };
    const updated = vi.fn();
    let revision = "old";
    vi.mocked(rpc).mockImplementation(async (method, params) => {
      switch (method) {
        case "list_recipes": return [{ name: recipe.name, path: recipePath }] as never;
        case "list_files": return [{ path, size: 5427 }] as never;
        case "read_recipe": return { path: recipePath, revision, recipe } as never;
        case "read_file": return { path, text: JSON.stringify(systemFile), revision: "profile" } as never;
        case "read_visual": return { program: { channels: [{ id: "drive", kind: "drive", carrier: 0 }] } } as never;
        case "write_recipe": {
          if (params?.revision !== revision) throw new Error("The experiment changed. Reload it.");
          return { path: recipePath, revision: "saved", recipe: params.recipe } as never;
        }
        default: throw new Error(method);
      }
    });
    render(<MemoryRouter initialEntries={["/calibration?carrier=0"]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <CalibrationDatabase workspace={{ name: "Device lab", root: "/lab", default_recipe: recipePath, environment: {} }} onRecipeSaved={updated} />
    </MemoryRouter>);
    const heading = await screen.findByText("Measured Rabi response · q0");
    fireEvent.click(heading);
    const samples = screen.getByLabelText("Measured samples");
    fireEvent.change(samples, { target: { value: "0, 0\n0.1, 0.08" } });
    revision = "external";
    fireEvent.click(screen.getByRole("button", { name: "Save curve to experiment" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("The experiment changed");
    expect(samples).toHaveValue("0, 0\n0.1, 0.08");
    expect(updated).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: "Reload sources" }));
    await waitFor(() => expect(vi.mocked(rpc).mock.calls.filter(([method]) => method === "read_recipe")).toHaveLength(2));
    fireEvent.click(screen.getByRole("button", { name: "Save curve to experiment" }));
    expect(await screen.findByText("Saved q0 drive calibration to Calibrated Gaussian.")).toBeInTheDocument();
    expect(rpc).toHaveBeenCalledWith("write_recipe", { path: recipePath, revision: "external", recipe: {
      ...recipe, routine: { ...recipe.routine, options: { ...recipe.routine.options, area_drives: {
        0: { response_curve: [[0, 0], [0.1, 0.08]] }, 13: { rate_rad_per_ns: 0.6 },
      } } },
    } });
    expect(updated).toHaveBeenCalledOnce();
  });
});
