// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { expect, it, vi } from "vitest";
import { rpc } from "../../pulse/rpc";
import HardwareAdapterPanel from "./HardwareAdapterPanel";

vi.mock("../../pulse/rpc", () => ({ rpc: vi.fn() }));

it("captures a selected project's Python script in the saved adapter configuration", async () => {
  const script = "instrument mock/adapter.py";
  const python = "/scratch/project/.venv/bin/python";
  const profile = { revision: "profile", python, adapters: {}, sources: {} };
  const workspace = { root: "/scratch/project", name: "Partner integration", environment: {} };
  const experiment = { path: "experiments/partner.lab.json", revision: "recipe",
    recipe: { name: "Partner", target: "qpu", axes: [], routine: { kind: "mlir", source: "kernels/pulse.mlir", entry: "run" } } };
  const expected = { command: [python, script, "--offline"],
    targets: ["qpu"], max_points: 1, max_shots: 1, dependencies: ["instrument mock/helper.py", script],
    host_environment: ["SITE_INSTRUMENT_TOKEN"] };
  vi.mocked(rpc).mockImplementation(async method => {
    if (method === "hardware_adapters") return profile as never;
    if (method === "list_files") return [{ path: script }, { path: "kernels/pulse.mlir" }] as never;
    if (method === "save_hardware_adapter") return {
      ...profile, revision: "saved", adapters: { mock: expected }, sources: { mock: script },
    } as never;
    throw new Error(method);
  });

  render(<MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
    <HardwareAdapterPanel workspace={workspace} experiment={experiment} />
  </MemoryRouter>);
  fireEvent.click(screen.getByRole("button", { name: "Add adapter" }));
  const picker = await screen.findByRole("combobox", { name: "Workspace Python script" });
  expect(screen.queryByRole("option", { name: "kernels/pulse.mlir" })).not.toBeInTheDocument();
  fireEvent.change(picker, { target: { value: script } });
  fireEvent.change(screen.getByRole("textbox", { name: "Adapter name" }), { target: { value: "mock" } });
  fireEvent.change(screen.getByRole("textbox", { name: /Additional workspace files/ }), { target: { value: "instrument mock/helper.py" } });
  fireEvent.change(screen.getByRole("textbox", { name: /Host environment variable names/ }),
    { target: { value: "SITE_INSTRUMENT_TOKEN\nSITE_INSTRUMENT_TOKEN" } });
  fireEvent.click(screen.getByRole("button", { name: "Add argument" }));
  fireEvent.change(screen.getByRole("textbox", { name: "Argument 1" }), { target: { value: "--offline" } });
  const useScript = screen.getByRole("button", { name: "Use script and capture file" });
  fireEvent.click(useScript);
  fireEvent.click(useScript);
  fireEvent.click(screen.getByRole("button", { name: "Save adapter" }));

  expect(await screen.findByText("Saved mock.")).toBeInTheDocument();
  expect(screen.getByText("SITE_INSTRUMENT_TOKEN")).toBeInTheDocument();
  expect(rpc).toHaveBeenCalledWith("save_hardware_adapter", {
    name: "mock", replace: false, revision: profile.revision, adapter: expected,
  });
  expect(rpc).not.toHaveBeenCalledWith("submit", expect.anything());
});

it("creates an editable Python adapter before registering it", async () => {
  vi.mocked(rpc).mockClear();
  const script = "adapters/partner-test.py";
  const python = "/scratch/project/.venv/bin/python";
  const profile = { revision: "profile", python, adapters: {}, sources: {} };
  const adapter = { command: [python, script], targets: ["qpu"], max_points: 1, max_shots: 1, dependencies: [script] };
  const workspace = { root: "/scratch/project", name: "Partner integration", environment: {} };
  const experiment = { path: "experiments/partner.lab.json", revision: "recipe",
    recipe: { name: "Partner", target: "qpu", axes: [], routine: { kind: "python", source: "routines/run.py", entry: "run" } } };
  vi.mocked(rpc).mockImplementation(async method => {
    if (method === "hardware_adapters") return profile as never;
    if (method === "list_files") return [] as never;
    if (method === "create_hardware_adapter_script") return { path: script } as never;
    if (method === "save_hardware_adapter") return {
      ...profile, adapters: { "partner-test": adapter }, sources: { "partner-test": script },
    } as never;
    throw new Error(method);
  });

  render(<MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
    <HardwareAdapterPanel workspace={workspace} experiment={experiment} />
  </MemoryRouter>);
  fireEvent.click(screen.getByRole("button", { name: "Add adapter" }));
  const name = await screen.findByRole("textbox", { name: "Adapter name" });
  const create = screen.getByRole("button", { name: "Create Python adapter script" });
  expect(create).toBeDisabled();
  fireEvent.change(name, { target: { value: "partner-test" } });
  fireEvent.click(create);
  expect(await screen.findByRole("option", { name: script })).toBeInTheDocument();
  expect(screen.getByRole("textbox", { name: "Executable" })).toHaveValue(python);
  expect(screen.getByRole("textbox", { name: "Argument 1" })).toHaveValue(script);
  expect(rpc).not.toHaveBeenCalledWith("save_hardware_adapter", expect.anything());

  fireEvent.click(screen.getByRole("button", { name: "Save adapter" }));
  expect(await screen.findByRole("link", { name: "Open Python source" })).toHaveAttribute(
    "href", "/?source=adapters%2Fpartner-test.py",
  );
  expect(rpc).toHaveBeenCalledWith("save_hardware_adapter", {
    name: "partner-test", adapter, revision: "profile", replace: false,
  });
  expect(rpc).not.toHaveBeenCalledWith("submit", expect.anything());
});

it("links to a manually registered Python entry while editing the adapter profile", async () => {
  const script = "adapters/site awg.py";
  const limits = { targets: ["qpu"], max_points: 3, max_shots: 1 };
  const profile = { revision: "profile", python: "python3", sources: { partner: script },
    adapters: { partner: { ...limits, command: ["python3", `./${script}`] } } };
  const workspace = { root: "/scratch/project", name: "Partner integration", environment: {},
    hardware_backends: { partner: limits } };
  vi.mocked(rpc).mockImplementation(async method => {
    if (method === "hardware_adapters") return profile as never;
    if (method === "list_files") return [{ path: script }] as never;
    throw new Error(method);
  });

  render(<MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
    <HardwareAdapterPanel workspace={workspace} experiment={null} />
  </MemoryRouter>);
  fireEvent.click(screen.getByRole("button", { name: "Edit" }));
  expect(await screen.findByRole("link", { name: "Open Python source" })).toHaveAttribute(
    "href", "/?source=adapters%2Fsite+awg.py",
  );
});
