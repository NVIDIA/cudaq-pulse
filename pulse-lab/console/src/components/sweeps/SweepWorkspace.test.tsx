// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { ReactNode } from "react";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import CalibrationWorkspace from "../../pulse/CalibrationWorkspace";
import PulseCalibration from "../../pulse/PulseCalibration";
import RunWorkspace from "../../pulse/RunWorkspace";
import { rpc } from "../../pulse/rpc";
import SweepResults from "./SweepResults";
import SweepsTab from "./SweepsTab";
import type { RecipeFile, SweepRun } from "./sweepData";
import { deleteSweepDraft, saveSweepDraft, type SweepDraft } from "./sweepDrafts";

vi.mock("../../pulse/rpc", () => ({ rpc: vi.fn(), scopedUrl: (url: string) => url }));
vi.mock("./Heatmap", () => ({ default: ({ controls }: { controls: ReactNode }) => <>{controls}</> }));
const compiler = vi.hoisted(() => ({ capture: undefined as undefined | {
  payload: string; captured_sources: Array<{ path: string; text: string }>;
} }));
vi.mock("../../stores/experimentStore", () => {
  const state = { setWorkspaceRecipe: vi.fn(), setLearnPanelTopic: vi.fn() };
  return { useExperimentStore: (select: (value: typeof state & { compilerExperiment?: unknown }) => unknown) =>
    select({ ...state, compilerExperiment: compiler.capture && { path: "", dirty: true, capture: compiler.capture } }) };
});

const recipe: RecipeFile = {
  path: "experiments/real.lab.json",
  revision: "revision",
  recipe: { name: "Real experiment", target: "device", axes: [], routine: { kind: "python", source: "routines/real.py", entry: "run" } },
};
const slicedRun: SweepRun = {
  id: "sweep", status: "succeeded", action: "run", recipe_path: recipe.path, recipe_revision: recipe.revision,
  recipe: { ...recipe.recipe, axes: [{ name: "amplitude" }, { name: "detuning" }, { name: "bias", label: "Bias" }] },
  point_count: 4, completed_points: 4,
  results: [0, 1, 2, 3].map(index => ({
    index, point: { amplitude: index % 2, detuning: 0, bias: index < 2 ? 0 : 1 }, metrics: { population: index / 4 },
  })),
};

function open(path: string, children: ReactNode) {
  render(<MemoryRouter initialEntries={[path]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
    {children}
  </MemoryRouter>);
}

beforeEach(() => { vi.mocked(rpc).mockReset(); compiler.capture = undefined; });
afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

function openRecordedRun(run: SweepRun, missingToolchain = false) {
  const openSettings = vi.fn();
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    switch (method) {
      case "workspace": return { default_recipe: recipe.path } as never;
      case "list_recipes": return [recipe] as never;
      case "list_runs": return [run] as never;
      case "read_recipe": return { ...recipe, recipe: slicedRun.recipe } as never;
      case "get_run": return run as never;
      case "get_point": return run.results?.find(point => point.index === params?.index) as never;
      case "toolchain_readiness": return { status: missingToolchain ? "missing" : "ready", adapter: "python",
        checks: missingToolchain ? [{ id: "python", field: "python", status: "missing", message: "Choose a Python interpreter." }] : [] } as never;
      default: throw new Error(method);
    }
  });
  open(`/run?recipe=${recipe.path}&run=${run.id}`, <RunWorkspace toolchain={{ version: 0, openSettings }} />);
  return openSettings;
}

const failedRun = { ...slicedRun, status: "failed", completed_points: 0, results: [],
  error: "Python executable not found" } satisfies SweepRun;

it("shows a failed run's error once alongside the project environment action", async () => {
  const openSettings = openRecordedRun(failedRun, true);
  const setup = await screen.findByRole("button", { name: "Open project environment" });
  expect(screen.getAllByText(failedRun.error)).toHaveLength(1);
  expect(screen.getByRole("alert")).toHaveTextContent(failedRun.error);
  expect(screen.getByRole("alert")).toAppearBefore(setup);
  fireEvent.click(setup);
  expect(openSettings).toHaveBeenCalledWith("python");
});

it("shows a parameter error once in the run controls when the toolchain is ready", async () => {
  const error = "Amplitude out of range";
  openRecordedRun({ ...failedRun, error });
  await screen.findByText("Recorded outputs");
  expect(screen.getAllByText(error)).toHaveLength(1);
  expect(screen.getByRole("alert").closest("section")).toContainElement(screen.getByRole("link", { name: "Open in Compiler" }));
});

it("keeps the failure of a different recorded experiment in its recorded outputs", async () => {
  openRecordedRun({ ...failedRun, recipe_path: "experiments/earlier.lab.json" });
  const outputs = await screen.findByRole("region", { name: "Recorded outputs" });
  expect(within(outputs).getByRole("alert")).toHaveTextContent(failedRun.error);
  expect(screen.getAllByText(failedRun.error)).toHaveLength(1);
});

it("keeps the result controls and recorded metrics for a successful run", async () => {
  openRecordedRun(slicedRun);
  expect(await screen.findByRole("combobox", { name: "Metric" })).toHaveValue("population");
  const outputs = screen.getByRole("region", { name: "Recorded outputs" });
  expect(await within(outputs).findByText("4 of 4 points recorded")).toBeInTheDocument();
  expect(await within(outputs).findByText("Metrics")).toBeInTheDocument();
  expect(screen.queryByRole("alert")).not.toBeInTheDocument();
});

describe("saving a sweep point as an experiment", () => {
  const { showModal, close } = HTMLDialogElement.prototype;
  beforeAll(() => {
    HTMLDialogElement.prototype.showModal = function () { this.open = true; };
    HTMLDialogElement.prototype.close = function () { this.open = false; };
  });
  afterAll(() => { Object.assign(HTMLDialogElement.prototype, { showModal, close }); });

  const parameters = { amplitude: 0.16, detuning_hz: 5_000_000, enabled: false, settings: { levels: [1, 2] } };
  const run: SweepRun = {
    ...slicedRun, recipe_path: "experiments/rabi.lab.json", source_revision: "source",
    recipe: { ...recipe.recipe, name: "Rabi", routine: { kind: "python", source: "routines/rabi.py", entry: "chevron" },
      axes: [{ name: "amplitude" }, { name: "detuning_hz", unit: "MHz" }], parameters: { settings: parameters.settings, enabled: false } },
    execution: { mode: "simulator", backend: "simulator", target: "device", shots: 1, total_shots: 2, point_count: 2 },
    point_count: 2, completed_points: 2,
    results: [
      { index: 0, point: { ...parameters, detuning_hz: 0 }, display_point: { amplitude: 0.16, detuning_hz: 0 }, metrics: { population: 0.3 } },
      { index: 1, point: parameters, display_point: { amplitude: 0.16, detuning_hz: 5 }, metrics: { population: 0.7 } },
    ],
  };
  const action = "Save point as experiment";

  function openPoint(revision = run.recipe_revision, sourceRevision = run.source_revision) {
    const recorded = { path: run.recipe_path, revision, recipe: { ...run.recipe, name: "Workspace version" } };
    const files = [recipe, recorded];
    vi.mocked(rpc).mockImplementation(async (method, params) => {
      switch (method) {
        case "workspace": return { default_recipe: recipe.path } as never;
        case "list_recipes": return files.map(item => ({ path: item.path, name: item.recipe.name })) as never;
        case "list_runs": return [run] as never;
        case "get_run": return run as never;
        case "read_recipe": return files.find(item => item.path === params?.path) as never;
        case "read_file": return { text: "def another_entry(): pass", revision: sourceRevision } as never;
        case "list_files": return [{ path: run.recipe.routine.source }] as never;
        case "create_recipe": {
          const saved = { ...params, revision: "copy" } as RecipeFile;
          files.push(saved);
          return saved as never;
        }
        default: throw new Error(method);
      }
    });
    open(`/run?recipe=${recipe.path}&run=${run.id}`, <SweepsTab embedded compilerBound mode="experiment" renderInspection={() => null} />);
    return files;
  }

  it("reviews the recorded bindings and saves only a new recipe, even with another experiment open", async () => {
    const original = structuredClone(run);
    const files = openPoint();
    fireEvent.change(await screen.findByRole("combobox", { name: "Point" }), { target: { value: "1" } });
    fireEvent.click(screen.getByRole("button", { name: action }));
    const review = within(await screen.findByRole("dialog", { name: action }));
    expect(rpc).toHaveBeenCalledWith("read_recipe", { path: run.recipe_path });
    expect(review.queryByRole("alert")).toBeNull();
    expect(review.getByLabelText("Entry point")).toHaveValue("chevron");
    expect(review.getByLabelText("Recipe path")).toHaveValue("experiments/rabi-2.lab.json");
    expect(JSON.parse(review.getByLabelText<HTMLTextAreaElement>("Fixed parameters (JSON object)").value)).toEqual(parameters);
    expect(review.getByLabelText(/Sweep axes/)).toHaveValue("[]");
    expect(review.queryByRole("button", { name: "Save experiment" })).toBeNull();
    expect(files).toHaveLength(2);
    fireEvent.change(review.getByLabelText("Experiment name"), { target: { value: "My point" } });
    fireEvent.click(review.getByRole("button", { name: "Create experiment" }));
    expect(await screen.findByRole("heading", { name: "My point" })).toBeInTheDocument();
    expect(files).toHaveLength(3);
    expect(files[2]).toMatchObject({ path: "experiments/rabi-2.lab.json",
      recipe: { name: "My point", parameters, axes: [], routine: run.recipe.routine } });
    expect(run).toEqual(original);
    expect(vi.mocked(rpc).mock.calls.map(([method]) => method).filter(method =>
      ["create_recipe", "write_recipe", "submit", "reproduce_run"].includes(method))).toEqual(["create_recipe"]);
  });

  it.each([
    ["recipe", "new", run.source_revision],
    ["source", run.recipe_revision, "new"],
  ])("warns when the %s changed and lets the user cancel the recorded copy", async (_, revision, sourceRevision) => {
    const files = openPoint(revision, sourceRevision);
    fireEvent.click(await screen.findByRole("button", { name: action }));
    const review = within(await screen.findByRole("dialog", { name: action }));
    expect(review.getByRole("alert")).toHaveTextContent("changed since this run");
    expect(review.getByLabelText("Experiment name")).toHaveValue("Rabi · Point 1");
    fireEvent.click(review.getByRole("button", { name: "Close" }));
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(files).toHaveLength(2);
  });
});

it("loads the exact current Python capture through the main Run tab", async () => {
  compiler.capture = { payload: "capture", captured_sources: [{ path: "routines/new.py", text: "# current draft" }] };
  const captured: RecipeFile = { ...recipe, path: "experiments/captured.lab.json",
    recipe: { ...recipe.recipe, name: "Captured Python experiment" } };
  let registered = false;
  const result: SweepRun = { ...slicedRun, recipe: captured.recipe, recipe_path: captured.path, results: [] };
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    if (method === "import_browser_experiment") {
      expect(params).toEqual(compiler.capture);
      registered = true;
      return { path: captured.path } as never;
    }
    if (method === "workspace") return { default_recipe: recipe.path } as never;
    if (method === "list_recipes") return (registered ? [recipe, captured] : [recipe]) as never;
    if (method === "list_runs") return [result] as never;
    if (method === "read_recipe") return captured as never;
    if (method === "get_run" || method === "submit") return result as never;
    throw new Error(method);
  });
  open("/run", <SweepsTab mode="experiment" embedded compilerBound renderInspection={() => null} />);
  const button = await screen.findByRole("button", { name: "Run experiment" });
  expect(button).toBeEnabled();
  expect(screen.getByRole("heading", { name: "Captured Python experiment" })).toBeVisible();
  fireEvent.click(button);
  await waitFor(() => expect(rpc).toHaveBeenCalledWith("submit", {
    path: captured.path, revision: captured.revision, action: "run", approval: undefined,
  }));
});

it("shows which Run axes are saved, which results are older, and the first recorded point", async () => {
  const root = "/workspace/run-with-older-results";
  const saved = { ...recipe, revision: "saved-revision", recipe: slicedRun.recipe };
  const draft: SweepDraft = { revision: saved.revision, axes: [] };
  saveSweepDraft(root, saved.path, draft);
  vi.mocked(rpc).mockImplementation(async method => {
    switch (method) {
      case "workspace": return { root, default_recipe: saved.path } as never;
      case "list_recipes": return [{ path: saved.path, name: saved.recipe.name }] as never;
      case "list_runs": return [slicedRun] as never;
      case "read_recipe": return saved as never;
      case "get_run": return slicedRun as never;
      default: throw new Error(method);
    }
  });
  try {
    open(`/run?recipe=${saved.path}`, <SweepsTab mode="experiment" embedded compilerBound renderInspection={() => null} />);
    expect(await screen.findByText("The recorded run used an earlier saved recipe.")).toBeVisible();
    expect(screen.getByRole("link", { name: "Review unsaved axes in Calibration" })).toHaveAttribute(
      "href", `/calibration?${new URLSearchParams({ recipe: saved.path })}#builder`,
    );
    expect(screen.getByRole("button", { name: "Run experiment" })).toBeEnabled();
    const point = await screen.findByRole("combobox", { name: "Point" });
    expect(point).toHaveValue("0");
    fireEvent.change(point, { target: { value: "1" } });
    const inspect = screen.getByRole("link", { name: "Inspect results" });
    expect(inspect).toHaveAttribute("href", `/run?${new URLSearchParams({
      recipe: saved.path, run: slicedRun.id, point: "1",
    })}#results`);
    fireEvent.click(inspect);
    expect(point).toHaveValue("1");
    fireEvent.change(screen.getByRole("combobox", { name: "Bias" }), { target: { value: "1" } });
    await waitFor(() => expect(point).toHaveDisplayValue("Select a point"));
    expect(within(point).getByRole("option", { name: /^3 ·/ })).toBeInTheDocument();
  } finally {
    act(() => deleteSweepDraft(root, saved.path, draft));
  }
});

it("blocks execution for a missing explicit recipe and lets the user pick a valid recipe", async () => {
  const failedRun: SweepRun = {
    id: "failed-run", status: "failed", action: "run", recipe_path: recipe.path, recipe_revision: recipe.revision,
    recipe: recipe.recipe, point_count: 1, completed_points: 0, error: "The selected interpreter cannot import cudaq_pulse.",
  };
  vi.mocked(rpc).mockImplementation(async (method) => {
    if (method === "workspace") return { default_recipe: recipe.path } as never;
    if (method === "list_recipes") return [{ path: recipe.path, name: recipe.recipe.name }] as never;
    if (method === "list_runs") return [failedRun] as never;
    if (method === "read_recipe") return recipe as never;
    if (method === "get_run") return failedRun as never;
    throw new Error(method);
  });
  open("/run?recipe=experiments/missing.lab.json", <SweepsTab mode="experiment" embedded renderInspection={() => null} />);

  expect(await screen.findByRole("alert")).toHaveTextContent("Experiment not found: experiments/missing.lab.json");
  expect(screen.queryByRole("button", { name: "Run experiment" })).not.toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Compile" })).not.toBeInTheDocument();
  expect(rpc).not.toHaveBeenCalledWith("read_recipe", { path: recipe.path });

  fireEvent.change(screen.getByRole("combobox", { name: "Experiment" }), { target: { value: recipe.path } });
  expect(await screen.findByRole("button", { name: "Run experiment" })).toBeEnabled();
  expect(rpc).toHaveBeenCalledWith("read_recipe", { path: recipe.path });
  const diagnostic = await screen.findByRole("alert");
  expect(diagnostic).toHaveTextContent(failedRun.error!);
  expect(diagnostic.parentElement).toContainElement(screen.getByRole("progressbar", { name: "Sweep progress" }));
});

it("keeps a pinned inspection and the working recipe independent in Run", async () => {
  const earlier: RecipeFile = {
    ...recipe, path: "experiments/earlier.lab.json", recipe: { ...recipe.recipe, name: "Earlier experiment" },
  };
  const prior: SweepRun = {
    id: "recorded", status: "failed", action: "run", recipe_path: earlier.path, recipe_revision: earlier.revision,
    recipe: earlier.recipe, point_count: 1, completed_points: 0, error: "Earlier simulation failed.",
  };
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    if (method === "workspace") return { default_recipe: recipe.path } as never;
    if (method === "list_recipes") return [recipe, earlier].map(item => ({ path: item.path, name: item.recipe.name })) as never;
    if (method === "list_runs") return [prior] as never;
    if (method === "read_recipe") return (params?.path === recipe.path ? recipe : earlier) as never;
    if (method === "get_run") return prior as never;
    throw new Error(method);
  });
  open(`/run?run=${prior.id}`, <SweepsTab mode="experiment" embedded renderInspection={({ run, selectRun }) => <>
    <p>{run?.recipe.name}</p>
    <button type="button" onClick={() => selectRun(prior.id)}>Inspect earlier run</button>
  </>} />);

  const picker = await screen.findByRole("combobox", { name: "Experiment" });
  expect(picker).toHaveValue(earlier.path);
  expect(screen.getByText(earlier.recipe.name, { selector: "p" })).toBeInTheDocument();
  fireEvent.change(picker, { target: { value: recipe.path } });
  await waitFor(() => expect(screen.getByRole("combobox", { name: "Experiment" })).toHaveValue(recipe.path));
  expect(screen.getByText(earlier.recipe.name, { selector: "p" })).toBeInTheDocument();
  expect(screen.queryByText(prior.error!)).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Inspect earlier run" }));
  await waitFor(() => expect(screen.getByRole("button", { name: "Run experiment" })).toBeEnabled());
  expect(screen.getByRole("combobox", { name: "Experiment" })).toHaveValue(recipe.path);
});

it("keeps the default experiment selected when inspecting another experiment's run", async () => {
  const prior = { ...slicedRun, recipe_path: "experiments/earlier.lab.json",
    recipe: { ...slicedRun.recipe, name: "Earlier experiment" } };
  vi.mocked(rpc).mockImplementation(async method => {
    if (method === "workspace") return { default_recipe: recipe.path } as never;
    if (method === "list_recipes") return [{ path: recipe.path, name: recipe.recipe.name },
      { path: prior.recipe_path, name: prior.recipe.name }] as never;
    if (method === "list_runs") return [prior] as never;
    if (method === "read_recipe") return recipe as never;
    if (method === "get_run") return prior as never;
    throw new Error(method);
  });
  open("/run", <SweepsTab mode="experiment" embedded renderInspection={({ run, selectRun }) => <>
    <p>{run?.recipe.name}</p>
    <button type="button" onClick={() => selectRun(prior.id)}>Inspect earlier run</button>
  </>} />);

  expect(await screen.findByRole("combobox", { name: "Experiment" })).toHaveValue(recipe.path);
  fireEvent.click(screen.getByRole("button", { name: "Inspect earlier run" }));
  expect(await screen.findByText("Earlier experiment", { selector: "p" })).toBeInTheDocument();
  expect(screen.getByRole("combobox", { name: "Experiment" })).toHaveValue(recipe.path);
  expect(rpc).not.toHaveBeenCalledWith("read_recipe", { path: prior.recipe_path });
});

it("uses one calibration experiment selector and shows history only for that experiment", async () => {
  const another = { ...recipe, path: "experiments/second.lab.json" };
  const anotherRun = { ...slicedRun, id: "second-sweep", recipe_path: another.path };
  const workspace = { name: "Lab", root: "/lab", default_recipe: recipe.path, environment: {} };
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    if (method === "workspace") return workspace as never;
    if (method === "list_recipes") return [recipe, another].map(item => ({ path: item.path, name: item.recipe.name })) as never;
    if (method === "list_runs") return [slicedRun, anotherRun] as never;
    if (method === "list_files" || method === "list_calibrations") return [] as never;
    if (method === "read_recipe") return (params?.path === recipe.path ? recipe : another) as never;
    if (method === "get_run") return (params?.id === slicedRun.id ? slicedRun : anotherRun) as never;
    if (method === "toolchain_readiness") return { status: "ready", adapter: "python", checks: [] } as never;
    throw new Error(method);
  });
  open("/calibration#templates", <CalibrationWorkspace workspace={workspace}
    toolchain={{ version: 0, openSettings: vi.fn() }} onRecipeSaved={vi.fn()} />);

  const picker = await screen.findByRole("combobox", { name: "Calibration recipe" });
  expect(screen.getAllByRole("combobox", { name: "Calibration recipe" })).toHaveLength(1);
  expect(document.getElementById("templates")).toContainElement(picker);
  expect(screen.getByRole("option", { name: `${recipe.recipe.name} · ${recipe.path}` })).toBeInTheDocument();
  expect(screen.getByRole("option", { name: `${another.recipe.name} · ${another.path}` })).toBeInTheDocument();
  const history = within(screen.getByRole("heading", { name: "Calibration history" }).closest("section")!);
  expect(history.getByRole("button", { name: /Real experiment sweep · run/ })).toBeInTheDocument();
  expect(history.queryByRole("button", { name: /second-sweep/ })).not.toBeInTheDocument();

  fireEvent.change(picker, { target: { value: another.path } });
  expect(await history.findByRole("button", { name: /second-sweep/ })).toBeInTheDocument();
  expect(history.queryByRole("button", { name: /Real experiment sweep · run/ })).not.toBeInTheDocument();
});

it("suppresses fit controls when a recorded sweep belongs to a different experiment", async () => {
  const otherPath = "experiments/other.lab.json";
  vi.mocked(rpc).mockImplementation(async method => {
    if (method === "workspace") return { default_recipe: otherPath } as never;
    if (method === "list_recipes") return [{ path: otherPath, name: "Another experiment" }] as never;
    if (method === "list_runs") return [slicedRun] as never;
    throw new Error(method);
  });
  open(`/calibration?recipe=${otherPath}&run=${slicedRun.id}`, <SweepsTab embedded />);

  expect(await screen.findByRole("alert")).toHaveTextContent("The recorded run belongs to a different experiment.");
  expect(screen.queryByRole("button", { name: "Find peak" })).not.toBeInTheDocument();
  expect(rpc).not.toHaveBeenCalledWith("get_run", expect.anything());
  expect(rpc).not.toHaveBeenCalledWith("read_recipe", expect.anything());
});

it("offers Compile for a motion capture and disables Run", async () => {
  const motion = { ...recipe, recipe: { ...recipe.recipe, routine: {
    kind: "mlir", source: "routines/motion.mlir", entry: "main", options: { compile_only: true },
  } } };
  vi.mocked(rpc).mockImplementation(async method => {
    if (method === "workspace") return { default_recipe: motion.path } as never;
    if (method === "list_recipes") return [{ path: motion.path, name: motion.recipe.name }] as never;
    if (method === "list_runs") return [] as never;
    if (method === "read_recipe") return motion as never;
    throw new Error(method);
  });
  open("/run", <SweepsTab mode="experiment" embedded renderInspection={() => null} />);

  expect(await screen.findByRole("button", { name: "Compile" })).toBeEnabled();
  expect(screen.getByRole("button", { name: "Run experiment" })).toBeDisabled();
  expect(screen.getByText("Compile this motion capture to inspect its schedule.")).toBeInTheDocument();
});

it("keeps the hardware preview attached to its working recipe when recorded history changes", async () => {
  const hardware = { ...recipe, recipe: { ...recipe.recipe, backend: "hardware:instrument" } };
  const records: SweepRun[] = ["first", "second"].map(id => ({
    id, status: "succeeded", action: "run", recipe_path: "experiments/recorded.lab.json", recipe_revision: recipe.revision,
    recipe: { ...recipe.recipe, name: id }, point_count: 1, completed_points: 1,
  }));
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    if (method === "workspace") return { default_recipe: hardware.path } as never;
    if (method === "list_recipes") return [{ path: hardware.path, name: hardware.recipe.name }] as never;
    if (method === "list_runs") return records as never;
    if (method === "read_recipe") return hardware as never;
    if (method === "get_run") return records.find(item => item.id === params?.id) as never;
    if (method === "hardware_preflight") return { approval: "preview", request_preview: { request: { points: [{ delay: 16 }] } }, execution: {
      mode: "hardware", backend: "instrument", target: "device", point_count: 1, shots: 2, total_shots: 2,
    } } as never;
    throw new Error(method);
  });
  open(`/run?recipe=${hardware.path}&run=first`, <SweepsTab mode="experiment" embedded renderInspection={({ run, selectRun }) => <>
    <p>Inspecting {run?.id}</p>
    <button type="button" onClick={() => selectRun("second")}>Inspect second run</button>
  </>} />);

  fireEvent.click(await screen.findByRole("button", { name: "Review hardware run" }));
  expect(await screen.findByRole("button", { name: "Confirm hardware run" })).toBeEnabled();
  fireEvent.click(screen.getByText("Adapter request preview"));
  expect(screen.getByLabelText("Preview of adapter input")).toHaveTextContent('"delay": 16');
  expect(screen.getByRole("link", { name: "Download preview" })).toHaveAttribute("download", "pulse-lab-adapter-preview.json");
  fireEvent.click(screen.getByRole("button", { name: "Inspect second run" }));
  expect(await screen.findByText("Inspecting second")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Confirm hardware run" })).toBeEnabled();
  expect(rpc).toHaveBeenCalledWith("hardware_preflight", { path: hardware.path, revision: hardware.revision });
  expect(rpc).not.toHaveBeenCalledWith("submit", expect.anything());
});

it("passes the displayed sweep slice to both analysis and proposal without requiring a selected point", async () => {
  const run = slicedRun;
  const fit = { method: "peak", value: 1, point_index: 3, fixed: { bias: 1 } };
  vi.mocked(rpc).mockImplementation(async method => {
    if (method === "analyze_run") return fit as never;
    if (method === "propose_calibration") return { id: "proposal", status: "proposed", parameter: "amplitude", analysis: fit } as never;
    throw new Error(method);
  });
  open("/calibration", <SweepResults run={run} runs={[]} experimentMode={false} />);

  expect(screen.getByText("Fixed slice · bias 0")).toBeInTheDocument();
  fireEvent.change(screen.getByRole("combobox", { name: "Bias" }), { target: { value: "1" } });
  expect(screen.getByText("Fixed slice · bias 1")).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Find peak" }));
  expect(await screen.findByText("Peak coordinate 1")).toBeInTheDocument();
  const scope = { id: run.id, axis: "amplitude", metric: "population", method: "peak", fixed: { bias: 1 } };
  expect(rpc).toHaveBeenCalledWith("analyze_run", expect.objectContaining(scope));
  fireEvent.click(screen.getByRole("button", { name: "Propose calibration" }));
  await waitFor(() => expect(rpc).toHaveBeenCalledWith("propose_calibration", expect.objectContaining({ ...scope, parameter: "amplitude" })));
});

it("selects one-dimensional sweep points in plot order and opens the exact execution", async () => {
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue(new DOMRect(0, 0, 640, 240));
  // Keep the interaction check independent of the lazy chart chunk's load time.
  await import("./SweepLineCharts");
  const run: SweepRun = {
    ...slicedRun, id: "line", recipe: { ...recipe.recipe, axes: [{ name: "amplitude" }] },
    results: [
      { index: 0, point: { amplitude: 0.3 }, metrics: { population: 0.6 } },
      { index: 1, point: { amplitude: 0.1 }, metrics: { population: 0.1 } },
      { index: 2, point: { amplitude: 0.2 }, metrics: { population: 0.9 } },
    ],
    point_count: 3, completed_points: 3,
  };
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    if (method === "get_point") return run.results?.find(point => point.index === params?.index) as never;
    throw new Error(method);
  });
  open("/calibration", <SweepResults run={run} runs={[]} experimentMode={false} />);

  const plot = await screen.findByRole("group", { name: "Sweep plot" });
  await act(async () => { fireEvent.keyDown(plot, { key: "Home" }); });
  expect(screen.getByRole("combobox", { name: "Point" })).toHaveValue("1");
  expect(screen.getByRole("button", { name: "Previous sweep point" })).toBeDisabled();
  await act(async () => { fireEvent.keyDown(plot, { key: "ArrowRight" }); });
  expect(screen.getByRole("combobox", { name: "Point" })).toHaveValue("2");
  expect(within(screen.getByRole("status")).getByText("Point 3")).toBeInTheDocument();
  expect(within(screen.getByRole("status")).getByText("0.9")).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "Inspect execution" })).toHaveAttribute("href", "/run?run=line&point=2");
  await waitFor(() => expect(rpc).toHaveBeenLastCalledWith("get_point", { id: "line", index: 2 }));
  await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Next sweep point" })); });
  expect(screen.getByRole("combobox", { name: "Point" })).toHaveValue("0");
  expect(screen.getByRole("button", { name: "Next sweep point" })).toBeDisabled();
  await act(async () => { fireEvent.change(screen.getByRole("combobox", { name: "Point" }), { target: { value: "1" } }); });
  expect(within(screen.getByRole("status")).getByText("Point 2")).toBeInTheDocument();
});

it("preserves the selected execution and its calibration slice when changing the heatmap axes", async () => {
  const run = slicedRun;
  const fit = { method: "peak", value: 1, point_index: 3, fixed: { amplitude: 1, detuning: 0 } };
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    if (method === "get_point") return run.results?.find(point => point.index === params?.index) as never;
    if (method === "analyze_run") return fit as never;
    throw new Error(method);
  });
  open("/calibration", <SweepResults run={run} runs={[]} experimentMode={false} />);

  fireEvent.change(screen.getByRole("combobox", { name: "Bias" }), { target: { value: "1" } });
  fireEvent.change(screen.getByRole("combobox", { name: "Point" }), { target: { value: "3" } });
  const horizontal = screen.getByRole("combobox", { name: "X axis" });
  expect(horizontal).toHaveValue("amplitude");
  expect(within(horizontal).getByRole("option", { name: "detuning" })).toBeDisabled();
  fireEvent.change(horizontal, { target: { value: "bias" } });

  expect(screen.getByRole("combobox", { name: "amplitude" })).toHaveValue("1");
  expect(screen.getByRole("combobox", { name: "Fit axis" })).toHaveValue("bias");
  expect(screen.getByRole("combobox", { name: "Point" })).toHaveValue("3");
  expect(screen.getByRole("link", { name: "Inspect execution" })).toHaveAttribute("href", "/run?run=sweep&point=3");
  fireEvent.click(screen.getByRole("button", { name: "Find peak" }));
  expect(await screen.findByText("Peak coordinate 1")).toBeInTheDocument();
  expect(rpc).toHaveBeenCalledWith("analyze_run", {
    id: run.id, axis: "bias", metric: "population", method: "peak", point_index: 3, fixed: { amplitude: 1, detuning: 0 },
  });
});

it("opens the linked sweep slice and pins the saved revision to its recorded peak", async () => {
  const run = slicedRun;
  const fit = { method: "peak", value: 1, point_index: 3, fixed: { bias: 1, detuning: 0 } };
  const revision = { id: "revision-at-peak", status: "proposed", parameter: "amplitude", target: recipe.recipe.target,
    backend: "simulator", run_id: run.id, analysis: fit };
  vi.mocked(rpc).mockImplementation(async (method, params) => {
    if (method === "workspace") return { root: "/lab", default_recipe: recipe.path } as never;
    if (method === "list_recipes") return [{ path: recipe.path, name: recipe.recipe.name }] as never;
    if (method === "read_recipe") return recipe as never;
    if (method === "list_runs") return [run] as never;
    if (method === "get_run") return run as never;
    if (method === "get_point") return run.results?.find(point => point.index === params?.index) as never;
    if (method === "analyze_run") return fit as never;
    if (method === "propose_calibration") return revision as never;
    if (method === "list_calibrations") return [revision] as never;
    throw new Error(method);
  });
  open(`/calibration?run=${run.id}&point=2#heatmap`, <><SweepsTab embedded /><PulseCalibration /></>);

  expect(await screen.findByRole("heading", { name: "Point 3" })).toBeInTheDocument();
  expect(screen.getByRole("combobox", { name: "Bias" })).toHaveValue("1");
  fireEvent.click(screen.getByRole("button", { name: "Find peak" }));
  expect(await screen.findByText("Peak coordinate 1")).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Propose calibration" }));
  const review = await screen.findByRole("link", { name: "Review revision" });
  const href = new URL(review.getAttribute("href")!, "https://lab.local");
  expect(href.searchParams.get("revision")).toBe(revision.id);
  expect(href.searchParams.get("run")).toBe(run.id);
  expect(href.searchParams.get("point")).toBe("3");
  expect(href.hash).toBe("#archive");
  fireEvent.click(review);

  expect(await screen.findByRole("heading", { name: "Point 4" })).toBeInTheDocument();
  expect(screen.getByRole("combobox", { name: "Bias" })).toHaveValue("1");
  const sourceRun = screen.getByRole("link", { name: "Source run" });
  expect(sourceRun.closest("li")).toHaveAttribute("aria-current", "true");
  expect(sourceRun).toHaveAttribute("href", `/run?run=${run.id}&point=3#recorded-run`);
});
