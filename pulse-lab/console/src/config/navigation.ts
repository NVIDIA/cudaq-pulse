import type { IconName } from "../design/icons";
import { browserRuntime } from "../pulse/runtimeMode";

export const NAV_TABS: Array<{ label: string; to: string; icon: IconName; hint: string; keywords: string }> = [
  { label: "Device", to: "/device", icon: "device", hint: "Inspect the QPU and wire controllers", keywords: "hardware topology instruments control composition device setup" },
  { label: "Calibration", to: "/calibration", icon: "calibration", hint: "Inspect the database or run a calibration", keywords: "scan rabi ramsey parameter fit sweep calibration" },
  { label: "Compiler", to: "/", icon: "compiler", hint: "Edit and compile pulse programs", keywords: "compiler explorer source code builder mlir timeline" },
  { label: "Run", to: "/run", icon: "run", hint: "Run an experiment and inspect its output", keywords: "execute simulator hardware readout measurements results" },
];

export function workspaceRecipeSearch(to: string, recipe: string, compilerRecipe?: string,
  from?: { pathname: string; search: string }) {
  // A live Device page can change the working recipe when opening a compatible wiring example.
  const device = to === "/run" && from?.pathname === "/device" && compilerRecipe !== ""
    ? new URLSearchParams(from.search) : undefined;
  const useDeviceRecipe = device?.get("recipe") === recipe && !device?.get("run");
  const path = to === "/run" && !useDeviceRecipe ? compilerRecipe ?? recipe : recipe;
  const params = new URLSearchParams();
  if (path && to !== "/") params.set("recipe", path);
  if (to === "/calibration" && browserRuntime) params.set("setup", "starter");
  return params.toString();
}

type NavigationSection = { id: string; label: string; keywords?: string; aliases?: readonly string[] };

export type DeviceCategory = "quantum" | "control-system";
export type DeviceView = DeviceCategory | "all";

export const DEVICE_CATEGORIES: ReadonlyArray<{
  id: DeviceCategory; label: string; icon: IconName; keywords: string; sections: readonly NavigationSection[];
}> = [
  { id: "quantum", label: "Quantum", icon: "quantum", keywords: "qubits QPU profile topology lattice calibration",
    sections: [
      { id: "target", label: "Device profile", keywords: "target simulator setup" },
      { id: "topology", label: "Topology" },
    ] },
  { id: "control-system", label: "Control System", icon: "controlSystem",
    keywords: "control electronics wiring channels controllers adapters",
    sections: [
      { id: "control-composition", label: "Control wiring", keywords: "electronics controller composition rack DAC ADC feedback" },
      { id: "resources", label: "Channels", keywords: "control resources qudits drive readout" },
      { id: "adapters", label: "Hardware adapters", keywords: "instrument control partner" },
    ] },
];

export function resolveDeviceCategory(search: string, hash: string): DeviceView {
  const selected = new URLSearchParams(search).get("category");
  if (selected !== "quantum" && selected !== "control-system") return "all";
  const anchor = hash.replace(/^#/, "");
  return DEVICE_CATEGORIES.find(group => group.sections.some(section => section.id === anchor))?.id ?? selected;
}

export function deviceCategorySearch(search: string, category: DeviceView) {
  const params = new URLSearchParams(search);
  if (category === "all") params.delete("category");
  else params.set("category", category);
  return params.toString();
}

export function legacyQecLocation(search: string) {
  const previous = new URLSearchParams(search);
  const params = new URLSearchParams();
  const run = previous.get("run");
  const point = previous.get("point");
  const recipe = previous.get("working_recipe") || previous.get("recipe");
  if (recipe) params.set("recipe", recipe);
  if (run) {
    params.set("run", run);
    if (point) params.set("point", point);
    params.set("view", "measurements");
  }
  return { pathname: "/run", search: params.toString(), hash: run ? "measurements" : "run" };
}

export const SECTION_NAV: Record<string, NavigationSection[]> = {
  "/device": DEVICE_CATEGORIES.flatMap(category => category.sections),
  "/calibration": [
    { id: "calibration-database", label: "Calibration database", keywords: "qudit qubit database profile MLIR" },
    { id: "builder", label: "Run calibration", keywords: "builder scan axes parameter sweep change pulse duration amplitude detuning" },
    { id: "heatmap", label: "Calibration results", keywords: "heatmap plot chart", aliases: ["heatmap", "heatmap plot", "calibration chart"] },
    { id: "optimizer", label: "Fits" },
    { id: "archive", label: "Saved calibrations", keywords: "revisions approvals archive" },
    { id: "queue", label: "Calibration history" },
  ],
  "/run": [
    { id: "run", label: "Run experiment", keywords: "execute experiment current code source program", aliases: ["run pulse experiment"] },
    { id: "results", label: "Results", keywords: "recorded outputs heatmap plot population IQ I/Q waveform density matrix readout",
      aliases: ["heatmap", "heatmap plot", "sweep chart"] },
    { id: "recorded-run", label: "Recorded runs and inputs", keywords: "recorded inputs captured source snapshots result colleague shared",
      aliases: ["recorded inputs", "colleague result"] },
  ],
};
