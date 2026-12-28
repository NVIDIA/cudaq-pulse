import type { IconName } from "../design/icons";

export const NAV_TABS: Array<{ label: string; to: string; icon: IconName; hint: string; keywords: string }> = [
  { label: "Compiler", to: "/", icon: "compiler", hint: "Edit and compile pulse programs", keywords: "compiler explorer source code builder mlir timeline" },
  { label: "Device", to: "/device", icon: "device", hint: "Inspect the QPU and wire controllers", keywords: "hardware topology instruments control composition device setup" },
  { label: "Calibration", to: "/calibration", icon: "calibration", hint: "Sweep, fit, and save calibrations", keywords: "scan rabi ramsey parameter fit sweep calibration" },
  { label: "Run", to: "/run", icon: "run", hint: "Run an experiment and inspect its output", keywords: "execute simulator hardware readout measurements results" },
];

export function workspaceRecipeSearch(to: string, recipe: string) {
  return recipe && to !== "/" ? new URLSearchParams({ recipe }).toString() : "";
}

export const DEVICE_CATEGORIES = [
  { id: "quantum", label: "Quantum", keywords: "qubits QPU profile topology lattice calibration" },
  { id: "control-system", label: "Control System", keywords: "control electronics wiring channels controllers adapters" },
] as const;

export type DeviceCategory = (typeof DEVICE_CATEGORIES)[number]["id"];

export function resolveDeviceCategory(search: string, hash: string): DeviceCategory {
  if (["#resources", "#control-composition", "#adapters"].includes(hash)) return "control-system";
  if (["#target", "#topology"].includes(hash)) return "quantum";
  return new URLSearchParams(search).get("category") === "control-system" ? "control-system" : "quantum";
}

export function deviceCategorySearch(search: string, category: DeviceCategory) {
  const params = new URLSearchParams(search);
  if (category === "quantum") params.delete("category");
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

export const SECTION_NAV: Record<string, Array<{ id: string; label: string; keywords?: string }>> = {
  "/device": [
    { id: "target", label: "Device profile", keywords: "target simulator setup" },
    { id: "topology", label: "Topology" },
    { id: "resources", label: "Channels", keywords: "control resources carriers drive readout" },
    { id: "control-composition", label: "Control wiring", keywords: "electronics controller composition rack DAC ADC feedback" },
    { id: "adapters", label: "Hardware adapters", keywords: "instrument control partner" },
  ],
  "/calibration": [
    { id: "calibration-database", label: "Qubit calibrations", keywords: "database profile MLIR" },
    { id: "builder", label: "Sweep setup", keywords: "builder scan axes parameter" },
    { id: "heatmap", label: "Sweep results", keywords: "heatmap plot" },
    { id: "optimizer", label: "Fits" },
    { id: "archive", label: "Saved calibrations", keywords: "revisions approvals archive" },
    { id: "queue", label: "Sweep history" },
  ],
  "/run": [
    { id: "run", label: "Run setup", keywords: "execute experiment" },
    { id: "recorded-run", label: "Recorded runs" },
    { id: "measurements", label: "Readout" },
    { id: "pulse-timeline", label: "Pulse schedule", keywords: "timeline timing gantt" },
    { id: "core", label: "Artifacts" },
  ],
};
