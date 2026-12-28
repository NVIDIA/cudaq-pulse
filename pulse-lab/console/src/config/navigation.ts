import type { IconName } from "../design/icons";

export const NAV_TABS: Array<{ label: string; to: string; icon: IconName; hint: string; keywords: string }> = [
  { label: "Device", to: "/device", icon: "device", hint: "Inspect the QPU and wire controllers", keywords: "hardware topology instruments control composition device setup" },
  { label: "Calibration", to: "/calibration", icon: "calibration", hint: "Sweep, fit, and save calibrations", keywords: "scan rabi ramsey parameter fit sweep calibration" },
  { label: "Compiler", to: "/", icon: "compiler", hint: "Edit and compile pulse programs", keywords: "compiler explorer source code builder mlir timeline" },
  { label: "Run", to: "/run", icon: "run", hint: "Run an experiment and inspect its output", keywords: "execute simulator hardware readout measurements results" },
];

export function workspaceRecipeSearch(to: string, recipe: string) {
  return recipe && to !== "/" ? new URLSearchParams({ recipe }).toString() : "";
}

type NavigationSection = { id: string; label: string; keywords?: string };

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
      { id: "resources", label: "Channels", keywords: "control resources carriers drive readout" },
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
